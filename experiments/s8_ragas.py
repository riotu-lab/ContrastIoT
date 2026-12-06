#!/usr/bin/env python
"""Step 8 -- RAGAS scoring of the explanations.

Judge: a local model served by Ollama (protocol.yaml: explanations.judge_model), from a different
model family than the generator. Embeddings: explanations.embedding_model.

  faithfulness        share of the claims in the explanation that can be inferred from the context
  answer_relevancy    how well the answer addresses the classification question
  context_precision   whether the context items useful for the reference are ranked first
  context_recall      whether the reference (true class) can be attributed to the context

Inputs: results/s7_ragas/ragas_input_<dataset>.jsonl (s7_ragas_export.py export). Scores are
appended in chunks of 10 rows; re-running resumes.

    <ragas-python> experiments/s8_ragas.py [--datasets ...] [--limit N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
IO = ROOT / "results" / "s7_ragas"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N rows (smoke test)")
    ap.add_argument("--url", default="http://localhost:11434")
    args = ap.parse_args()

    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    try:                                                   # public API (current RAGAS releases)
        from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall,
                                   ResponseRelevancy)
    except ImportError:                                    # older layout (used by the earlier server run)
        from ragas.metrics._answer_relevance import ResponseRelevancy
        from ragas.metrics._context_precision import LLMContextPrecisionWithReference
        from ragas.metrics._context_recall import LLMContextRecall
        from ragas.metrics._faithfulness import Faithfulness
    import ragas
    print(f"RAGAS {ragas.__version__}", flush=True)

    cfg = yaml.safe_load(open(ROOT / "config" / "protocol.yaml"))["explanations"]
    llm = LangchainLLMWrapper(ChatOllama(model=cfg["judge_model"], base_url=args.url,
                                         temperature=cfg["judge_temperature"], num_ctx=8192))
    emb = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=cfg["embedding_model"], base_url=args.url))
    run_cfg = RunConfig(max_workers=2, timeout=600, max_retries=3)

    for f in sorted(IO.glob("ragas_input_*.jsonl*")):
        ds = f.name.split(".")[0].replace("ragas_input_", "")
        if args.datasets and ds not in args.datasets:
            continue
        text = gzip.open(f, "rt").read() if f.suffix == ".gz" else f.read_text()
        rows = [json.loads(line) for line in text.splitlines()]
        if args.limit:
            rows = rows[: args.limit]
        out_path = IO / f"ragas_scores_{ds}.jsonl"
        done = set()
        if out_path.exists():
            for line in out_path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    done.add(r["index"])
                except json.JSONDecodeError:
                    continue
        todo = [r for r in rows if r["index"] not in done]
        metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
        for start in range(0, len(todo), 10):
            chunk = todo[start:start + 10]
            data = EvaluationDataset.from_list([{k: r[k] for k in ("user_input", "response", "retrieved_contexts",
                                                                     "reference")} for r in chunk])
            res = evaluate(data, metrics=metrics, llm=llm, embeddings=emb, run_config=run_cfg,
                           show_progress=False).to_pandas()
            res = res.rename(columns={"llm_context_precision_with_reference": "context_precision"})
            with open(out_path, "a") as fh:
                for r, (_, s) in zip(chunk, res.iterrows()):
                    rec = {"dataset": ds, "index": r["index"]}
                    for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
                        if m in s:
                            rec[m] = None if s[m] != s[m] else float(s[m])
                    fh.write(json.dumps(rec) + "\n")
            print(f"{ds}: {min(start + 10, len(todo))}/{len(todo)} scored", flush=True)

if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                  # skip interpreter teardown (see common.run_main)
