#!/usr/bin/env python
"""Step 7 -- explanations prepared for RAGAS, and the per-flow RAGAS report.

No new LLM call. The explanations are the Layer-2 answers of the main run (step 1 --llm). Only flows
that REACH Layer 2 carry an explanation, so the population is every flow of the 2,000-flow test
subset that Layer 1 does not release, with the validation-selected thresholds (step 3).

RAGAS rows (one per flow):
  user_input          the classification question with the allowed classes
  response            the LLM answer: predicted class, confidence, reasoning
  retrieved_contexts  [flow features (name: scaled value), retrieved neighbours (label x number of
                       flows, squared L2 distance)] -- exactly the evidence placed in the prompt
  reference           "The flow belongs to the class <true class>."

  export  results/s7_ragas/ragas_input_<dataset>.jsonl   (scored by s8_ragas.py)
  report  results/s7_ragas/ragas_per_flow.csv and table_ragas.csv

    python experiments/s7_ragas_export.py export
    <ragas-python> experiments/s8_ragas.py
    python experiments/s7_ragas_export.py report
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import (DATASETS, RESULTS, load_llm_records, load_protocol, log, prepared, read_jsonl, run_main,
                    stratified_min1)

OUT = RESULTS / "s7_ragas"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def thresholds(ds):
    p = RESULTS / "s3_cascade" / f"summary_{ds}.json"
    if p.exists() and "selected" in json.loads(p.read_text()):
        return json.loads(p.read_text())["selected"]
    return load_protocol()["thresholds"]["default"]


def population(ds):
    th = thresholds(ds)
    recs = [r for r in load_llm_records(ds, "test") if not (r["b_pred"] == 0 and r["b_conf"] >= th["binary"])]
    n = load_protocol()["explanations"]["max_flows_per_dataset"]
    if len(recs) > n:
        keep = stratified_min1(np.array([r["y"] for r in recs]), n, 42)
        recs = [recs[i] for i in keep]
    return recs, th


def export(ds):
    cfg, data = prepared(ds)
    classes = [str(c) for c in data.attack_le.classes_]
    names = list(data.feature_cols)
    rd = cfg["llm"].get("round_features")
    recs, th = population(ds)
    q = ("Classify the network flow described in the context into one of the allowed classes and explain which "
         f"evidence supports the decision. Allowed classes: {classes}.")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"ragas_input_{ds}.jsonl", "w") as fh:
        for r in recs:
            x = data.X_test[r["index"]]
            feats = {k: (float(v) if rd is None else round(float(v), rd)) for k, v in zip(names, x)}
            ctx = ["Flow features (name: scaled value): " + json.dumps(feats),
                   "Retrieved nearest-neighbour training flows (label x number of flows, squared L2 distance): "
                   + "; ".join(", ".join(f"{lab} x{c}" for lab, c in g.items()) + f" ({d:.4f})" for d, g in r["a_groups"])]
            fh.write(json.dumps({"dataset": ds, "index": r["index"], "user_input": q,
                                 "response": f"Predicted class: {r['llm_label']}. Confidence: {r['llm_raw_conf']}. "
                                             f"Reasoning: {r['llm_reasoning']}",
                                 "retrieved_contexts": ctx, "reference": f"The flow belongs to the class {r['y']}.",
                                 "true_label": r["y"], "llm_label": r["llm_label"]}) + "\n")
    log(f"s7 {ds}: {len(recs)} explanations exported for RAGAS (flows reaching Layer 2; thresholds {th})", "s7")


def report():
    rows = []
    per_flow = []
    for ds in DATASETS:
        inp = {r["index"]: r for r in read_jsonl(OUT / f"ragas_input_{ds}.jsonl")}
        sc = {r["index"]: r for r in read_jsonl(OUT / f"ragas_scores_{ds}.jsonl")}
        if not inp:
            continue
        for i, r in inp.items():
            s = sc.get(i, {})
            per_flow.append({"dataset": ds, "index": i, "true_label": r["true_label"], "llm_label": r["llm_label"],
                             "label_correct": r["llm_label"] == r["true_label"], **{m: s.get(m) for m in METRICS}})
    if not per_flow:
        log("s7 report: no RAGAS inputs found", "s7")
        return
    pf = pd.DataFrame(per_flow)
    pf.to_csv(OUT / "ragas_per_flow.csv", index=False)
    for ds, g in pf.groupby("dataset"):
        for sub, x in (("all", g), ("label correct", g[g.label_correct]), ("label wrong", g[~g.label_correct])):
            row = {"dataset": ds, "subset": sub, "n": len(x), "scored": int(x[METRICS[0]].notna().sum()),
                   "label_accuracy": x.label_correct.mean()}
            for m in METRICS:
                v = pd.to_numeric(x[m], errors="coerce").dropna()
                row[f"{m}_mean"] = v.mean() if len(v) else np.nan
                row[f"{m}_std"] = v.std() if len(v) > 1 else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "table_ragas.csv", index=False)
    log("s7 RAGAS report written", "s7")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["export", "report"])
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()
    for step in args.steps:
        if step == "report":
            report()
        else:
            for ds in args.datasets:
                export(ds)


if __name__ == "__main__":
    run_main(main)
