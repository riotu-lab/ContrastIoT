#!/usr/bin/env python
"""Step 1b -- Stage 2 memories, per-flow retrieval records and LLM answers (FAISS only, no PyTorch).

Records: for every seed, build the binary memory (all training flows) and the attack-only memory
(training attacks) from the stored embeddings (index per config: retrieval), then record, for every
flow of
  eval   the LLM-free evaluation sample of the validation and test splits (protocol: evaluation)
  llm    the LLM subsets of the validation and test splits (1,000 / 2,000 flows)
the Layer-1 vote (c_b), the attack-memory neighbourhood, and the Layer-3 weighted vote (c_knn).
Every later analysis replays the cascade from these records.

  --llm  LLM answers for the LLM subsets of seed 42: the main prompt (named features + retrieved
         neighbours) on validation and test, and the same prompt without neighbours (ablation
         "without retrieval context") on test. Every flow of the subset is sent, so that
         any threshold can be replayed without new LLM calls. Resumable.

    python experiments/s1_records.py --dataset wustl_ehms2020 [--seeds ...] [--llm]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import (run_main, CachedLLM, exists, llm_answers_path, llm_subset, load_protocol, log, novel_flags,
                    prepared, read_jsonl, records_path, seed_dir, split_arrays, write_jsonl, eval_sample)
from contrastiot.llm import PROMPTS, build_prompt, parse_answer
from contrastiot.memory import adaptive_vote, build_memories, search, weighted_vote


def flow_records(cfg, data, bmem, amem, Q, idx, y, ybin, novel):
    r = cfg["retrieval"]
    kl, ct = r["k_list"], r["conf_threshold"]
    classes = list(data.attack_le.classes_)
    Db, Ub = search(bmem, Q)
    Da, Ua = search(amem, Q)
    rows = []
    for n, i in enumerate(idx):
        b = adaptive_vote(bmem, Db[n], Ub[n], kl, ct)
        a = adaptive_vote(amem, Da[n], Ua[n], kl, ct)
        kl_, kc = weighted_vote(a.hood)
        ben_d = [d for _, d, c in b.hood.groups if c.get(0)]
        rec = {"index": int(i), "y": classes[y[n]], "is_attack": bool(ybin[n] == 1), "novel": bool(novel[n]),
               "b_pred": b.label, "b_conf": b.conf, "b_k": b.k, "b_n": int(b.hood.counts.sum()),
               "b_mixed_vector": any(len(c) > 1 for _, _, c in b.hood.groups),
               "b_d1": float(Db[n][0]), "b_d1_benign": float(min(ben_d)) if ben_d else None,
               "knn": classes[kl_] if kl_ >= 0 else None, "knn_conf": kc, "a_k": a.k, "a_n": int(a.hood.counts.sum()),
               "a_counts": {classes[j]: int(c) for j, c in enumerate(a.hood.counts) if c},
               "a_purity": float(a.hood.counts[y[n]] / max(a.hood.counts.sum(), 1)) if ybin[n] == 1 else None,
               "a_d1": float(Da[n][0]), "a_groups": [[d, {classes[j]: c for j, c in cc.items()}] for _, d, cc in a.hood.groups]}
        rows.append(rec)
    return rows


def run(ds, seed):
    cfg, data = prepared(ds)
    if all(exists(records_path(ds, seed, sp, kind)) for sp in ("val", "test") for kind in ("eval", "llm")):
        log(f"s1r {ds} seed {seed}: exists, skipped", "s1")
        return
    t0 = time.time()
    d = seed_dir(ds, seed)
    E = {sp: np.load(d / f"emb_{sp}.npy") for sp in ("train", "val", "test")}
    bmem, amem = build_memories(E["train"], data.y_train_bin, data.y_train_atk, len(data.attack_le.classes_),
                                cfg["retrieval"])
    info = {"binary": bmem.info, "attack": amem.info}
    pseed = load_protocol()["llm_seed"]
    for sp in ("val", "test"):
        X, y, ybin = split_arrays(data, sp)
        for kind, idx in (("eval", eval_sample(y, 42)), ("llm", llm_subset(cfg, y, sp, pseed))):
            rows = flow_records(cfg, data, bmem, amem, E[sp][idx], idx, y[idx], ybin[idx], novel_flags(data, sp, idx))
            write_jsonl(records_path(ds, seed, sp, kind), rows)
    (d / "memory_info.json").write_text(json.dumps(info, indent=1, default=float))
    log(f"s1r {ds} seed {seed}: records written in {time.time() - t0:.0f}s ({bmem.kind} binary, "
        f"{bmem.n_distinct}/{bmem.n_flows} distinct; attack {amem.n_distinct}/{amem.n_flows})", "s1")


def llm_answers(ds, limit=None):
    """LLM answers (main prompt; prompt without retrieval on test) for every flow of the LLM subsets.
    A flow whose call failed (after retries) is not written, so the next run retries it.
    `limit` (smoke tests only): first N flows per split."""
    cfg, data = prepared(ds)
    seed = load_protocol()["llm_seed"]
    lc = cfg["llm"]
    llm = CachedLLM(cfg)
    llm.check()
    classes = list(data.attack_le.classes_)
    names = list(data.feature_cols)
    a_tmpl = lc["prompt"] + "_no_retrieval"
    assert a_tmpl in PROMPTS
    for sp in ("val", "test"):
        X, _, _ = split_arrays(data, sp)
        path = llm_answers_path(ds, sp)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {r["index"] for r in read_jsonl(path)}
        recs = read_jsonl(records_path(ds, seed, sp, "llm"))[:limit]
        t0 = time.time()
        with open(path, "a") as fh:
            for n, r in enumerate(recs):
                if r["index"] in done:
                    continue
                x = X[r["index"]].tolist()
                hints = sorted(r["a_counts"], key=lambda c: -r["a_counts"][c])
                pb = build_prompt(lc["prompt"], x, hints, classes, lc.get("round_features"), lc.get("max_neighbor_hints"), names)
                tb = llm(pb)
                ta, la, ca, ra = None, None, None, None
                if sp == "test":                          # retrieval ablation: reported on test only
                    pa = build_prompt(a_tmpl, x, [], classes, lc.get("round_features"), lc.get("max_neighbor_hints"), names)
                    ta = llm(pa)
                if not tb or (sp == "test" and not ta):
                    continue                              # failed call: not recorded, retried by the next run
                lb, cb, rb = parse_answer(tb, classes)
                if ta:
                    la, ca, ra = parse_answer(ta, classes)
                fh.write(json.dumps({"index": r["index"], "llm_response": tb, "llm_label": lb, "llm_raw_conf": cb,
                                     "llm_reasoning": rb, "llm_latency_s": llm.store[llm.key(pb)].get("latency_s"),
                                     "A_named_response": ta, "A_named_label": la, "A_named_conf": ca,
                                     "A_named_reasoning": ra}) + "\n")
                fh.flush()
                if (n + 1) % 100 == 0:
                    log(f"s1 llm {ds} {sp}: {n + 1}/{len(recs)} flows ({time.time() - t0:.0f}s)", "s1")
        log(f"s1 llm {ds} {sp}: done ({llm.calls} new LLM calls so far)", "s1")
    llm.assert_ok(f"s1 llm {ds}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--llm", action="store_true", help="LLM answers for the LLM subsets (seed 42)")
    ap.add_argument("--limit", type=int, default=None, help="--llm smoke test: first N flows per split")
    args = ap.parse_args()
    if args.llm:
        llm_answers(args.dataset, args.limit)
    else:
        for seed in args.seeds or load_protocol()["seeds"]:
            run(args.dataset, seed)


if __name__ == "__main__":
    run_main(main)
