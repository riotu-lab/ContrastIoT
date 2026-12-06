#!/usr/bin/env python
"""Step 2 -- representation diagnostics and retrieval confidence over the five seeds (no LLM).

  encoder      NT-Xent loss, effective rank, distinct embeddings vs distinct inputs    
  memories     size, distinct vectors and label-conflicting vectors of each memory
  confidence   c_b (Layer 1) and c_knn (Layer 3) of correct and incorrect decisions on the
               validation evaluation samples, gamma_bin = 0.85                          

    python experiments/s2_representation.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import run_main, DATASETS, RESULTS, exists, load_protocol, log, read_jsonl, records_path, seed_dir

OUT = RESULTS / "s2_representation"
GB = 0.85


def confidence(ds):
    """Distribution of c_b and c_knn for correct and incorrect decisions, per seed and split."""
    rows = []
    for seed in load_protocol()["seeds"]:
        for sp in ("val", "test"):
            if not exists(records_path(ds, seed, sp, "eval")):
                continue
            f = pd.DataFrame(read_jsonl(records_path(ds, seed, sp, "eval")))
            okb = ((f.b_pred == 1) == f.is_attack).to_numpy()
            okk = (f.knn == f.y).to_numpy()
            a = f.is_attack.to_numpy()
            for name, v, ok, sel in (("c_b", f.b_conf.to_numpy(), okb, np.ones(len(f), bool)),
                                     ("c_knn", f.knn_conf.to_numpy(), okk, a)):
                for corr in (True, False):
                    x = v[sel & (ok == corr)]
                    rows.append({"dataset": ds, "seed": seed, "split": sp, "confidence": name, "correct": corr,
                                 "n": len(x),
                                 "pct_eq_1": 100 * float(np.mean(x >= 0.999)) if len(x) else np.nan,
                                 "pct_ge_085": 100 * float(np.mean(x >= GB)) if len(x) else np.nan,
                                 "values": json.dumps({f"{k:.3f}": int(c) for k, c in
                                                       zip(*np.unique(np.round(x, 3), return_counts=True))})})
    return rows


def mean_std(df, keys):
    num = [c for c in df.columns if c not in keys + ["seed"] and df[c].dtype.kind in "fiub"]
    a = df.groupby(keys)[num].agg(["mean", "std"])
    a.columns = [f"{x}_{y}" for x, y in a.columns]
    a["n_seeds"] = df.groupby(keys)["seed"].nunique()
    return a.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    C, E, M = [], [], []
    for ds in args.datasets:
        C += confidence(ds)
        for s in load_protocol()["seeds"]:
            p = seed_dir(ds, s) / "diagnostics.json"
            if p.exists():
                d = json.loads(p.read_text())
                d.pop("loss")
                E.append(d)
            p = seed_dir(ds, s) / "memory_info.json"
            if p.exists():
                for mem, info in json.loads(p.read_text()).items():
                    M.append({"dataset": ds, "seed": s, "memory": mem, **info})
        log(f"s2 {ds}: analysed", "s2")
    if C:
        pd.DataFrame(C).to_csv(OUT / "confidence_per_seed.csv", index=False)
    if E:
        E = pd.DataFrame(E)
        E.to_csv(OUT / "encoder_diagnostics_per_seed.csv", index=False)
        mean_std(E, ["dataset"]).to_csv(OUT / "encoder_diagnostics_mean_std.csv", index=False)
    if M:
        pd.DataFrame(M).to_csv(OUT / "memory_info.csv", index=False)


if __name__ == "__main__":
    run_main(main)
