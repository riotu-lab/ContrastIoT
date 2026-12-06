#!/usr/bin/env python
"""Step 0 -- data audit and preprocessing.

Per dataset: split sizes, removed columns (non-numeric, identifiers, constant), log-scaled and linear
features, input size d, exact duplicate training flows, feature vectors carrying more than one label,
and the share of validation / test flows with an exact copy in the training split.
Also caches the preprocessed splits used by every later step (cache/<dataset>/prepared.pkl) and stops
if any preprocessed input is NaN or infinite.

    python experiments/s0_data_audit.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import run_main, DATASETS, RESULTS, log, prepared, row_keys
from contrastiot.data import raw_feature_matrix

OUT = RESULTS / "s0_data_audit"


def audit(ds):
    cfg, data = prepared(ds)
    dc = cfg["data"]
    tr = data.train_df
    all_cols = [c for c in tr.columns if c not in (dc["label_col"], dc["binary_col"])]
    non_numeric = [c for c in all_cols if c not in tr.select_dtypes(include=[np.number]).columns]
    R = raw_feature_matrix(data, "train")
    q1, q3 = np.percentile(R, [25, 75], axis=0)
    keys = row_keys(R)
    g = pd.DataFrame({"k": keys, "y": data.y_train_atk}).groupby("k").y.nunique()
    conf = set(g[g > 1].index)
    row = {"dataset": ds, "train_flows": len(tr), "val_flows": len(data.val_df), "test_flows": len(data.test_df),
           "columns_in_file": len(all_cols) + 2, "non_numeric_removed": non_numeric,
           "identifiers_removed": data.roles["dropped_identifier"], "constant_removed": data.roles["dropped_constant"],
           "d_inputs": len(data.feature_cols), "n_log": len(data.roles["log"]), "linear_no_log": data.roles["linear"],
           "nan_or_inf_train": int((~np.isfinite(R)).sum()), "iqr_zero_features": int((q3 - q1 == 0).sum()),
           "max_abs_value": float(np.abs(R).max()), "duplicate_train_flows_pct": 100 * (1 - len(set(keys)) / len(keys)),
           "conflicting_label_vectors": len(conf), "flows_in_conflicting_vectors": int(np.isin(keys, list(conf)).sum())}
    for sp in ("val", "test"):
        row[f"{sp}_with_training_copy_pct"] = 100 * np.isin(row_keys(raw_feature_matrix(data, sp)), keys).mean()
    per_class = pd.Series(np.isin(row_keys(raw_feature_matrix(data, "val")), keys)).groupby(
        data.attack_le.classes_[data.y_val_atk]).mean().mul(100).round(2).to_dict()
    row["val_with_training_copy_pct_by_class"] = per_class
    row["classes_train"] = pd.Series(data.attack_le.classes_[data.y_train_atk]).value_counts().to_dict()
    bad = {sp: int((~np.isfinite(X)).sum()) for sp, X in (("train", data.X_train), ("val", data.X_val), ("test", data.X_test))}
    row["non_finite_model_inputs"] = bad
    if any(bad.values()):                 # would become NaN embeddings: stop before any training
        raise ValueError(f"{ds}: non-finite preprocessed inputs {bad}; set data.clean: dropna")
    log(f"s0 {ds}: d={row['d_inputs']} ({row['n_log']} log), duplicates {row['duplicate_train_flows_pct']:.1f} %, "
        f"conflicting vectors {len(conf)}", "s0")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [audit(ds) for ds in args.datasets]
    (OUT / "data_audit.json").write_text(json.dumps(rows, indent=1, default=str))
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(OUT / "data_audit.csv", index=False)


if __name__ == "__main__":
    run_main(main)
