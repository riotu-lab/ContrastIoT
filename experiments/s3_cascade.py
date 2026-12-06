#!/usr/bin/env python
"""Step 3 -- full cascade (Algorithm 1): threshold selection, test results and ablations

Test configurations (same thresholds):
  full               Algorithm 1
  llm_free           Layer 1 + Layer 3 ("Without LLM")
  no_rag             LLM prompt without retrieved neighbours and no neighbour verification; the label
                     is accepted if min(c, 0.95) >= gamma_llm, otherwise no label
                     ("Without retrieval context or neighbor verification")
  no_binary_filter   every flow goes to Layer 2 ("Without binary filter")

    python experiments/s3_cascade.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import run_main, DATASETS, RESULTS, load_llm_records, load_protocol, log, minority_classes, prepared
from contrastiot.pipeline import calibrate

OUT = RESULTS / "s3_cascade"
MODES = ("full", "llm_free", "no_rag", "no_binary_filter")


def route(r, th, benign, classes, mode="full"):
    """One flow through Algorithm 1. Returns (prediction, layer, flagged)."""
    if mode != "no_binary_filter":
        if r["b_pred"] == 0 and r["b_conf"] >= th["binary"]:
            return benign, "L1", False
    if mode == "no_rag":
        lab, c = r.get("A_named_label"), r.get("A_named_conf") or 0.0
        if lab in classes and min(c, 0.95) >= th["llm"]:
            return lab, "L2", False
        return "Unknown", "L3", True
    if mode != "llm_free":
        lab = r.get("llm_label")
        if lab and r["a_counts"].get(lab, 0) > 0 and calibrate(r["llm_raw_conf"], lab, r["a_counts"]) >= th["llm"]:
            return lab, "L2", False
    return r["knn"], "L3", r["knn_conf"] < th["knn"]


def metrics(y_true, y_pred, layers, flags, benign, minority):
    y_true, y_pred = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    labels = sorted(set(y_true) | set(y_pred))
    f1s, recalls = [], {}
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        p = tp / max(np.sum(y_pred == c), 1)
        rc = tp / max(np.sum(y_true == c), 1)
        f1s.append(0 if p + rc == 0 else 2 * p * rc / (p + rc))
        if np.sum(y_true == c):
            recalls[c] = rc
    is_b, pred_b = y_true == benign, y_pred == benign
    mino = [recalls[c] for c in minority if c in recalls]
    layers = np.asarray(layers)
    return {"accuracy": float(np.mean(y_true == y_pred)), "macro_f1": float(np.mean(f1s)),
            "fpr": float(np.mean(~pred_b[is_b])) if is_b.any() else np.nan,
            "fnr": float(np.mean(pred_b[~is_b])) if (~is_b).any() else np.nan,     # attack released as benign
            "minority_recall": float(np.mean(mino)) if mino else np.nan, "flag_rate": float(np.mean(flags)),
            "pct_L1": 100 * float(np.mean(layers == "L1")), "pct_L2": 100 * float(np.mean(layers == "L2")),
            "pct_L3": 100 * float(np.mean(layers == "L3"))}


def evaluate(recs, th, benign, classes, minority, mode="full"):
    out = [route(r, th, benign, classes, mode) for r in recs]
    return metrics([r["y"] for r in recs], [o[0] for o in out], [o[1] for o in out], [o[2] for o in out],
                   benign, minority), out


def bootstrap(recs, th, benign, classes, minority, mode, n, seed=0):
    _, out = evaluate(recs, th, benign, classes, minority, mode)
    yt = np.array([r["y"] for r in recs], dtype=object)
    yp = np.array([o[0] for o in out], dtype=object)
    ly, fl = np.array([o[1] for o in out]), np.array([o[2] for o in out])
    rng = np.random.RandomState(seed)
    stats = [metrics(yt[i], yp[i], ly[i], fl[i], benign, minority)
             for i in (rng.randint(0, len(yt), len(yt)) for _ in range(n))]
    df = pd.DataFrame(stats)
    return df.quantile(0.025).to_dict(), df.quantile(0.975).to_dict()


def select(val_sweep, which, default, rule, tie_tol):
    """Best validation value; ties (within tie_tol) -> default, then lower leakage (FNR), then lower value."""
    s = val_sweep[val_sweep.varied == which]
    cands = s[s[rule] >= s[rule].max() - tie_tol]
    if np.isclose(cands["value"], default).any():
        return default
    return float(cands.sort_values(["fnr", "value"]).iloc[0]["value"])


def run(ds):
    P = load_protocol()
    tc = P["thresholds"]
    cfg, data = prepared(ds)
    benign, classes = cfg["data"]["benign_label"], [str(c) for c in data.attack_le.classes_]
    minority = minority_classes(cfg, data)
    default = tc["default"]
    recs = {sp: load_llm_records(ds, sp) for sp in ("val", "test")}
    rows = []
    for which, grid in tc["grid"].items():
        for v in grid:
            th = {**default, which: v}
            for sp in ("val", "test"):
                m, _ = evaluate(recs[sp], th, benign, classes, minority)
                rows.append({"varied": which, "value": v, "split": sp, **m})
    sweep = pd.DataFrame(rows)
    sweep[sweep.split == "val"].to_csv(OUT / f"sweep_val_{ds}.csv", index=False)          # selection
    sweep[sweep.split == "test"].to_csv(OUT / f"sensitivity_test_{ds}.csv", index=False)  # reporting only
    val = sweep[sweep.split == "val"]
    selected = {w: select(val, w, default[w], tc["selection_metric"], tc["tie_tol"]) for w in ("binary", "llm", "knn")}
    final = []
    for name, th in (("default", default), ("validation-selected", selected)):
        for mode in MODES:
            m, routed = evaluate(recs["test"], th, benign, classes, minority, mode)
            lo, hi = bootstrap(recs["test"], th, benign, classes, minority, mode, P["evaluation"]["bootstrap"])
            final.append({"thresholds": name, "configuration": mode, **{f"g_{k}": v for k, v in th.items()}, **m,
                          **{f"{k}_ci_lo": lo[k] for k in m}, **{f"{k}_ci_hi": hi[k] for k in m}})
            if mode == "full":
                pd.DataFrame([{"index": r["index"], "true_label": r["y"], "pred": o[0], "layer": o[1], "flagged": o[2]}
                              for r, o in zip(recs["test"], routed)]).to_csv(
                    OUT / f"test_predictions_{ds}_{name}.csv", index=False)
    pd.DataFrame(final).to_csv(OUT / f"test_results_{ds}.csv", index=False)
    summary = {"dataset": ds, "minority_classes": minority, "default": default, "selected": selected,
               "n_val": len(recs["val"]), "n_test": len(recs["test"])}
    (OUT / f"summary_{ds}.json").write_text(json.dumps(summary, indent=1))
    log(f"s3 {ds}: selected thresholds {selected}", "s3")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        run(ds)


if __name__ == "__main__":
    run_main(main)
