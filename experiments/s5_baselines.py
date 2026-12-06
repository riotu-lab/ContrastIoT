#!/usr/bin/env python
"""Step 5 -- supervised baselines on identical splits and inputs.

Random Forest, XGBoost and an MLP are trained on exactly the flows the ContrastIoT memories are built
from (training split minus the validation hold-out), on the same preprocessed features, for every
seed. They are evaluated on the 2,000-flow test subset (the flows of the cascade results) and on the
full test split; the median single-flow prediction latency is measured for seed 42.

Each (dataset, seed, model) runs in its own process with a time limit (killed and retried once if
it hangs). A finished model writes cache/s5/<dataset>_<seed>_<model>.json and is not re-run.

ContrastIoT rows on the same test subset:
  ContrastIoT (full cascade)       step-3 predictions, default and validation-selected thresholds
  ContrastIoT w/o LLM (L1 + L3)    every seed, default thresholds, from the step-1 records

    python experiments/s5_baselines.py [--datasets ...] [--only "Random Forest" ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from common import CACHE, DATASETS, RESULTS, llm_subset, load_protocol, log, prepared, read_jsonl, records_path, run_main

OUT = RESULTS / "s5_baselines"
WORK = CACHE / "s5"
MODELS = {"rf": "Random Forest", "xgb": "XGBoost", "mlp": "MLP (2 hidden layers)"}


def scores(y_true, y_pred):
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_w": p, "recall_w": r,
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0)}


def latency(predict, X, repeats):
    """Batch-1 latency (200 flows x repeats) and batch throughput."""
    one = X[:200]
    predict(one[:10])
    t = []
    for _ in range(repeats):
        for i in range(len(one)):
            t0 = time.perf_counter()
            predict(one[i:i + 1])
            t.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    predict(X)
    return {"lat_ms_p50": 1e3 * np.median(t), "lat_ms_p95": 1e3 * np.percentile(t, 95),
            "throughput_batch_fps": len(X) / (time.perf_counter() - t0)}


# ============================================================================== worker (one model)
def fit_mlp(X, y, n_classes, cfg, seed, dev):
    import torch
    from torch import nn
    from contrastiot.utils import seed_everything

    layers, prev = [], X.shape[1]
    for h in cfg["hidden"]:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()]
        prev = h
    seed_everything(seed)
    model = nn.Sequential(*layers, nn.Linear(prev, n_classes)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    for _ in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            if len(b) < 2:
                continue
            loss = nn.functional.cross_entropy(model(Xt[b].to(dev)), yt[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    def predict(Xq):
        with torch.no_grad():
            return torch.cat([model(torch.from_numpy(Xq[i:i + 8192]).to(dev)).argmax(1).cpu()
                              for i in range(0, len(Xq), 8192)]).numpy()
    return predict


def worker(ds, seed, key):
    P = load_protocol()
    bc = P["baselines"]
    cfg, data = prepared(ds)
    Xtr, ytr, Xte, yte = data.X_train, data.y_train_atk, data.X_test, data.y_test_atk
    sub = llm_subset(cfg, yte, "test", P["llm_seed"])
    t0 = time.time()
    if key == "rf":
        from sklearn.ensemble import RandomForestClassifier
        predict = RandomForestClassifier(random_state=seed, **bc["random_forest"]).fit(Xtr, ytr).predict
    elif key == "xgb":
        from xgboost import XGBClassifier
        predict = XGBClassifier(random_state=seed, device=bc.get("xgboost_device", "cpu"),
                                **bc["xgboost"]).fit(Xtr, ytr).predict
    else:
        import torch
        predict = fit_mlp(Xtr, ytr, len(data.attack_le.classes_), bc["mlp"], seed,
                          "cuda" if torch.cuda.is_available() else "cpu")
    train_s = time.time() - t0
    lat = latency(predict, Xte, bc["latency_repeats"]) if seed == P["llm_seed"] else {}
    rows = [{"dataset": ds, "method": MODELS[key], "seed": seed, "eval": "test LLM subset",
             **scores(yte[sub], predict(Xte[sub])), "train_s": train_s, **lat},
            {"dataset": ds, "method": MODELS[key], "seed": seed, "eval": "full test split", **scores(yte, predict(Xte))}]
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"{ds}_{seed}_{key}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=float))
    tmp.replace(path)
    log(f"s5 {ds} seed {seed} {MODELS[key]}: macro-F1 {rows[0]['macro_f1']:.4f} ({train_s:.0f}s)", "s5")


# ============================================================================== driver
def run_worker(ds, seed, key, timeout):
    """One model in its own process group; killed (with all its threads) if it exceeds the time limit
    -- a crashed XGBoost worker once stayed a zombie with live threads and blocked the step."""
    import os
    import signal
    proc = subprocess.Popen([sys.executable, __file__, "worker", ds, str(seed), key], start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return "timeout"


def run(ds, only=None):
    P = load_protocol()
    cfg, data = prepared(ds)
    keys = [k for k, name in MODELS.items() if not only or name in only]
    rows, missing = [], []
    for seed in P["seeds"]:
        for key in keys:
            path = WORK / f"{ds}_{seed}_{key}.json"
            for attempt in (1, 2):
                if path.exists():
                    break
                code = run_worker(ds, seed, key, P["baselines"].get("worker_timeout_s", 3600))
                if code != 0:
                    log(f"s5 {ds} seed {seed} {MODELS[key]}: worker exited with code {code} (try {attempt})", "s5")
            if path.exists():
                rows += json.loads(path.read_text())
            else:
                missing.append(f"{MODELS[key]} seed {seed}")
        recs = read_jsonl(records_path(ds, seed, "test", "llm"))
        if recs:
            gb = P["thresholds"]["default"]["binary"]
            pred = [cfg["data"]["benign_label"] if (r["b_pred"] == 0 and r["b_conf"] >= gb) else r["knn"] for r in recs]
            rows.append({"dataset": ds, "method": "ContrastIoT w/o LLM (L1 + L3)", "seed": seed, "eval": "test LLM subset",
                         **scores([r["y"] for r in recs], pred)})
    for th in ("default", "validation-selected"):
        p = RESULTS / "s3_cascade" / f"test_predictions_{ds}_{th}.csv"
        if p.exists():
            t = pd.read_csv(p)
            rows.append({"dataset": ds, "method": f"ContrastIoT ({th} thresholds)", "seed": P["llm_seed"],
                         "eval": "test LLM subset", **scores(t.true_label.astype(str), t.pred.astype(str))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"baselines_raw_{ds}.csv", index=False)
    m = ["accuracy", "precision_w", "recall_w", "macro_f1", "weighted_f1"]
    agg = df.groupby(["method", "eval"])[m].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(OUT / f"baselines_summary_{ds}.csv", index=False)
    return missing


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "worker":
        return worker(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    missing = {ds: run(ds, args.only) for ds in args.datasets}
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        raise RuntimeError(f"s5: models that failed twice: {missing}; tables written without them; re-run to retry")


if __name__ == "__main__":
    run_main(main)
