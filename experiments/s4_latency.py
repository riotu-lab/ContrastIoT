#!/usr/bin/env python
"""Step 4 -- inference latency and computational cost.

  encode            encoder forward pass for one flow (GPU, synchronised)
  binary_retrieval  Layer 1: binary-memory search + adaptive vote
  attack_retrieval  attack-memory search + vote (flows escalated by Layer 1)
  llm               Layer 2: prompt + LLM generation + parsing
  fallback          Layer 3: distance-weighted vote
  end_to_end        everything above for that flow

Thresholds: validation-selected (step 3). FAISS search uses one CPU thread (single-flow inference).
Flows whose live LLM call fails are excluded and counted; the step aborts above
llm_budget.max_failure_rate.

    python experiments/s4_latency.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import threading
import time

import faiss
import numpy as np
import pandas as pd
import psutil
import torch

from common import run_main, DATASETS, RESULTS, load_protocol, log, prepared, seed_dir, split_arrays
from contrastiot.encoder import build_encoder
from contrastiot.llm import LLMError, OllamaClient
from contrastiot.memory import build_memories
from contrastiot.pipeline import Cascade
from contrastiot.utils import device as pick_device

OUT = RESULTS / "s4_latency"
STAGES = ["encode", "binary_retrieval", "attack_retrieval", "llm", "fallback", "end_to_end"]


class PeakRSS:
    def __init__(self):
        self.peak, self._stop, self.proc = 0, False, psutil.Process()

    def __enter__(self):
        def loop():
            while not self._stop:
                self.peak = max(self.peak, self.proc.memory_info().rss)
                time.sleep(0.05)
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join()


def gpu_info():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
        return q
    except FileNotFoundError:
        return "no GPU"


def thresholds(ds):
    P = load_protocol()
    p = RESULTS / "s3_cascade" / f"summary_{ds}.json"
    if p.exists():
        s = json.loads(p.read_text())
        if "selected" in s:
            return s["selected"], "validation-selected"
    return P["thresholds"]["default"], "default"


def run(ds, dev):
    P = load_protocol()
    lc_ = P["latency"]
    cfg, data = prepared(ds)
    seed = P["llm_seed"]
    d = seed_dir(ds, seed)
    model = build_encoder(data.X_train.shape[1], cfg["encoder"]).to(dev)
    model.load_state_dict(torch.load(d / "encoder.pt", map_location=dev))
    model.eval()
    emb_train = np.load(d / "emb_train.npy")
    bmem, amem = build_memories(emb_train, data.y_train_bin, data.y_train_atk, len(data.attack_le.classes_), cfg["retrieval"])
    faiss.omp_set_num_threads(lc_["faiss_threads"])
    lc = cfg["llm"]
    llm = OllamaClient(lc["model"], lc["url"], lc.get("options"), lc.get("timeout", 120))
    model_info = llm.check()
    th, th_src = thresholds(ds)
    cascade = Cascade(cfg, bmem, amem, data.attack_le.classes_, llm, data.feature_cols, data.benign_label, th)
    X, y, _ = split_arrays(data, "test")
    order = np.random.RandomState(0).permutation(len(y))       # natural test distribution
    rows, failed, n_llm = [], 0, 0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with PeakRSS() as rss:
        for n, i in enumerate(order):
            timed = n - lc_["warmup"]
            if timed >= lc_["max_flows"] or (timed >= lc_["n_flows"] and n_llm >= lc_["min_llm_flows"]):
                break
            i = int(i)
            t0 = time.perf_counter()
            with torch.no_grad():
                e = model.encode(torch.from_numpy(X[i:i + 1]).to(dev))
                if dev == "cuda":
                    torch.cuda.synchronize()
                e = e.cpu().numpy()[0]
            t_enc = time.perf_counter() - t0
            cascade.timings = {}
            try:
                dec = cascade.predict(i, e, X[i].tolist(), str(data.attack_le.classes_[y[i]]))
            except LLMError as err:
                failed += 1
                log(f"s4 {ds}: live LLM call failed for flow {i} ({err}); flow excluded", "s4")
                continue
            total = time.perf_counter() - t0
            if n < lc_["warmup"]:
                continue
            n_llm += "llm" in cascade.timings
            rows.append({"index": i, "layer": dec.layer, "llm_called": "llm" in cascade.timings,
                         "correct": dec.predicted_label == dec.true_label, "encode": t_enc,
                         **{s: cascade.timings.get(s, 0.0) for s in STAGES[1:5]}, "end_to_end": total})
    df = pd.DataFrame(rows)
    rate = failed / max(len(df) + failed, 1)
    if rate > P["llm_budget"]["max_failure_rate"]:
        raise RuntimeError(f"s4 {ds}: {failed} live LLM calls failed ({rate:.2%}); fix Ollama and re-run")
    df.to_csv(OUT / f"latency_per_flow_{ds}.csv", index=False)
    summ = []
    for s in STAGES:
        v = df[s] if s in ("encode", "binary_retrieval", "end_to_end") else df.loc[df[s] > 0, s]
        if len(v):
            summ.append({"dataset": ds, "stage": s, "n_flows_with_stage": len(v), "mean_ms": 1e3 * v.mean(),
                         "p50_ms": 1e3 * v.quantile(.5), "p95_ms": 1e3 * v.quantile(.95), "p99_ms": 1e3 * v.quantile(.99)})
    for name, cond in (("end_to_end | exit at L1", df.layer == "L1"), ("end_to_end | reaches LLM", df.llm_called)):
        v = df.loc[cond, "end_to_end"]
        if len(v):
            summ.append({"dataset": ds, "stage": name, "n_flows_with_stage": len(v), "mean_ms": 1e3 * v.mean(),
                         "p50_ms": 1e3 * v.quantile(.5), "p95_ms": 1e3 * v.quantile(.95), "p99_ms": 1e3 * v.quantile(.99)})
    pd.DataFrame(summ).to_csv(OUT / f"latency_summary_{ds}.csv", index=False)
    gq = gpu_info()
    info = {"dataset": ds, "n_flows": len(df), "n_flows_reaching_llm": int(df["llm_called"].sum()),
            "failed_llm_calls_excluded": failed, "sampling": "random flows of the full test split",
            "llm_model_identity": model_info,
            "warmup": lc_["warmup"], "thresholds": th, "thresholds_source": th_src,
            "throughput_fps_sequential": len(df) / df["end_to_end"].sum(),
            "llm_invocation_rate": float(df["llm_called"].mean()),
            "exit_layer_pct": (df["layer"].value_counts(normalize=True) * 100).round(2).to_dict(),
            "accuracy_on_these_flows": float(df["correct"].mean()), "peak_process_rss_mb": rss.peak / 2 ** 20,
            "peak_encoder_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None,
            "gpu": gq, "cpu": platform.processor() or platform.machine(),
            "cpu_count": psutil.cpu_count(), "ram_total_gb": psutil.virtual_memory().total / 2 ** 30,
            "faiss_threads": lc_["faiss_threads"], "llm_model": lc["model"], "llm_options": lc.get("options"),
            "prompt": lc["prompt"], "torch": torch.__version__, "faiss": faiss.__version__,
            "memories": {"binary": bmem.info, "attack": amem.info}}
    (OUT / f"latency_info_{ds}.json").write_text(json.dumps(info, indent=1, default=float))
    log(f"s4 {ds}: e2e mean {1e3 * df['end_to_end'].mean():.1f} ms, LLM rate {info['llm_invocation_rate']:.1%}", "s4")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pick_device(args.device)
    for ds in args.datasets:
        run(ds, dev)


if __name__ == "__main__":
    run_main(main)
