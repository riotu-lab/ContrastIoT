#!/usr/bin/env python
"""Step 1a -- Stage 1: train the self-supervised encoder (NT-Xent, no labels) for every seed and store
the embeddings of the training, validation and test splits.

Diagnostics per seed (cache/<dataset>/seed<s>/diagnostics.json):
NT-Xent loss per epoch, NaN/Inf count, embedding norms, effective rank (20,000 training flows), and
distinct embeddings vs distinct inputs (collapse check). Existing encoders are loaded, not retrained.

    python experiments/s1_encode.py --dataset wustl_ehms2020 [--seeds 42 13 ...]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common import run_main, log, load_protocol, prepared, seed_dir
from contrastiot.encoder import build_encoder, encode, train_encoder
from contrastiot.memory import distinct
from contrastiot.utils import device as pick_device, seed_everything


def eff_rank(M):
    s = M[np.random.RandomState(0).choice(len(M), min(20000, len(M)), replace=False)]
    sv = np.linalg.svd(s - s.mean(0), compute_uv=False)
    p = sv / sv.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def run(ds, seed, dev):
    cfg, data = prepared(ds)
    d = seed_dir(ds, seed)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "diagnostics.json").exists():
        log(f"s1 {ds} seed {seed}: exists, skipped", "s1")
        return
    ecfg = cfg["encoder"]
    model = build_encoder(data.X_train.shape[1], ecfg).to(dev)
    if (d / "encoder.pt").exists():
        model.load_state_dict(torch.load(d / "encoder.pt", map_location=dev))
        hist = json.loads((d / "loss.json").read_text())
    else:
        seed_everything(seed)
        t0 = time.time()
        model, hist = train_encoder(data.X_train, ecfg, dev, log=lambda m: None)
        torch.save(model.state_dict(), d / "encoder.pt")
        (d / "loss.json").write_text(json.dumps(hist))
        log(f"s1 {ds} seed {seed}: encoder trained in {time.time() - t0:.0f}s, loss {hist[0]:.4f} -> {hist[-1]:.4f}", "s1")
    E = {}
    for sp, X in (("train", data.X_train), ("val", data.X_val), ("test", data.X_test)):
        E[sp] = encode(model, X, dev, ecfg["encode_batch_size"])
        np.save(d / f"emb_{sp}.npy", E[sp])
    allE = np.vstack(list(E.values()))
    norms = np.linalg.norm(allE, axis=1)
    diag = {"dataset": ds, "seed": seed, "loss": hist, "loss_first": hist[0], "loss_last": hist[-1],
            "nan_inf": int((~np.isfinite(allE)).sum()), "norm_min": float(norms.min()), "norm_max": float(norms.max()),
            "eff_rank": eff_rank(E["train"]), "emb_dim": int(E["train"].shape[1]),
            "distinct_embeddings_pct": 100 * len(distinct(E["train"])[2]) / len(E["train"]),
            "distinct_embeddings_1e-5_pct": 100 * len(distinct(np.round(E["train"], 5))[2]) / len(E["train"]),
            "distinct_inputs_pct": 100 * len(distinct(data.X_train)[2]) / len(data.X_train),
            "input_dim": int(data.X_train.shape[1])}
    (d / "diagnostics.json").write_text(json.dumps(diag, indent=1))
    log(f"s1 {ds} seed {seed}: eff. rank {diag['eff_rank']:.1f}, distinct {diag['distinct_embeddings_pct']:.2f} % "
        f"(inputs {diag['distinct_inputs_pct']:.2f} %)", "s1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    dev = pick_device(args.device)
    for seed in args.seeds or load_protocol()["seeds"]:
        run(args.dataset, seed, dev)


if __name__ == "__main__":
    run_main(main)
