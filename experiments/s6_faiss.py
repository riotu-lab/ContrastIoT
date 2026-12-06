#!/usr/bin/env python
"""Step 6 -- scalability of the vector memories.

CICIDS2017, seed-42 embeddings.

FAISS only (no PyTorch). Every (experiment, memory) runs in its own subprocess, which isolates
timing and peak memory. All indexes see the same embeddings and queries.
Queries:
  timing  validation flows (protocol faiss: 100 warm-up, then 3 x 2,000 single-query searches, 1 CPU thread)
  votes   every flow of the validation evaluation sample (the s1 'eval' records)

  grid    deduplicated memories: exact Flat vs IVF (nlist x nprobe grid) vs HNSW, plus a
          complete (non-deduplicated) Flat for the effect of deduplication. Reported: build time,
          index + mapping size, peak RSS, Recall@9 over distinct vectors (ID and tie-aware),
          latency of search + tie-aware vote (mean / P95 / P99), QPS, and decisions vs exact Flat
  hybrid  A Flat+Flat, B IVF+IVF, C IVF+Flat (used in the main experiments), D Flat+IVF; IVF
          configurations selected on validation (rule below); per-flow retrieval measured
          sequentially (binary search + vote, then attack search + vote only when Layer 1 escalates)
          and estimated as L_bin + r * L_atk
  growth  training flows in random stream order (seed 42): 100,000 first, then batches of 200,000;
          new flows identical to a stored vector only increase its counts; the IVF quantizer is
          trained on the first batch only; every step is compared with exact Flat on the same content

Selection of the IVF configurations (validation, fixed before running):
  binary  zero additional Layer-1 attack leaks vs exact Flat, then the smallest routing
          disagreement, then the lowest mean latency
  attack  minority-class recall equal to exact Flat and Layer-3 label disagreement within 0.05 pp
          of the smallest, then the lowest mean latency
Zero additional errors on the validation attacks bounds the true rate only (rule of three).

    python experiments/s6_faiss.py            # all parts
    python experiments/s6_faiss.py report     # tables and figures from finished parts
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from common import run_main, CACHE, NAMES, RESULTS, eval_sample, load_protocol, log, minority_classes, prepared, read_jsonl, records_path, seed_dir

OUT = RESULTS / "s6_faiss"
WORK = CACHE / "s6_faiss"
THREADS = os.cpu_count()
TIE_TOL = 1e-5


def proto():
    return load_protocol()["faiss"]


def rss(field="VmHWM"):
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) / 1024
    return float("nan")


# ============================================================================== shared (worker side)
def setup():
    from contrastiot.memory import build_memory
    P = load_protocol()
    ds = proto()["dataset"]
    cfg, data = prepared(ds)
    d = seed_dir(ds, P["llm_seed"])
    E, Ev = np.load(d / "emb_train.npy"), np.load(d / "emb_val.npy")
    vidx = eval_sample(data.y_val_atk, 42)
    nq = proto()["n_queries"]
    qsel = np.sort(np.random.RandomState(0).choice(len(vidx), min(nq, len(vidx)), replace=False))
    Qv = np.ascontiguousarray(Ev[vidx])
    atk = data.y_train_bin == 1
    mems = {"binary": (E, data.y_train_bin, 2), "attack": (E[atk], data.y_train_atk[atk], len(data.attack_le.classes_))}
    return cfg, data, mems, Qv, qsel, build_memory


def latency(fn, Q):
    import faiss
    p = proto()
    faiss.omp_set_num_threads(1)
    for q in Q[:p["warmup"]]:
        fn(q[None])
    lat = []
    for _ in range(p["repeats"]):
        for q in Q[p["warmup"]:p["warmup"] + p["timed"]]:
            t = time.perf_counter()
            fn(q[None])
            lat.append(time.perf_counter() - t)
    faiss.omp_set_num_threads(THREADS)
    lat = np.array(lat) * 1e3
    return {"lat_mean_ms": lat.mean(), "lat_p95_ms": np.percentile(lat, 95), "lat_p99_ms": np.percentile(lat, 99),
            "qps_single_thread": 1e3 / lat.mean()}


def votes(mem, cfg, Q):
    from contrastiot.memory import adaptive_vote, search, weighted_vote
    r = cfg["retrieval"]
    D, U = search(mem, Q)
    out = []
    for n in range(len(Q)):
        v = adaptive_vote(mem, D[n], U[n], r["k_list"], r["conf_threshold"])
        out.append((v.label, v.conf, *weighted_vote(v.hood)))
    return np.array(out, dtype=float), D, U


def size_mb(mem):
    import faiss
    return faiss.serialize_index(mem.index).nbytes / 2 ** 20


def mapping_mb(mem):
    return sum(a.nbytes for a in (mem.labels, mem.members, mem.offsets, mem.counts)) / 2 ** 20


# ============================================================================== grid worker
def grid_jobs(memname):
    """One job per index (all nprobe values of one IVF nlist share the job); each writes its own rows."""
    p = proto()
    return (["flat_complete", "flat"] + [f"ivf{a}" for a in p["grid"][memname]["nlist"]] + ["hnsw"])


def job_rows(memname, job):
    return WORK / "grid_rows" / f"{memname}_{job}.json"


def w_grid(memname, job):
    """One grid job in its own process (a FAISS build segfaulted once on this hardware; a crash now
    costs one job, which is retried). The exact reference (deduplicated Flat) is computed by the
    'flat' job and stored for the others."""
    import faiss
    from contrastiot.memory import distinct_vectors, search, with_index
    faiss.omp_set_num_threads(THREADS)
    cfg, data, mems, Qv, qsel, build_memory = setup()
    X, lab, nl = mems[memname]
    Qt = Qv[qsel]
    p = proto()
    rows, base = [], rss("VmRSS")
    (WORK / "grid_rows").mkdir(parents=True, exist_ok=True)
    if job == "flat_complete":                  # complete (non-deduplicated) exact Flat: effect of deduplication
        t0 = time.perf_counter()
        full = faiss.IndexFlatL2(X.shape[1])
        full.add(np.ascontiguousarray(X, dtype=np.float32))
        rows.append({"memory": memname, "index": "flat_complete", "n_indexed": int(full.ntotal), "n_flows": len(X),
                     "build_s": time.perf_counter() - t0, "index_MB": faiss.serialize_index(full).nbytes / 2 ** 20,
                     "mapping_MB": 0.0, **latency(lambda q: full.search(q, 9), Qt)})
    else:
        t0 = time.perf_counter()
        ref = build_memory(X, lab, nl, "flat")
        ref_build = time.perf_counter() - t0
        refp = WORK / f"ref_{memname}.npz"
        if job == "flat":
            Dr, Ur = search(ref, Qt, 9)
            np.savez(refp, D=Dr, U=Ur)
        else:
            z = np.load(refp)
            Dr, Ur = z["D"], z["U"]
        if job == "flat":
            configs = [("flat", {})]
        elif job == "hnsw":
            configs = [("hnsw", {"hnsw_m": p["hnsw"]["M"], "ef_search": p["hnsw"]["efSearch"]})]
        else:
            configs = [("ivf", {"nlist": int(job[3:]), "nprobe": b}) for b in p["grid"][memname]["nprobe"]]
        U = distinct_vectors(ref) if job != "flat" else None
        built = None
        for kind, kw in configs:
            t0 = time.perf_counter()
            if kind == "flat":
                mem, b_s = ref, ref_build
            elif built is not None:                 # same IVF, other nprobe
                mem, b_s = built
                mem.index.nprobe = kw["nprobe"]
            else:
                mem = with_index(ref, U, kind, **kw)
                b_s = time.perf_counter() - t0 + ref_build          # index + deduplication (as for Flat)
                built = (mem, b_s)
            D, Uq = search(mem, Qt, 9)
            ok = Uq >= 0
            id_rec = np.mean([len(set(a[a >= 0]) & set(b)) / 9 for a, b in zip(Uq, Ur)])
            tie = float(np.mean((D <= Dr[:, -1:] + TIE_TOL) & ok))
            row = {"memory": memname, "index": kind, **{k: v for k, v in kw.items()}, "n_indexed": mem.n_distinct,
                   "n_flows": mem.n_flows, "build_s": b_s, "index_MB": size_mb(mem), "mapping_MB": mapping_mb(mem),
                   "process_peak_rss_above_data_MB_so_far": rss() - base, "recall9_id": id_rec, "recall9_tie_aware": tie,
                   **latency(lambda q: votes(mem, cfg, q), Qt)}
            t0 = time.perf_counter()
            V, _, _ = votes(mem, cfg, Qv)
            row["batch_votes_s"] = time.perf_counter() - t0
            name = f"{memname}_{kind}" + "".join(f"_{k}{v}" for k, v in kw.items())
            np.save(WORK / f"votes_{name}.npy", V)
            row["name"] = name
            rows.append(row)
            log(f"s6 grid {name}: tie-aware recall {tie:.4f}, {row['lat_mean_ms']:.3f} ms", "s6")
    out = job_rows(memname, job)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=float))
    tmp.replace(out)


# ============================================================================== hybrid worker
def w_hybrid():
    import faiss
    from contrastiot.memory import adaptive_vote, distinct_vectors, search, with_index
    faiss.omp_set_num_threads(THREADS)
    cfg, data, mems, Qv, qsel, build_memory = setup()
    sel = json.loads((WORK / "selection.json").read_text())
    r = cfg["retrieval"]
    M = {}
    for memname in ("binary", "attack"):
        X, lab, nl = mems[memname]
        ref = build_memory(X, lab, nl, "flat")
        M[(memname, "flat")] = ref
        M[(memname, "ivf")] = with_index(ref, distinct_vectors(ref), "ivf", **sel[memname])
    Qt = Qv[qsel]
    p = proto()
    faiss.omp_set_num_threads(1)
    rows = []
    for name, bk, ak in (("A", "flat", "flat"), ("B", "ivf", "ivf"), ("C", "ivf", "flat"), ("D", "flat", "ivf")):
        bm, am = M[("binary", bk)], M[("attack", ak)]

        def one(q):
            D, U = search(bm, q)
            v = adaptive_vote(bm, D[0], U[0], r["k_list"], r["conf_threshold"])
            esc = not (v.label == 0 and v.conf >= load_protocol()["thresholds"]["default"]["binary"])
            if esc:
                D, U = search(am, q)
                adaptive_vote(am, D[0], U[0], r["k_list"], r["conf_threshold"])
            return esc
        for q in Qt[:p["warmup"]]:
            one(q[None])
        tt, esc_n = [], 0
        for _ in range(p["repeats"]):
            for q in Qt[p["warmup"]:p["warmup"] + p["timed"]]:
                t = time.perf_counter()
                esc_n += one(q[None])
                tt.append(time.perf_counter() - t)
        tt = np.array(tt) * 1e3
        rows.append({"config": name, "binary_index": bk, "attack_index": ak, "escalation_rate_timed": esc_n / len(tt),
                     "cascade_retrieval_mean_ms": tt.mean(), "cascade_retrieval_p95_ms": np.percentile(tt, 95),
                     "cascade_retrieval_p99_ms": np.percentile(tt, 99)})
        log(f"s6 hybrid {name}: {tt.mean():.3f} ms/flow", "s6")
    (WORK / "hybrid.json").write_text(json.dumps(rows, default=float))


# ============================================================================== growth worker
class Growing:
    """Deduplicated memory that grows by batches (FAISS index over distinct vectors)."""

    def __init__(self, index, n_labels):
        from contrastiot.memory import Memory
        self.Memory, self.index, self.n_labels = Memory, index, n_labels
        self.key, self.counts, self.groups, self.labels = {}, [], [], []

    def add(self, X, lab, first_flow):
        X = np.ascontiguousarray(X, dtype=np.float32)
        new = []
        for j, (row, l) in enumerate(zip(X, lab)):
            k = row.tobytes()
            u = self.key.get(k)
            if u is None:
                u = len(self.counts)
                self.key[k] = u
                self.counts.append(np.zeros(self.n_labels, np.int32))
                self.groups.append([])
                new.append(j)
            self.counts[u][l] += 1
            self.groups[u].append(first_flow + j)
            self.labels.append(int(l))
        if new:
            self.index.add(X[new])

    def memory(self):
        sizes = [len(g) for g in self.groups]
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        members = np.concatenate([np.array(g, np.int64) for g in self.groups])
        return self.Memory(self.index, np.array(self.labels, np.int64), members, offsets, np.array(self.counts),
                           self.n_labels, "growing")


def w_growth():
    import faiss
    from contrastiot.memory import effective_nlist, search
    faiss.omp_set_num_threads(THREADS)
    cfg, data, mems, Qv, qsel, _ = setup()
    sel = json.loads((WORK / "selection.json").read_text())
    p = proto()["growth"]
    E, yb, ya = mems["binary"][0], data.y_train_bin, data.y_train_atk
    nlab = len(data.attack_le.classes_)
    perm = np.random.RandomState(42).permutation(len(E))
    steps = list(range(p["start"], len(E), p["step"])) + [len(E)]
    init = perm[:p["start"]]
    G = {}
    for memname, rows_, nl in (("binary", init, 2), ("attack", init[yb[init] == 1], nlab)):
        T = np.unique(np.ascontiguousarray(E[rows_], dtype=np.float32), axis=0)
        nlist, why = effective_nlist(len(T), sel[memname]["nlist"])
        q = faiss.IndexFlatL2(E.shape[1])
        ivf = faiss.IndexIVFFlat(q, E.shape[1], nlist)
        ivf.train(T)
        ivf.nprobe = sel[memname]["nprobe"]
        G[(memname, "ivf")] = (Growing(ivf, nl), q, nlist, why)
        G[(memname, "flat")] = (Growing(faiss.IndexFlatL2(E.shape[1]), nl), None, None, None)
    Qt = Qv[qsel]
    rows, prev = [], 0
    count = {"binary": 0, "attack": 0}
    WORK.mkdir(parents=True, exist_ok=True)
    for m in steps:
        batch = perm[prev:m]
        add = {"binary": (E[batch], yb[batch]), "attack": (E[batch][yb[batch] == 1], ya[batch][yb[batch] == 1])}
        for memname in ("binary", "attack"):
            Xb, lb = add[memname]
            ref = None
            for kind in ("flat", "ivf"):
                g = G[(memname, kind)][0]
                t0 = time.perf_counter()
                g.add(Xb, lb, count[memname])
                add_s = time.perf_counter() - t0
                mem = g.memory()
                D, U = search(mem, Qt, 9)
                if kind == "flat":
                    ref = (D, U)
                tie = float(np.mean((D <= ref[0][:, -1:] + TIE_TOL) & (U >= 0)))
                row = {"step_flows": m, "memory": memname, "index": kind, "n_flows": mem.n_flows,
                       "n_distinct": mem.n_distinct, "batch_added": len(lb), "add_s": add_s,
                       "index_MB": faiss.serialize_index(mem.index).nbytes / 2 ** 20, "recall9_tie_aware": tie,
                       **latency(lambda q: search(mem, q, 9), Qt)}
                if kind == "ivf":
                    row.update(nlist=G[(memname, kind)][2], nlist_rule=G[(memname, kind)][3])
                rows.append(row)
                V, _, _ = votes(mem, cfg, Qv)
                np.save(WORK / f"growth_{m}_{memname}_{kind}.npy", V)
            count[memname] += len(lb)
        (WORK / "growth_partial.json").write_text(json.dumps(rows, default=float))
        log(f"s6 growth step {m}", "s6")
        prev = m
    (WORK / "growth.json").write_text(json.dumps(rows, default=float))


# ============================================================================== driver / analysis
def truth():
    P = load_protocol()
    ds = proto()["dataset"]
    recs = read_jsonl(records_path(ds, P["llm_seed"], "val", "eval"))
    return pd.DataFrame(recs)[["index", "y", "is_attack", "novel"]]


def decisions(Vb, Va, cfg, classes, T, gb):
    exit_ = (Vb[:, 0] == 0) & (Vb[:, 1] >= gb)
    knn = np.array([classes[int(i)] if i >= 0 else None for i in Va[:, 2]], dtype=object)
    return exit_, knn


def detect(exit_, knn, T, minority, ref=None):
    a = T.is_attack.to_numpy()
    out = {"leaked": int(exit_[a].sum()), "leakage_pct": 100 * exit_[a].mean(), "benign_exit_pct": 100 * exit_[~a].mean()}
    from sklearn.metrics import f1_score
    ya = T.y.to_numpy()[a]
    labs = sorted(set(ya))
    out["attack_mF1"] = f1_score(ya, knn[a], labels=labs, average="macro", zero_division=0)
    rec = {c: np.mean(knn[a][ya == c] == c) for c in labs}
    mino = [rec[c] for c in labs if c in minority]
    out["minority_recall"] = float(np.mean(mino)) if mino else np.nan
    if ref is not None:
        ex_r, knn_r = ref
        out.update(new_leaks_vs_flat=int((exit_ & ~ex_r)[a].sum()), routing_differs_vs_flat=int((exit_ != ex_r).sum()),
                   L3_label_differs_vs_flat_pct=100 * float(np.mean(knn[a] != knn_r[a])))
    return out


def select(G):
    sel = {}
    b = G[(G.memory == "binary") & (G["index"] == "ivf")]
    b = b[b.new_leaks_vs_flat == b.new_leaks_vs_flat.min()]
    b = b[b.routing_differs_vs_flat == b.routing_differs_vs_flat.min()]
    r = b.sort_values("lat_mean_ms").iloc[0]
    sel["binary"] = {"nlist": int(r.nlist), "nprobe": int(r.nprobe)}
    a = G[(G.memory == "attack") & (G["index"] == "ivf")]
    fm = G[(G.memory == "attack") & (G["index"] == "flat")].minority_recall.iloc[0]
    a = a[np.isclose(a.minority_recall, fm, equal_nan=True)]
    a = a[a.L3_label_differs_vs_flat_pct <= a.L3_label_differs_vs_flat_pct.min() + 0.05]
    r = a.sort_values("lat_mean_ms").iloc[0]
    sel["attack"] = {"nlist": int(r.nlist), "nprobe": int(r.nprobe)}
    return sel


def grid_table(cfg, data, T, minority):
    rows = []
    gb = load_protocol()["thresholds"]["default"]["binary"]
    Vref = {m: np.load(WORK / f"votes_{m}_flat.npy") for m in ("binary", "attack")}
    ref = decisions(Vref["binary"], Vref["attack"], cfg, data.attack_le.classes_, T, gb)
    for memname in ("binary", "attack"):
        for r in json.loads((WORK / f"grid_{memname}.json").read_text()):
            if r["index"] == "flat_complete":
                rows.append(r)
                continue
            V = np.load(WORK / f"votes_{r['name']}.npy")
            Vb, Va = (V, Vref["attack"]) if memname == "binary" else (Vref["binary"], V)
            ex, knn = decisions(Vb, Va, cfg, data.attack_le.classes_, T, gb)
            rows.append({**r, **detect(ex, knn, T, minority, ref)})
    return pd.DataFrame(rows), ref


def figures(G, Gr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid_c = "#0b0b0b", "#52514e", "#e2e1dd"
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    mk = ["o", "s", "^", "D"]

    def style(ax, title, xl, yl):
        ax.set_title(title, fontsize=9, color=ink, loc="left")
        ax.set_xlabel(xl, fontsize=8, color=ink)
        ax.set_ylabel(yl, fontsize=8, color=ink)
        ax.grid(color=grid_c, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=muted, labelsize=7)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=300)
    for ax, memname in zip(axes, ("binary", "attack")):
        v = G[G.memory == memname]
        for j, nl in enumerate(sorted(v.nlist.dropna().unique())):
            g = v[(v["index"] == "ivf") & (v.nlist == nl)].sort_values("nprobe")
            ax.plot(g.lat_mean_ms, g.recall9_tie_aware, color=pal[j], marker=mk[j], ms=5, lw=2, mec="white", mew=0.8,
                    label=f"IVF nlist={int(nl)}")
            if memname == "attack":
                for _, r in g.iterrows():
                    ax.annotate(str(int(r.nprobe)), (r.lat_mean_ms, r.recall9_tie_aware), xytext=(0, 5),
                                textcoords="offset points", ha="center", fontsize=6, color=pal[j])
        for kind, m_, c_ in (("flat", "D", ink), ("hnsw", "X", pal[3])):
            r = v[v["index"] == kind]
            if len(r):
                ax.scatter(r.lat_mean_ms, r.recall9_tie_aware, marker=m_, s=30, color=c_, zorder=4,
                           label="FlatL2 (exact)" if kind == "flat" else "HNSW")
        ax.set_xscale("log")
        style(ax, f"{memname.capitalize()} memory" + (" (labels: nprobe)" if memname == "attack" else
                                                      " (nprobe 8-64 left to right)"),
              "Mean latency, search + vote (ms, 1 thread)", "Tie-aware Recall@9")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png",):
        fig.savefig(OUT / f"fig_recall_vs_latency.{ext}")
    plt.close(fig)
    if Gr is not None and len(Gr):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=300, sharey=True)
        for ax, memname in zip(axes, ("binary", "attack")):
            for j, kind in enumerate(("flat", "ivf")):
                g = Gr[(Gr.memory == memname) & (Gr["index"] == kind)].sort_values("n_flows")
                ax.plot(g.n_flows, g.lat_mean_ms, color=pal[j], marker=mk[j], ms=5, lw=2, mec="white", mew=0.8,
                        label="FlatL2" if kind == "flat" else "IVF (incremental)")
                ax.vlines(g.n_flows, g.lat_mean_ms, g.lat_p95_ms, color=pal[j], lw=1, alpha=0.6)
            ax.set_yscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}k"))
            style(ax, f"{memname.capitalize()} memory, incremental growth", "Stored flows", "Search latency (ms)")
        axes[0].legend(frameon=False, fontsize=7, loc="upper left")
        fig.text(0.995, 0.01, f"{NAMES[proto()['dataset']]} embeddings, seed 42; 1 CPU thread; markers: mean, bars: up to P95",
                 ha="right", fontsize=6, color=muted)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        for ext in ("png",):
            fig.savefig(OUT / f"fig_latency_vs_memory_size.{ext}")
        plt.close(fig)


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = proto()["dataset"]
    cfg, data = prepared(ds)
    T = truth()
    minority = set(minority_classes(cfg, data))
    G, ref = grid_table(cfg, data, T, minority)
    G.to_csv(OUT / "grid.csv", index=False)
    sel = select(G)
    (WORK / "selection.json").write_text(json.dumps(sel))
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    gb = load_protocol()["thresholds"]["default"]["binary"]
    if (WORK / "hybrid.json").exists():
        H = pd.DataFrame(json.loads((WORK / "hybrid.json").read_text()))
        name = {"flat": lambda m: f"{m}_flat", "ivf": lambda m: f"{m}_ivf_nlist{sel[m]['nlist']}_nprobe{sel[m]['nprobe']}"}
        lat = G.set_index("name").lat_mean_ms
        det = []
        for _, h in H.iterrows():
            Vb = np.load(WORK / f"votes_{name[h.binary_index]('binary')}.npy")
            Va = np.load(WORK / f"votes_{name[h.attack_index]('attack')}.npy")
            ex, knn = decisions(Vb, Va, cfg, data.attack_le.classes_, T, gb)
            r_esc = 1 - ex.mean()
            det.append({**h.to_dict(), **detect(ex, knn, T, minority, ref), "escalation_rate_val": r_esc,
                        "estimated_ms": lat[name[h.binary_index]("binary")] + r_esc * lat[name[h.attack_index]("attack")]})
        H = pd.DataFrame(det)
        a = H[H.config == "A"].iloc[0]
        H["measured_saving_vs_A_pct"] = 100 * (1 - H.cascade_retrieval_mean_ms / a.cascade_retrieval_mean_ms)
        H["estimated_saving_vs_A_pct"] = 100 * (1 - H.estimated_ms / a.estimated_ms)
        H.to_csv(OUT / "hybrid.csv", index=False)
    Gr = None
    gp = WORK / ("growth.json" if (WORK / "growth.json").exists() else "growth_partial.json")
    if gp.exists():
        Gr = pd.DataFrame(json.loads(gp.read_text()))
        det = []
        for m in sorted(Gr.step_flows.unique()):
            r0 = decisions(np.load(WORK / f"growth_{m}_binary_flat.npy"), np.load(WORK / f"growth_{m}_attack_flat.npy"),
                           cfg, data.attack_le.classes_, T, gb)
            for kind in ("flat", "ivf"):
                ex, knn = decisions(np.load(WORK / f"growth_{m}_binary_{kind}.npy"),
                                    np.load(WORK / f"growth_{m}_attack_{kind}.npy"), cfg, data.attack_le.classes_, T, gb)
                det.append({"step_flows": m, "index": kind, **detect(ex, knn, T, minority, r0)})
        Gr = Gr.merge(pd.DataFrame(det), on=["step_flows", "index"], how="left")
        Gr.to_csv(OUT / "growth.csv", index=False)
    figures(G, Gr)
    log(f"s6 report written; selection {sel}", "s6")


def run_worker(*args, timeout=7200):
    """A part in its own process group, with a time limit; retried once (native crashes seen on this
    hardware). Returns True on success."""
    import os
    import signal
    for attempt in (1, 2):
        proc = subprocess.Popen([sys.executable, __file__, "worker", *args], start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = "timeout"
        if code == 0:
            return True
        log(f"s6 worker {args}: FAILED with return code {code} (try {attempt})", "s6")
    return False


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "worker":
        part = sys.argv[2]
        return {"grid": lambda: w_grid(sys.argv[3], sys.argv[4]), "hybrid": w_hybrid, "growth": w_growth}[part]()
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        return report()
    failed = []
    for memname in ("binary", "attack"):
        for job in grid_jobs(memname):          # 'flat' first among the deduplicated jobs: it stores the reference
            if not job_rows(memname, job).exists() and not run_worker("grid", memname, job):
                failed.append(f"grid {memname} {job}")
        jobs = [job_rows(memname, j) for j in grid_jobs(memname)]
        if all(p.exists() for p in jobs):
            rows = [r for p in jobs for r in json.loads(p.read_text())]
            (WORK / f"grid_{memname}.json").write_text(json.dumps(rows, default=float))
    if failed:
        raise RuntimeError(f"s6: grid jobs failed twice: {failed}; re-run to retry (finished jobs are kept)")
    report()                                       # writes the IVF selection used below
    if not (WORK / "hybrid.json").exists() and not run_worker("hybrid"):
        raise RuntimeError("s6: hybrid part failed twice; re-run to retry")
    if not (WORK / "growth.json").exists() and not run_worker("growth"):
        raise RuntimeError("s6: growth part failed twice; re-run to retry")
    report()


if __name__ == "__main__":
    run_main(main)
