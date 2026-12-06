"""Stage 2: dual FAISS vector memories and the k-NN votes.

Binary memory    every training flow, labels benign (0) / attack (1)
Attack memory    training attack flows only, fine-grained attack labels

Duplicate flows: each DISTINCT embedding is indexed once, together with the IDs, labels and
multiplicity n_j(c) of its member flows, so the vote still counts every stored flow.

Index per memory (dataset config, ``retrieval``):
  flat  exact faiss.IndexFlatL2 (default)
  ivf   faiss.IndexIVFFlat (CICIDS2017 binary memory). nlist is reduced to the largest power of
        two that leaves >= 39 vectors per list when the memory is too small; k-means is trained on
        <= 100,000 vectors (seed 0).
  hnsw  faiss.IndexHNSWFlat (scalability study only)

Tie-aware neighbourhood: the nearest stored vectors until at least k training
flows are covered, plus every stored vector at exactly the distance of the last one. The vote
therefore does not depend on the order in which the index returns equally distant flows.

Adaptive vote: k grows through k_list = {3, 5, 7, 9} until the majority share reaches
c_stop; the vote at k = 9 is used otherwise. Distance-weighted vote of Layer 3:
w_j = 1 / (d_j + 1e-6) over the flows of the adaptive neighbourhood.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import faiss
import numpy as np

SEARCH_K = 16           # distinct vectors retrieved per query (>= max(k_list) flows always)
MIN_PER_LIST = 39       # FAISS k-means: minimum training points per centroid
EPS = 1e-6


@dataclass
class Memory:
    index: faiss.Index
    labels: np.ndarray            # (n_flows,) label of every stored flow, memory order
    members: np.ndarray           # flow positions grouped by distinct vector
    offsets: np.ndarray           # (n_distinct + 1,) group boundaries in `members`
    counts: np.ndarray            # (n_distinct, n_labels) label counts n_j(c) per distinct vector
    n_labels: int
    kind: str
    info: dict = field(default_factory=dict)
    _keep: list = field(default_factory=list)      # objects FAISS needs alive (IVF quantizer)

    @property
    def n_flows(self) -> int:
        return len(self.labels)

    @property
    def n_distinct(self) -> int:
        return len(self.offsets) - 1


def distinct(X: np.ndarray):
    """Exact-duplicate grouping of the rows of X: (first index, inverse, counts)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    v = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    _, first, inv, cnt = np.unique(v, return_index=True, return_inverse=True, return_counts=True)
    return first, inv.ravel(), cnt


def effective_nlist(n: int, nlist: int) -> tuple[int, str]:
    if n >= MIN_PER_LIST * nlist:
        return nlist, "as configured"
    nl = max(1, 2 ** int(np.floor(np.log2(max(n / MIN_PER_LIST, 1)))))
    return nl, f"adapted: {n} vectors < {MIN_PER_LIST} x {nlist}"


def make_index(U: np.ndarray, kind: str, nlist: int = 1024, nprobe: int = 16, train_max: int = 100_000,
               hnsw_m: int = 32, ef_search: int = 64):
    """FAISS index over the rows of U; returns (index, info, objects to keep alive)."""
    d = U.shape[1]
    keep, info = [], {"index": kind}
    if kind == "flat":
        ix = faiss.IndexFlatL2(d)
    elif kind == "ivf":
        nl, why = effective_nlist(len(U), nlist)
        q = faiss.IndexFlatL2(d)
        keep.append(q)
        ix = faiss.IndexIVFFlat(q, d, nl)
        T = U if len(U) <= train_max else U[np.random.RandomState(0).choice(len(U), train_max, replace=False)]
        ix.train(np.ascontiguousarray(T))
        ix.nprobe = nprobe
        info.update(nlist=nl, nlist_rule=why, nprobe=nprobe, kmeans_train_n=len(T))
    elif kind == "hnsw":
        ix = faiss.IndexHNSWFlat(d, hnsw_m)
        ix.hnsw.efSearch = ef_search
        info.update(M=hnsw_m, efSearch=ef_search)
    else:
        raise ValueError(f"unknown index kind {kind}")
    ix.add(np.ascontiguousarray(U, dtype=np.float32))
    return ix, info, keep


def build_memory(emb: np.ndarray, labels: np.ndarray, n_labels: int, kind: str = "flat", **index_kw) -> Memory:
    labels = np.asarray(labels, dtype=np.int64)
    first, inv, cnt = distinct(emb)
    order = np.argsort(inv, kind="stable")
    offsets = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    counts = np.zeros((len(cnt), n_labels), dtype=np.int32)
    np.add.at(counts, (inv, labels), 1)
    ix, info, keep = make_index(np.asarray(emb, dtype=np.float32)[first], kind, **index_kw)
    info.update(n_flows=len(labels), n_distinct=len(cnt), duplicate_flows_pct=100 * (1 - len(cnt) / max(len(labels), 1)),
                conflicting_vectors=int(((counts > 0).sum(1) > 1).sum()))
    return Memory(ix, labels, order, offsets, counts, n_labels, kind, info, keep)


def with_index(mem: Memory, U: np.ndarray, kind: str, **index_kw) -> Memory:
    """Same flows, labels and groups as `mem` with another index over its distinct vectors U."""
    ix, info, keep = make_index(U, kind, **index_kw)
    info.update({k: v for k, v in mem.info.items() if k not in info and k != "index"})
    return Memory(ix, mem.labels, mem.members, mem.offsets, mem.counts, mem.n_labels, kind, info, keep)


def distinct_vectors(mem: Memory) -> np.ndarray:
    """The distinct vectors of a memory, in index order."""
    return mem.index.reconstruct_n(0, mem.n_distinct)


def build_memories(train_emb, y_train_bin, y_train_atk, n_classes: int, rcfg: dict):
    """Binary memory (every training flow) and attack-only memory (training attacks)."""
    kw = {k: rcfg[k] for k in ("nlist", "nprobe") if k in rcfg}
    binary = build_memory(train_emb, y_train_bin, 2, rcfg.get("binary_index", "flat"), **kw)
    atk = np.asarray(y_train_bin) == 1
    attack = build_memory(np.asarray(train_emb)[atk], np.asarray(y_train_atk)[atk], n_classes,
                          rcfg.get("attack_index", "flat"), **kw)
    return binary, attack


def search(mem: Memory, Q: np.ndarray, k: int = SEARCH_K, batch: int = 4096):
    Q = np.ascontiguousarray(np.atleast_2d(Q), dtype=np.float32)
    k = min(k, mem.index.ntotal)
    D, U = [], []
    for i in range(0, len(Q), batch):
        d, u = mem.index.search(Q[i:i + batch], k)
        D.append(d)
        U.append(u)
    return np.concatenate(D), np.concatenate(U)


@dataclass
class Neighbourhood:
    counts: np.ndarray        # label counts over the neighbourhood flows
    labels: np.ndarray        # flow labels, nearest first (ties: majority label first)
    dists: np.ndarray         # squared L2 distance of each flow
    groups: list              # [(distinct id, distance, {label: count}), ...]


def neighbourhood(mem: Memory, d_row, u_row, k: int) -> Neighbourhood:
    """Tie-aware neighbourhood of at least k training flows."""
    counts = np.zeros(mem.n_labels, dtype=np.int64)
    labs, dists, groups = [], [], []
    n, d_cut = 0, None
    for d, u in zip(d_row, u_row):
        if u < 0:
            continue
        if d_cut is not None and d > d_cut:
            break
        c = mem.counts[u].astype(np.int64)
        order_l = np.repeat(np.argsort(-c, kind="stable"), np.sort(c)[::-1])
        counts += c
        labs.append(order_l)
        dists.append(np.full(len(order_l), d, dtype=np.float64))
        groups.append((int(u), float(d), {int(j): int(c[j]) for j in np.nonzero(c)[0]}))
        n += int(c.sum())
        if n >= k and d_cut is None:
            d_cut = d                     # keep adding vectors at exactly this distance
    labels = np.concatenate(labs) if labs else np.empty(0, dtype=np.int64)
    dists = np.concatenate(dists) if dists else np.empty(0)
    return Neighbourhood(counts, labels, dists, groups)


@dataclass
class Vote:
    label: int
    conf: float
    k: int
    hood: Neighbourhood


def adaptive_vote(mem: Memory, d_row, u_row, k_list=(3, 5, 7, 9), conf_threshold=0.75) -> Vote:
    """Adaptive tie-aware majority vote; conf_threshold is c_stop."""
    for k in k_list:
        h = neighbourhood(mem, d_row, u_row, k)
        total = h.counts.sum()
        lab = int(np.argmax(h.counts))
        conf = float(h.counts[lab] / total) if total else 0.0
        if conf >= conf_threshold:
            break
    return Vote(lab, conf, k, h)


def weighted_vote(h: Neighbourhood) -> tuple[int, float]:
    """Distance-weighted vote over the neighbourhood flows: (label, c_knn)."""
    if not len(h.labels):
        return -1, 0.0
    w = 1.0 / (h.dists + EPS)
    scores = np.bincount(h.labels, weights=w)
    lab = int(np.argmax(scores))
    return lab, float(scores[lab] / scores.sum())


def query(mem: Memory, emb, k_list=(3, 5, 7, 9), conf_threshold=0.75) -> Vote:
    """Single-flow retrieval + adaptive vote (used by the cascade)."""
    D, U = search(mem, emb)
    return adaptive_vote(mem, D[0], U[0], k_list, conf_threshold)
