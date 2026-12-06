"""Shared helpers of the experiment scripts (no PyTorch import: the FAISS-only steps use it too).

Result layout (results/):
  s1_records/<dataset>/{eval,llm}_{val,test}_seed<s>.jsonl[.gz]   per-flow retrieval records
  s1_llm_answers/<dataset>/llm_answers_{val,test}.jsonl[.gz]       LLM answers (seed 42)
  s0_data_audit/ ... s7_ragas/                                    outputs of each step
  paper/                                                          tables and figures of the paper
Large intermediates (prepared data, encoders, embeddings) go to cache/ and are not distributed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from contrastiot import data as D  # noqa: E402
from contrastiot import sampling  # noqa: E402
from contrastiot.config import CONFIG_DIR, DATASETS, data_root, load_config, load_protocol  # noqa: E402
from contrastiot.llm import LLMError, OllamaClient  # noqa: E402

CACHE = ROOT / "cache"            # large intermediates (prepared data, encoders, embeddings, LLM cache)
RESULTS = ROOT / "results"        # per-flow records, LLM answers, tables and figures
LOGS = ROOT / "logs"
NAMES = {"cicids2017": "CICIDS2017", "rtiot2022": "RT-IoT22", "wustl_ehms2020": "WUSTL-EHMS-2020"}


def run_main(main) -> None:
    """Run a step and, on success, leave without the interpreter's teardown (exit code 0).

    A FAISS / thread-pool destructor crashed once at interpreter exit (segfault) after a step had
    saved all its work; the queue would then retry, and finally stop, a step that had succeeded.
    All files are closed by the time main() returns. Errors still raise (exit code 1).
    """
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def log(msg: str, name: str = "contrastiot") -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGS / f"{name}.log", "a") as fh:
        fh.write(line + "\n")


def prepared(ds: str, data_dir=None):
    """Dataset config + PreparedData with the validation hold-out (cached; preprocessing fitted on
    the training split only)."""
    cfg = load_config(ds)
    path = CACHE / ds / "prepared.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return cfg, pickle.load(fh)
    sp = load_protocol()["split"]
    data = D.prepare(cfg, data_root(data_dir), validation_fraction=sp["validation_fraction"],
                     validation_seed=sp["validation_seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(data, fh, protocol=4)
    return cfg, data


def seed_dir(ds: str, seed) -> Path:
    return CACHE / ds / f"seed{seed}"


def split_arrays(data, split: str):
    """(X, fine labels, binary labels) of a split."""
    if split == "val":
        return data.X_val, data.y_val_atk, data.y_val_bin
    if split == "test":
        return data.X_test, data.y_test_atk, data.y_test_bin
    return data.X_train, data.y_train_atk, data.y_train_bin


def eval_sample(y, seed: int = 42):
    """LLM-free evaluation sample: stratified, up to n_eval flows, topped up so that every class has
    >= min_per_class flows (or all of them)."""
    from sklearn.model_selection import train_test_split
    ev = load_protocol()["evaluation"]
    n_eval, min_pc = ev["n_eval"], ev["min_per_class"]
    rng = np.random.RandomState(seed)
    n = len(y)
    if n <= n_eval:
        return np.arange(n)
    classes, counts = np.unique(y, return_counts=True)
    ok = np.where(np.isin(y, classes[counts >= 2]))[0]
    pick, _ = train_test_split(ok, train_size=n_eval, stratify=y[ok], random_state=seed)
    pick = set(pick.tolist())
    for c in classes:
        need = min_pc - sum(1 for i in pick if y[i] == c)
        if need > 0:
            pool = np.setdiff1d(np.where(y == c)[0], np.fromiter(pick, int))
            pick.update(rng.choice(pool, min(need, len(pool)), replace=False).tolist())
    return np.array(sorted(pick))


def stratified_min1(y, n: int, seed: int) -> np.ndarray:
    """n flows in proportion to the class shares, at least one per class (if the class exists)."""
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    if n >= len(y):
        return np.arange(len(y))
    quota = np.maximum(1, np.floor(n * counts / counts.sum()).astype(int))
    quota = np.minimum(quota, counts)
    while quota.sum() > n:                                  # trim the largest classes first
        quota[np.argmax(quota)] -= 1
    rest = n - quota.sum()                                  # distribute the remainder by largest share
    frac = n * counts / counts.sum() - np.floor(n * counts / counts.sum())
    for j in np.argsort(-frac):
        if rest == 0:
            break
        if quota[j] < counts[j]:
            quota[j] += 1
            rest -= 1
    pick = [rng.choice(np.where(y == c)[0], q, replace=False) for c, q in zip(classes, quota)]
    return np.sort(np.concatenate(pick))


def llm_subset(cfg, y, split: str, seed: int):
    """LLM subset of a split (1,000 validation / 2,000 test flows), drawn with the dataset's sampler."""
    ev = load_protocol()["evaluation"]
    n = ev["n_val_llm"] if split == "val" else ev["n_test_llm"]
    e = cfg["evaluation"]
    return np.sort(sampling.select(y, e["sampler"], n, seed, e.get("min_per_class", 2), e.get("max_per_class", 200)))


def row_keys(X) -> np.ndarray:
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


def novel_flags(data, split: str, idx) -> np.ndarray:
    """True if the flow's feature vector does not occur in the training split (exact copy)."""
    tr = row_keys(D.raw_feature_matrix(data, "train"))
    return ~np.isin(row_keys(D.raw_feature_matrix(data, split)[idx]), tr)


def minority_classes(cfg, data) -> list:
    share = data.train_df[cfg["data"]["label_col"]].value_counts(normalize=True) * 100
    return sorted(share[share < load_protocol()["evaluation"]["minority_share_pct"]].index.astype(str))


# ------------------------------------------------------------------------------ records
def records_path(ds, seed, split: str, kind: str) -> Path:
    """kind: 'eval' (LLM-free evaluation sample, five seeds) or 'llm' (LLM subset, retrieval fields)."""
    return RESULTS / "s1_records" / ds / f"{kind}_{split}_seed{seed}.jsonl"


def llm_answers_path(ds, split: str) -> Path:
    return RESULTS / "s1_llm_answers" / ds / f"llm_answers_{split}.jsonl"


def exists(path: Path) -> bool:
    """True if `path` or its gzip-compressed copy `path.gz` exists."""
    return path.exists() or Path(str(path) + ".gz").exists()


def read_jsonl(path: Path) -> list:
    """Rows of a JSON-lines file; reads `path.gz` when only the compressed copy exists."""
    gz = Path(str(path) + ".gz")
    if path.exists():
        text = path.read_text()
    elif gz.exists():
        with gzip.open(gz, "rt") as fh:
            text = fh.read()
    else:
        return []
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue                              # a line truncated by a crash
    return out


def write_jsonl(path: Path, rows) -> None:
    """Atomic write (temporary file + rename): a crash never leaves a truncated file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(path)


def load_llm_records(ds, split: str, strict: bool = True) -> list:
    """LLM-subset records of the LLM seed joined with the LLM answers (main prompt and the prompt
    without retrieval context).
    strict: raise unless EVERY flow of the subset has an answer (no silent partial results)."""
    seed = load_protocol()["llm_seed"]
    ans = {r["index"]: r for r in read_jsonl(llm_answers_path(ds, split))}
    recs = read_jsonl(records_path(ds, seed, split, "llm"))
    out = [{**r, **ans[r["index"]]} for r in recs if r["index"] in ans]
    if strict and (not recs or len(out) < len(recs)):
        raise RuntimeError(f"{ds} {split}: {len(out)} of {len(recs)} LLM-subset flows have LLM answers; "
                           "run (or finish) experiments/s1_records.py --llm first")
    return out


# ------------------------------------------------------------------------------ LLM cache
class CachedLLM:
    """Prompt-keyed cache around the Ollama client: a cached answer is reused only for an identical
    (model, options, prompt) triple. Latency of every live call is stored with the answer.

    Failed calls (timeout, server error, empty answer) are retried with back-off and are NEVER
    cached. A call that still fails returns "" (the flow is then handled as an unparseable answer,
    as in the original pipeline) and is counted; `assert_ok()` aborts the step when the share of
    failed calls exceeds llm_budget.max_failure_rate (protocol.yaml), so that a server problem
    cannot silently degrade the results.
    """

    def __init__(self, cfg: dict, options: dict | None = None):
        lc = cfg["llm"]
        self.model, self.options = lc["model"], {**(lc.get("options") or {}), **(options or {})}
        self.client = OllamaClient(self.model, lc["url"], self.options, lc.get("timeout", 120))
        self.path = CACHE / "llm_cache.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store = {r["key"]: r for r in read_jsonl(self.path) if (r.get("response") or "").strip()}
        lb = load_protocol()["llm_budget"]
        self.retries, self.backoff, self.max_fail = lb["retries"], lb["backoff_s"], lb["max_failure_rate"]
        self.calls = self.failures = 0

    def check(self) -> dict:
        info = self.client.check()
        log(f"LLM {self.model} options {self.options}: {json.dumps(info, default=str)}", "llm")
        return info

    def key(self, prompt: str) -> str:
        return hashlib.sha256(json.dumps([self.model, self.options, prompt], sort_keys=True).encode()).hexdigest()

    def _live(self, prompt: str):
        """(text, latency) of a live call with retries; ("", None) after the last failure."""
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                return self.client(prompt), time.perf_counter() - t0
            except LLMError as e:
                if attempt < self.retries:
                    time.sleep(self.backoff * 2 ** attempt)
                else:
                    self.failures += 1
                    log(f"LLM call failed after {self.retries + 1} tries: {e}", "llm")
        return "", None

    def __call__(self, prompt: str) -> str:
        k = self.key(prompt)
        if k in self.store:
            return self.store[k]["response"]
        self.calls += 1
        text, lat = self._live(prompt)
        if not text:
            return ""                                     # not cached: a later run retries it
        rec = {"key": k, "model": self.model, "options": self.options, "response": text, "latency_s": lat}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.store[k] = rec
        return text

    def assert_ok(self, what: str) -> None:
        rate = self.failures / max(self.calls, 1)
        log(f"{what}: {self.calls} live LLM calls, {self.failures} failed ({rate:.2%})", "llm")
        if rate > self.max_fail:
            raise RuntimeError(f"{what}: LLM failure rate {rate:.2%} > {self.max_fail:.2%}; "
                               "fix the Ollama server and re-run (finished answers are kept)")
