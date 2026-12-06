"""Unit tests of the method on toy data (seconds, no dataset, no LLM).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contrastiot.data import prepare  # noqa: E402
from contrastiot.llm import PROMPTS, build_prompt, parse_answer  # noqa: E402
from contrastiot.memory import adaptive_vote, build_memory, effective_nlist, search, weighted_vote  # noqa: E402
from contrastiot.pipeline import calibrate  # noqa: E402


def toy_memory(order):
    """18 identical vectors (13 attack, 5 benign) at the query point, plus far-away benign flows."""
    E = np.vstack([np.zeros((18, 4)), np.ones((30, 4)) * 5]).astype(np.float32)
    y = np.array([1] * 13 + [0] * 5 + [0] * 30)
    return build_memory(E[order], y[order], 2, "flat"), np.zeros((1, 4), np.float32)


def test_deduplication_counts():
    mem, _ = toy_memory(np.arange(48))
    assert mem.n_flows == 48 and mem.n_distinct == 2
    assert sorted(map(tuple, mem.counts.tolist())) == [(5, 13), (30, 0)]


def test_tie_aware_vote_is_order_independent():
    rng = np.random.RandomState(0)
    res = set()
    for _ in range(20):
        mem, q = toy_memory(rng.permutation(48))
        D, U = search(mem, q)
        v = adaptive_vote(mem, D[0], U[0], (3, 5, 7, 9), 0.75)
        res.add((v.label, round(v.conf, 6), int(v.hood.counts.sum())))
    assert res == {(1, round(13 / 18, 6), 18)}          # all 18 tied flows vote, whatever the order


def test_weighted_vote():
    mem, q = toy_memory(np.arange(48))
    D, U = search(mem, q)
    v = adaptive_vote(mem, D[0], U[0])
    assert weighted_vote(v.hood)[0] == 1


def test_ivf_nlist_adaptation():
    assert effective_nlist(11748, 1024)[0] == 256
    assert effective_nlist(1_511_978, 1024)[0] == 1024


def test_calibration_with_counts():
    assert abs(calibrate(0.99, "A", {"A": 3, "B": 1}) - 0.95 * 0.75) < 1e-12
    assert calibrate(0.9, "C", {"A": 3}) == 0.0


def test_prompts_use_feature_names():
    for name in ("cicids2017", "rtiot2022", "wustl_ehms2020"):
        p = build_prompt(name, [0.5, 1.0], ["X"], ["X", "Y"], 4, None, ["Flow Duration", "SYN Flag Count"])
        assert "Flow Duration" in p and '"f0"' not in p and "X" in p
        assert "{neighbors}" not in PROMPTS[name + "_no_retrieval"]
    assert parse_answer('{"attack_type": "ARP_poisoning", "confidence": 0.9}')[0] == "ARP_poisioning"


def test_preprocessing_roles(tmp_path):
    rng = np.random.RandomState(0)
    n = 400
    df = pd.DataFrame({"no": np.arange(n), "port": rng.randint(1, 65535, n), "bytes": rng.lognormal(10, 3, n),
                       "const": 7.0, "label": rng.choice(["BENIGN", "X"], n)})
    (tmp_path / "toy.csv").write_text(df.to_csv(index=False))
    cfg = {"name": "toy", "data": {"path": "toy.csv", "label_col": "label", "binary_col": "b", "binary_from_label": True,
                                   "benign_label": "BENIGN", "drop_columns": ["no"], "clean": "none", "remove_constant": True,
                                   "transform": "signed_log", "no_log_columns": ["port"],
                                   "split": {"test_size": 0.2, "random_state": 42}}}
    d = prepare(cfg, tmp_path, validation_fraction=0.1)
    assert d.feature_cols == ["port", "bytes"]
    assert d.roles["dropped_identifier"] == ["no"] and d.roles["dropped_constant"] == ["const"]
    assert d.roles["log"] == ["bytes"] and d.roles["linear"] == ["port"]
    assert np.allclose(d.X_train.mean(0), 0, atol=1e-5)
