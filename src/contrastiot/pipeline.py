"""Stage 3: hierarchical retrieval-augmented inference (Algorithm 1).

Layer 1  binary memory, adaptive vote; benign exit if the vote is benign and c_b >= gamma_bin
Layer 2  attack memory, adaptive vote -> neighbour labels -> LLM; the LLM label is accepted if it
         is carried by a neighbour and c_llm = min(c_raw, 0.95) x agreement >= gamma_llm
Layer 3  distance-weighted vote over the same neighbours (terminal); flagged for analyst review
         when c_knn < gamma_knn

Agreement = share of the LLM label among the training flows of the tie-aware neighbourhood.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .llm import build_prompt, parse_answer
from .memory import Memory, query, weighted_vote


@dataclass
class Decision:
    index: int
    true_label: str
    predicted_label: str
    layer: str                        # L1 / L2 / L3
    confidence: float
    flagged: bool = False
    b_pred: int = -1
    b_conf: float = 0.0
    neighbor_counts: dict = field(default_factory=dict)
    llm_label: str | None = None
    llm_raw_confidence: float | None = None
    llm_reasoning: str = ""
    llm_response: str = ""


def agreement(label, counts: dict) -> float:
    total = sum(counts.values())
    return counts.get(label, 0) / total if total else 0.0


def calibrate(raw_conf: float, label, counts: dict) -> float:
    """Adjusted confidence c_llm: min(c_raw, 0.95) x share of the LLM label among the
    neighbours. A label carried by no neighbour gets 0 (the 0.5 cap for unsupported labels is then multiplied by 0)."""
    return min(raw_conf, 0.95) * agreement(label, counts)


class Cascade:
    def __init__(self, cfg, binary_mem: Memory, attack_mem: Memory, classes, llm, feature_names,
                 benign_label, thresholds: dict):
        self.cfg, self.llm = cfg, llm
        self.binary_mem, self.attack_mem = binary_mem, attack_mem
        self.classes, self.feature_names, self.benign_label = list(classes), list(feature_names), benign_label
        self.th = thresholds                       # {"binary": .., "llm": .., "knn": ..}
        r = cfg["retrieval"]
        self.k_list, self.conf_th = r["k_list"], r["conf_threshold"]
        self.timings = None                        # dict -> per-stage wall-clock seconds (latency study)

    def _tick(self, stage, t0):
        if self.timings is not None:
            self.timings[stage] = self.timings.get(stage, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    def prompt(self, features, counts_named: dict):
        lc = self.cfg["llm"]
        order = sorted(counts_named, key=lambda c: -counts_named[c])
        return build_prompt(lc["prompt"], features, order, self.classes, lc.get("round_features"),
                            lc.get("max_neighbor_hints"), self.feature_names)

    def predict(self, idx, emb, features, true_label) -> Decision:
        t = time.perf_counter()
        b = query(self.binary_mem, emb, self.k_list, self.conf_th)                       # Layer 1
        t = self._tick("binary_retrieval", t)
        if b.label == 0 and b.conf >= self.th["binary"]:
            return Decision(idx, true_label, self.benign_label, "L1", b.conf, b_pred=0, b_conf=b.conf)
        a = query(self.attack_mem, emb, self.k_list, self.conf_th)                       # Layer 2
        counts = {self.classes[j]: int(c) for j, c in enumerate(a.hood.counts) if c}
        t = self._tick("attack_retrieval", t)
        text = self.llm(self.prompt(features, counts))
        label, raw, reasoning = parse_answer(text, self.classes)
        t = self._tick("llm", t)
        base = dict(b_pred=b.label, b_conf=b.conf, neighbor_counts=counts, llm_label=label,
                    llm_raw_confidence=raw, llm_reasoning=reasoning, llm_response=text)
        c = calibrate(raw, label, counts) if label else 0.0
        if label and counts.get(label, 0) > 0 and c >= self.th["llm"]:
            return Decision(idx, true_label, label, "L2", c, **base)
        k_lab, k_conf = weighted_vote(a.hood)                                            # Layer 3
        self._tick("fallback", t)
        if k_lab < 0:                       # no attack neighbour retrieved: no k-NN decision possible
            return Decision(idx, true_label, "Unknown", "L3", 0.0, flagged=True, **base)
        return Decision(idx, true_label, self.classes[k_lab], "L3", k_conf, flagged=k_conf < self.th["knn"], **base)
