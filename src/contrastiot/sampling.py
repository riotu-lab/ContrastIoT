"""Selection of the LLM evaluation subsets.

LLM inference is expensive, so the full cascade is evaluated on 1,000 validation flows (threshold
selection) and 2,000 test flows per dataset, drawn with a fixed seed:

  capped_per_class           CICIDS2017, RT-IoT22: at most 200 flows per class (so that rare attack
                             classes are kept), then trimmed or topped up at random to n
  one_per_class_then_random  WUSTL-EHMS-2020: one flow per class, the rest at random
                             (natural class distribution)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _class_indices(y):
    groups = defaultdict(list)
    for idx, label in enumerate(y):
        groups[label].append(idx)
    return groups


def capped_per_class(y, n, rng, min_per_class=2, max_per_class=200):
    """Up to ``max_per_class`` flows per class, then trimmed or topped up to ``n`` at random."""
    picked = []
    for _, idx in _class_indices(y).items():
        idx = rng.permutation(idx)
        take = min(max(min_per_class, len(idx)), max_per_class)
        picked.extend(idx[:take])
    picked = np.array(picked)
    if len(picked) > n:
        picked = rng.choice(picked, n, replace=False)
    elif len(picked) < n:
        pool = np.array(sorted(set(range(len(y))) - set(picked.tolist())))
        extra = rng.choice(pool, min(n - len(picked), len(pool)), replace=False)
        picked = np.concatenate([picked, extra])
    return picked


def one_per_class_then_random(y, n, rng):
    """One random flow per class, the rest drawn at random, then shuffled."""
    picked = [rng.choice(np.where(y == cls)[0]) for cls in np.unique(y)]
    pool = np.array(sorted(set(range(len(y))) - set(picked)))
    picked.extend(rng.choice(pool, max(0, min(n - len(picked), len(pool))), replace=False))
    picked = np.array(picked)
    rng.shuffle(picked)
    return picked


def select(y, sampler: str, n: int, seed: int, min_per_class=2, max_per_class=200):
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    if sampler == "capped_per_class":
        return capped_per_class(y, n, rng, min_per_class, max_per_class)
    if sampler == "one_per_class_then_random":
        return one_per_class_then_random(y, n, rng)
    raise ValueError(f"unknown sampler {sampler}")
