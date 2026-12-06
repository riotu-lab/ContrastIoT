"""Configuration loading.

config/<dataset>.yaml  dataset, preprocessing, encoder, retrieval and LLM settings
config/protocol.yaml   evaluation protocol shared by all experiments (seeds, splits, grids, budgets)
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
DATASETS = ("wustl_ehms2020", "rtiot2022", "cicids2017")      # run order: smallest first


def load_config(name: str) -> dict:
    with open(CONFIG_DIR / f"{name}.yaml") as fh:
        return yaml.safe_load(fh)


def load_protocol() -> dict:
    with open(CONFIG_DIR / "protocol.yaml") as fh:
        return yaml.safe_load(fh)


def data_root(cli_value: str | None = None) -> Path:
    return Path(cli_value or os.environ.get("CONTRASTIOT_DATA_DIR", ROOT / "data"))
