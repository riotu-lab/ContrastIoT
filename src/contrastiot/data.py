"""Dataset loading, splitting and preprocessing.

Splits: stratified 80/20 train/test (seed 42), then a stratified 10 % validation hold-out of the
training split (seed 42). The validation flows are never used for encoder training or memories.

Preprocessing is fitted on the training split only and applied unchanged to validation and test:
  1. drop the label columns, non-numeric columns and the identifiers listed in ``drop_columns``
  2. drop features that are constant on the training split
  3. signed log transform  x -> sign(x) * log(1 + |x|)  on every feature except ``no_log_columns``
     (RT-IoT22 port numbers, WUSTL-EHMS-2020 biometric readings)
  4. z-score standardisation
Every training flow is used once (no resampling).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class PreparedData:
    train_df: pd.DataFrame            # training split minus the validation hold-out
    test_df: pd.DataFrame
    feature_cols: list                # model inputs, in order (original feature names)
    X_train: np.ndarray               # preprocessed features, float32
    X_test: np.ndarray
    y_train_bin: np.ndarray           # 0 = benign, 1 = attack
    y_test_bin: np.ndarray
    y_train_atk: np.ndarray           # encoded fine-grained labels (all classes)
    y_test_atk: np.ndarray
    attack_le: LabelEncoder
    benign_label: str
    scaler: object = None
    roles: dict = field(default_factory=dict)      # dropped / log / linear feature lists
    val_df: pd.DataFrame | None = None
    X_val: np.ndarray | None = None
    y_val_bin: np.ndarray | None = None
    y_val_atk: np.ndarray | None = None


def load_raw(cfg: dict, data_dir: Path) -> pd.DataFrame:
    path = Path(data_dir) / cfg["data"]["path"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for the expected files.")
    return normalise(pd.read_csv(path), cfg)


def normalise(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Row cleaning and label normalisation applied before the train/test split."""
    dcfg = cfg["data"]
    df = df.copy()
    label = dcfg["label_col"]
    if dcfg.get("clean") == "dropna":
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if dcfg.get("strip_labels"):
        df[label] = df[label].astype(str).str.strip()
    if dcfg.get("merge_to_benign"):
        df[label] = df[label].replace(dcfg["merge_to_benign"], dcfg["benign_label"])
    if dcfg.get("binary_from_label"):
        df[dcfg["binary_col"]] = (df[label] != dcfg["benign_label"]).astype(int)
    return df


def split(df: pd.DataFrame, cfg: dict):
    dcfg = cfg["data"]
    return train_test_split(df, test_size=dcfg["split"]["test_size"],
                            random_state=dcfg["split"]["random_state"], stratify=df[dcfg["label_col"]])


def numeric_features(train_df: pd.DataFrame, cfg: dict) -> tuple[list, list]:
    """Numeric candidate features and the identifiers removed from them."""
    dcfg = cfg["data"]
    cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    excluded = {dcfg["binary_col"], dcfg["label_col"]}
    ids = [c for c in dcfg.get("drop_columns", []) if c in cols]
    return [c for c in cols if c not in excluded and c not in ids], ids


def signed_log(v: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.log1p(np.abs(v))


def prepare(cfg: dict, data_dir: Path, df: pd.DataFrame | None = None,
            validation_fraction: float | None = None, validation_seed: int = 42) -> PreparedData:
    dcfg = cfg["data"]
    df = load_raw(cfg, data_dir) if df is None else normalise(df, cfg)
    train_df, test_df = split(df, cfg)
    val_df = None
    if validation_fraction:
        train_df, val_df = train_test_split(train_df, test_size=validation_fraction, random_state=validation_seed,
                                            stratify=train_df[dcfg["label_col"]])
    feats, ids = numeric_features(train_df, cfg)
    constant = []
    if dcfg.get("remove_constant"):
        constant = [c for c in feats if train_df[c].nunique(dropna=False) <= 1]
        feats = [c for c in feats if c not in constant]
    no_log = set(dcfg.get("no_log_columns", []))
    log_mask = np.array([dcfg.get("transform") == "signed_log" and c not in no_log for c in feats])

    def features_of(frame):
        v = frame[feats].to_numpy(np.float64)
        v[:, log_mask] = signed_log(v[:, log_mask])
        return v

    scaler = StandardScaler()
    X_train = scaler.fit_transform(features_of(train_df)).astype(np.float32)
    X_test = scaler.transform(features_of(test_df)).astype(np.float32)

    bin_le = LabelEncoder()
    y_train_bin = bin_le.fit_transform(train_df[dcfg["binary_col"]])
    attack_le = LabelEncoder()
    y_train_atk = attack_le.fit_transform(train_df[dcfg["label_col"]])
    roles = {"dropped_identifier": ids, "dropped_constant": constant,
             "log": [c for c, m in zip(feats, log_mask) if m], "linear": [c for c, m in zip(feats, log_mask) if not m]}
    data = PreparedData(train_df, test_df, feats, X_train, X_test, y_train_bin,
                        bin_le.transform(test_df[dcfg["binary_col"]]), y_train_atk,
                        attack_le.transform(test_df[dcfg["label_col"]]), attack_le, dcfg["benign_label"],
                        scaler, roles)
    if val_df is not None:
        data.val_df = val_df
        data.X_val = scaler.transform(features_of(val_df)).astype(np.float32)
        data.y_val_bin = bin_le.transform(val_df[dcfg["binary_col"]])
        data.y_val_atk = attack_le.transform(val_df[dcfg["label_col"]])
    return data


def raw_feature_matrix(data: PreparedData, split_name: str) -> np.ndarray:
    """Unscaled values of the model inputs (exact-copy checks between splits)."""
    df = {"train": data.train_df, "val": data.val_df, "test": data.test_df}[split_name]
    return df[data.feature_cols].to_numpy(np.float64)
