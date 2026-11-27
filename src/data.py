"""HTRU2 dataset loading, leak-free regime splitting, and fold-safe preprocessing.

Dataset citation:
    R. J. Lyon, B. W. Stappers, S. Cooper, J. M. Brooke, J. D. Knowles,
    "Fifty Years of Pulsar Candidate Selection: From simple filters to a new
    principled real-time classification approach", MNRAS 459(1), 1104-1123, 2016.
    UCI Machine Learning Repository ID 372.
"""

from __future__ import annotations

import io
import zipfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Exact 8-qubit physical feature ordering:
# Qubits 0-3: Integrated Pulse Profile (Mean, Std Dev, Excess Kurtosis, Skewness)
# Qubits 4-7: DM-SNR Curve (Mean, Std Dev, Excess Kurtosis, Skewness)
# Note: ucimlrepo metadata corrects the column-name order of HTRU_2.csv
# (where kurtosis >= skewness^2 - 2 confirms cols 3 & 7 are excess kurtosis
# and cols 2 & 6 are skewness in the raw CSV). Selecting by canonical names
# guarantees exact physical moment alignment across both registers.
FEATURE_NAMES: List[str] = [
    "Profile_mean",
    "Profile_stdev",
    "Profile_kurtosis",
    "Profile_skewness",
    "DM_mean",
    "DM_stdev",
    "DM_kurtosis",
    "DM_skewness",
]

RAW_CSV_COLUMNS: List[str] = [
    "Profile_mean",
    "Profile_stdev",
    "Profile_skewness",
    "Profile_kurtosis",
    "DM_mean",
    "DM_stdev",
    "DM_skewness",
    "DM_kurtosis",
    "class",
]

UCI_ZIP_URLS: Tuple[str, ...] = (
    "https://archive.ics.uci.edu/static/public/372/htru2.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00372/HTRU2.zip",
)


@dataclass(frozen=True)
class HTRU2Regimes:
    """Container holding strictly disjoint Regime A and Regime B datasets."""

    X_regime_a: np.ndarray
    y_regime_a: np.ndarray
    idx_regime_a: np.ndarray
    X_regime_b: np.ndarray
    y_regime_b: np.ndarray
    idx_regime_b: np.ndarray
    feature_names: List[str]


class HTRU2Preprocessor(BaseEstimator, TransformerMixin):
    """Leak-free preprocessor: StandardScaler -> clip[-3, 3] -> MinMaxScaler(0, 1).

    Fitted strictly inside each training fold to prevent any data leakage into
    validation or holdout sets.
    """

    def __init__(self, clip_value: float = 3.0) -> None:
        self.clip_value = clip_value
        self.standard_scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler(feature_range=(0.0, 1.0), clip=True)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "HTRU2Preprocessor":
        X_arr = np.asarray(X, dtype=np.float64)
        z = self.standard_scaler.fit_transform(X_arr)
        z_clipped = np.clip(z, -self.clip_value, self.clip_value)
        self.minmax_scaler.fit(z_clipped)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        z = self.standard_scaler.transform(X_arr)
        z_clipped = np.clip(z, -self.clip_value, self.clip_value)
        return self.minmax_scaler.transform(z_clipped)


def load_htru2(cache_path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load HTRU2 dataset via ucimlrepo, with direct UCI zip fallback and CSV caching.

    Returns:
        X: float64 array of shape (17898, 8) ordered according to FEATURE_NAMES.
        y: int64 binary target array of shape (17898,) (1 = Pulsar, 0 = RFI).
        feature_names: list of 8 canonical feature names.
    """
    if cache_path is None:
        cache_path = Path(__file__).resolve().parent.parent / "data" / "htru2_cached.csv"

    df: Optional[pd.DataFrame] = None

    if cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        try:
            from ucimlrepo import fetch_ucirepo

            dataset = fetch_ucirepo(id=372)
            features_df = dataset.data.features.copy()
            targets_df = dataset.data.targets.copy()
            df = features_df.copy()
            df["class"] = targets_df.iloc[:, 0].astype(int).to_numpy()
        except Exception:
            df = _download_htru2_from_uci()

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)

    assert not df.isna().any().any(), "HTRU2 must contain zero missing values."
    assert len(df) == 17898, f"Expected 17898 rows, got {len(df)}."

    X = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df["class"].to_numpy(dtype=np.int64)
    return X, y, list(FEATURE_NAMES)


def _download_htru2_from_uci() -> pd.DataFrame:
    """Fallback downloader fetching HTRU_2.csv directly from UCI archive zip."""
    last_err: Optional[Exception] = None
    for url in UCI_ZIP_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                raw_bytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
                with zf.open(csv_name) as f:
                    df = pd.read_csv(f, header=None, names=RAW_CSV_COLUMNS)
            return df
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download HTRU2 from UCI URLs: {last_err}")


def make_regimes(
    X: np.ndarray,
    y: np.ndarray,
    n_balanced: int = 1000,
    n_holdout: int = 2000,
    seed: int = 42,
) -> HTRU2Regimes:
    """Construct strictly disjoint Regime A (balanced) and Regime B (natural sky-survey).

    1. First isolates an untouched stratified holdout of `n_holdout` samples (~9.2% pulsars)
       as Regime B before any sampling for Regime A occurs.
    2. From the remaining pool, samples `n_balanced // 2` pulsars and `n_balanced // 2` RFI
       with fixed RNG seed to form Regime A.
    """
    if n_balanced % 2 != 0:
        raise ValueError("n_balanced must be even for exact 50/50 stratification.")

    all_indices = np.arange(len(y))
    idx_pool, idx_b = train_test_split(
        all_indices,
        test_size=n_holdout,
        stratify=y,
        random_state=seed,
    )

    rng = np.random.default_rng(seed)
    pool_pos = idx_pool[y[idx_pool] == 1]
    pool_neg = idx_pool[y[idx_pool] == 0]

    n_per_class = n_balanced // 2
    chosen_pos = rng.choice(pool_pos, size=n_per_class, replace=False)
    chosen_neg = rng.choice(pool_neg, size=n_per_class, replace=False)

    idx_a = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(idx_a)

    # Assert strict zero-overlap guarantee
    if not set(idx_a.tolist()).isdisjoint(set(idx_b.tolist())):
        raise AssertionError("Data leakage detected: Regime A and Regime B overlap!")

    return HTRU2Regimes(
        X_regime_a=X[idx_a],
        y_regime_a=y[idx_a],
        idx_regime_a=idx_a,
        X_regime_b=X[idx_b],
        y_regime_b=y[idx_b],
        idx_regime_b=idx_b,
        feature_names=list(FEATURE_NAMES),
    )


def get_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return deterministic StratifiedKFold indices."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(train_idx, val_idx) for train_idx, val_idx in skf.split(X, y)]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Compute standard binary classification metrics for pulsar vs RFI evaluation."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "pulsar_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }
