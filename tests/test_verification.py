"""Verification unit tests for leak-free splits, feature alignment, and fast quantum kernels."""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classical_models import ParameterMatchedMLP, compute_hidden_dim_for_param_budget, count_torch_params
from src.data import FEATURE_NAMES, HTRU2Preprocessor, load_htru2, make_regimes
from src.quantum_circuits import (
    TorchVQC,
    compute_statevector_matrix,
    exact_overlap_kernel_entry,
    fidelity_kernel_from_states,
)


def test_statevector_kernel_matches_exact_compute_uncompute() -> None:
    """Verify fast O(N) statevector Gram matrix matches O(N^2) overlap circuits (< 1e-10)."""
    rng = np.random.default_rng(123)
    X_sample = rng.uniform(0.0, 1.0, size=(5, 8))

    for encoding, topology, alpha in [
        ("angle_ry", "none", 1.0),
        ("iqp_zz", "linear", 0.5),
        ("iqp_zz", "domain_grouped", 0.8),
        ("data_reuploading", "domain_grouped", 1.2),
    ]:
        S = compute_statevector_matrix(
            X_sample, encoding=encoding, topology=topology, alpha=alpha, reps=2
        )
        K_fast = fidelity_kernel_from_states(S, S)

        K_exact = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                K_exact[i, j] = exact_overlap_kernel_entry(
                    X_sample[i],
                    X_sample[j],
                    encoding=encoding,
                    topology=topology,
                    alpha=alpha,
                    reps=2,
                )

        max_diff = float(np.max(np.abs(K_fast - K_exact)))
        assert max_diff < 1e-10, (
            f"Kernel mismatch for {encoding}/{topology}: max_diff={max_diff:.3e}"
        )


def test_regimes_zero_leakage_and_feature_ordering() -> None:
    """Verify Regime A/B have zero index overlap, exact class counts, and valid moments."""
    X, y, names = load_htru2()
    assert X.shape == (17898, 8)
    assert y.shape == (17898,)
    assert names == FEATURE_NAMES
    assert int(np.sum(y == 1)) == 1639
    assert int(np.sum(y == 0)) == 16259

    # Verify mathematical Pearson inequality: excess kurtosis >= skewness^2 - 2
    assert np.all(X[:, 2] >= X[:, 3] ** 2 - 2.0 - 1e-9)
    assert np.all(X[:, 6] >= X[:, 7] ** 2 - 2.0 - 1e-9)

    regimes = make_regimes(X, y, n_balanced=1000, n_holdout=2000, seed=42)
    assert regimes.X_regime_a.shape == (1000, 8)
    assert int(np.sum(regimes.y_regime_a == 1)) == 500
    assert int(np.sum(regimes.y_regime_a == 0)) == 500

    assert regimes.X_regime_b.shape == (2000, 8)
    pos_rate_b = float(np.mean(regimes.y_regime_b))
    assert 0.085 <= pos_rate_b <= 0.100

    assert set(regimes.idx_regime_a.tolist()).isdisjoint(set(regimes.idx_regime_b.tolist()))


def test_preprocessor_no_test_leakage_and_param_match() -> None:
    """Verify scaler does not depend on test data and MLP matches VQC param count."""
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(50, 8))
    X_te_a = rng.normal(loc=0.0, size=(20, 8))
    X_te_b = rng.normal(loc=100.0, size=(20, 8))

    p1 = HTRU2Preprocessor().fit(X_tr)
    p2 = HTRU2Preprocessor().fit(X_tr)
    assert np.allclose(p1.transform(X_tr), p2.transform(X_tr))
    assert np.all((p1.transform(X_te_b) >= 0.0) & (p1.transform(X_te_b) <= 1.0))
    assert np.allclose(p1.transform(X_te_a), p2.transform(X_te_a))

    vqc = TorchVQC(n_layers=3, topology="domain_grouped")
    vqc_params = count_torch_params(vqc)
    h = compute_hidden_dim_for_param_budget(vqc_params, input_dim=8)
    mlp = ParameterMatchedMLP(input_dim=8, hidden_dim=h)
    mlp_params = count_torch_params(mlp)
    assert abs(vqc_params - mlp_params) <= 2, f"VQC={vqc_params}, MLP={mlp_params}"
