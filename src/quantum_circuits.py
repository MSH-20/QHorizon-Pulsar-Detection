"""8-qubit quantum feature maps, entanglement topologies, kernels, VQCs, and noise models."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.classical_models import ModelEvalResult, count_torch_params
from src.data import HTRU2Preprocessor, compute_metrics

N_QUBITS = 8

# Physics-informed 8-qubit register layout:
#   Qubits 0..3: Integrated Pulse Profile (Mean, Std Dev, Excess Kurtosis, Skewness)
#   Qubits 4..7: DM-SNR Curve             (Mean, Std Dev, Excess Kurtosis, Skewness)
TOPOLOGIES: Dict[str, List[Tuple[int, int]]] = {
    "none": [],
    "linear": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
    "domain_grouped": [
        # Intra-Pulse-Profile ring (qubits 0..3)
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        # Intra-DM-SNR ring (qubits 4..7)
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        # Cross-moment bridges pairing identical statistical moments across curves
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ],
    "full": [(i, j) for i in range(N_QUBITS) for j in range(i + 1, N_QUBITS)],
}


def make_device(wires: int = N_QUBITS, noisy: bool = False) -> Tuple[Any, str]:
    """Create a PennyLane quantum device, preferring lightning.qubit with fallback."""
    if noisy:
        return qml.device("default.mixed", wires=wires), "default.mixed"
    try:
        return qml.device("lightning.qubit", wires=wires), "lightning.qubit"
    except Exception:
        return qml.device("default.qubit", wires=wires), "default.qubit"


def _apply_noise_1q(wire: int, p: float) -> None:
    if p > 0.0:
        qml.DepolarizingChannel(p, wires=wire)


def _apply_cnot(i: int, j: int, p: float = 0.0) -> None:
    qml.CNOT(wires=[i, j])
    if p > 0.0:
        qml.DepolarizingChannel(p, wires=i)
        qml.DepolarizingChannel(p, wires=j)


def apply_feature_map(
    x: Sequence[float],
    encoding: str = "iqp_zz",
    topology: str = "domain_grouped",
    alpha: float = 1.0,
    reps: int = 2,
    noise_p: float = 0.0,
) -> None:
    """Apply an 8-qubit quantum feature map to x in [0, 1]^8."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"Unknown topology '{topology}'. Expected one of {list(TOPOLOGIES)}.")
    edges = TOPOLOGIES[topology]

    if encoding == "angle_ry":
        for i in range(N_QUBITS):
            qml.RY(alpha * x[i], wires=i)
            _apply_noise_1q(i, noise_p)
        return

    if encoding == "iqp_zz":
        for _ in range(reps):
            for i in range(N_QUBITS):
                qml.Hadamard(wires=i)
                _apply_noise_1q(i, noise_p)
                qml.RZ(2.0 * alpha * x[i], wires=i)
                _apply_noise_1q(i, noise_p)
            for i, j in edges:
                _apply_cnot(i, j, noise_p)
                qml.RZ(2.0 * alpha * x[i] * x[j], wires=j)
                _apply_noise_1q(j, noise_p)
                _apply_cnot(i, j, noise_p)
        return

    if encoding == "data_reuploading":
        for _ in range(reps):
            for i in range(N_QUBITS):
                qml.RY(alpha * x[i], wires=i)
                _apply_noise_1q(i, noise_p)
                qml.RZ(alpha * x[i], wires=i)
                _apply_noise_1q(i, noise_p)
            for i, j in edges:
                _apply_cnot(i, j, noise_p)
        return

    raise ValueError(f"Unknown encoding '{encoding}'.")


def compute_statevector_matrix(
    X: np.ndarray,
    encoding: str = "iqp_zz",
    topology: str = "domain_grouped",
    alpha: float = 1.0,
    reps: int = 2,
) -> np.ndarray:
    """Compute statevector matrix S in C^{N x 256} using N circuit evaluations.

    CRITICAL OPTIMIZATION:
    Instead of O(N^2) pairwise compute-uncompute circuit evaluations, we evaluate
    each sample's statevector |psi(x_i)> once via qml.state() in O(N) evaluations
    and obtain the exact noiseless fidelity kernel K_ij = |<psi(x_i)|psi(x_j)>|^2
    via matrix multiplication: |S @ S.conj().T|^2.
    """
    dev, _ = make_device(wires=N_QUBITS, noisy=False)

    @qml.qnode(dev)
    def state_qnode(x_single: np.ndarray) -> np.ndarray:
        apply_feature_map(x_single, encoding=encoding, topology=topology, alpha=alpha, reps=reps)
        return qml.state()

    states = [np.asarray(state_qnode(row), dtype=np.complex128) for row in X]
    return np.vstack(states)


def fidelity_kernel_from_states(S_a: np.ndarray, S_b: np.ndarray) -> np.ndarray:
    """Compute exact fidelity Gram matrix |S_a @ S_b^H|^2 in vectorized BLAS."""
    gram = np.abs(S_a @ S_b.conj().T) ** 2
    return np.clip(gram.real, 0.0, 1.0)


def exact_overlap_kernel_entry(
    x1: np.ndarray,
    x2: np.ndarray,
    encoding: str = "iqp_zz",
    topology: str = "domain_grouped",
    alpha: float = 1.0,
    reps: int = 2,
) -> float:
    """Reference O(1) compute-uncompute fidelity circuit |<psi(x1)|psi(x2)>|^2 for testing."""
    dev, _ = make_device(wires=N_QUBITS, noisy=False)

    @qml.qnode(dev)
    def overlap_qnode(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        apply_feature_map(a, encoding=encoding, topology=topology, alpha=alpha, reps=reps)
        qml.adjoint(apply_feature_map)(b, encoding=encoding, topology=topology, alpha=alpha, reps=reps)
        return qml.probs(wires=range(N_QUBITS))

    probs = overlap_qnode(x1, x2)
    return float(probs[0])


def compute_kernel_diagnostics(K: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute off-diagonal kernel variance, effective rank, and kernel-target alignment."""
    n = K.shape[0]
    off_diag_mask = ~np.eye(n, dtype=bool)
    off_diag_var = float(np.var(K[off_diag_mask]))
    off_diag_mean = float(np.mean(K[off_diag_mask]))

    # Spectral effective rank: exp(Shannon entropy of normalized eigenvalues)
    eigvals = np.linalg.eigvalsh(0.5 * (K + K.T))
    eigvals = np.maximum(eigvals, 0.0)
    total = float(np.sum(eigvals))
    if total > 1e-12:
        p = eigvals / total
        p = p[p > 1e-15]
        eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        eff_rank = 1.0

    # Centered Kernel-Target Alignment (Cortes et al. 2012)
    y_signed = (2.0 * y.astype(np.float64) - 1.0)[:, None]
    Y_mat = y_signed @ y_signed.T
    H = np.eye(n) - np.ones((n, n)) / n
    K_c = H @ K @ H
    Y_c = H @ Y_mat @ H
    denom = float(np.linalg.norm(K_c, "fro") * np.linalg.norm(Y_c, "fro"))
    kta_centered = float(np.sum(K_c * Y_c) / denom) if denom > 1e-12 else 0.0

    return {
        "off_diag_var": off_diag_var,
        "off_diag_mean": off_diag_mean,
        "effective_rank": eff_rank,
        "kta_centered": kta_centered,
    }


def run_quantum_kernel_svm(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    encoding: str = "iqp_zz",
    topology: str = "domain_grouped",
    alpha: float = 0.5,
    reps: int = 2,
    seed: int = 42,
) -> Tuple[ModelEvalResult, HTRU2Preprocessor, Dict[str, Any]]:
    """Train and evaluate a Quantum Kernel SVM using statevector fidelity kernels."""
    prep = HTRU2Preprocessor()
    X_train = prep.fit_transform(X_train_raw)
    X_test = prep.transform(X_test_raw)

    t0 = time.perf_counter()
    S_train = compute_statevector_matrix(
        X_train, encoding=encoding, topology=topology, alpha=alpha, reps=reps
    )
    S_test = compute_statevector_matrix(
        X_test, encoding=encoding, topology=topology, alpha=alpha, reps=reps
    )
    K_train = fidelity_kernel_from_states(S_train, S_train)
    K_test = fidelity_kernel_from_states(S_test, S_train)

    cv_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    gs = GridSearchCV(
        SVC(kernel="precomputed", probability=True, random_state=seed),
        param_grid={"C": [0.1, 1.0, 10.0, 50.0]},
        cv=cv_inner,
        scoring="f1_macro",
    )
    gs.fit(K_train, y_train)
    train_time = time.perf_counter() - t0

    clf = gs.best_estimator_
    y_prob = clf.predict_proba(K_test)[:, 1]
    y_pred = clf.predict(K_test)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    diagnostics = compute_kernel_diagnostics(K_train, y_train)
    n_params = int(clf.dual_coef_.size + clf.intercept_.size)

    artifacts = {
        "clf": clf,
        "S_train": S_train,
        "K_train": K_train,
        "K_test": K_test,
        "diagnostics": diagnostics,
        "encoding": encoding,
        "topology": topology,
        "alpha": alpha,
        "reps": reps,
    }
    res = ModelEvalResult(
        model_name=f"QKernel SVM ({encoding}/{topology}, a={alpha:.2f})",
        metrics=metrics,
        train_time_s=float(train_time),
        n_params=n_params,
        y_pred=y_pred,
        y_prob=y_prob,
        best_params=gs.best_params_,
    )
    return res, prep, artifacts


def predict_quantum_kernel(
    artifacts: Dict[str, Any],
    prep: HTRU2Preprocessor,
    X_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict on unseen raw data using a fitted Quantum Kernel SVM."""
    X_scaled = prep.transform(X_raw)
    S_eval = compute_statevector_matrix(
        X_scaled,
        encoding=artifacts["encoding"],
        topology=artifacts["topology"],
        alpha=artifacts["alpha"],
        reps=artifacts["reps"],
    )
    K_eval = fidelity_kernel_from_states(S_eval, artifacts["S_train"])
    clf = artifacts["clf"]
    y_prob = clf.predict_proba(K_eval)[:, 1]
    y_pred = clf.predict(K_eval)
    return y_pred, y_prob


class TorchVQC(nn.Module):
    """8-qubit Variational Quantum Classifier with optional data re-uploading."""

    def __init__(
        self,
        n_layers: int = 3,
        topology: str = "domain_grouped",
        encoding: str = "angle_ry",
        alpha: float = np.pi,
        reupload: bool = False,
        seed: int = 42,
        use_batched_backprop: bool = True,
    ) -> None:
        super().__init__()
        if topology not in TOPOLOGIES:
            raise ValueError(f"Unknown topology: {topology}")
        self.n_layers = n_layers
        self.topology = topology
        self.encoding = encoding
        self.alpha = float(alpha)
        self.reupload = reupload
        self.edges = TOPOLOGIES[topology]

        if use_batched_backprop:
            # On 8 qubits (2^8=256), default.qubit + PyTorch backprop vectorizes the full
            # mini-batch of 32 in C++ (~5x faster than sequential adjoint per sample).
            dev = qml.device("default.qubit", wires=N_QUBITS)
            dev_name = "default.qubit"
            diff_method = "backprop"
        else:
            dev, dev_name = make_device(wires=N_QUBITS, noisy=False)
            diff_method = "adjoint" if dev_name == "lightning.qubit" else "backprop"
        self.device_name = dev_name

        torch.manual_seed(seed)
        # Small initial angles avoid barren-plateau gradient vanishing at step 0
        init_w = 0.2 * (2.0 * torch.rand(n_layers, N_QUBITS, 2, dtype=torch.float64) - 1.0)
        self.weights = nn.Parameter(init_w)
        # Classical affine readout maps bounded [-1, 1] PauliZ expectation to unbounded logit
        self.readout_scale = nn.Parameter(torch.tensor(4.0, dtype=torch.float64))
        self.readout_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(x_in: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            if not reupload:
                for i in range(N_QUBITS):
                    qml.RY(self.alpha * x_in[..., i], wires=i)
                if encoding == "iqp_zz":
                    for i in range(N_QUBITS):
                        qml.Hadamard(wires=i)
                        qml.RZ(2.0 * self.alpha * x_in[..., i], wires=i)
                    for i, j in self.edges:
                        qml.CNOT(wires=[i, j])
                        qml.RZ(2.0 * self.alpha * x_in[..., i] * x_in[..., j], wires=j)
                        qml.CNOT(wires=[i, j])

            for layer in range(n_layers):
                if reupload:
                    for i in range(N_QUBITS):
                        qml.RY(self.alpha * x_in[..., i], wires=i)
                for i in range(N_QUBITS):
                    qml.RY(w[layer, i, 0], wires=i)
                    qml.RZ(w[layer, i, 1], wires=i)
                for i, j in self.edges:
                    qml.CNOT(wires=[i, j])

            return qml.expval(qml.PauliZ(0))

        self.qnode = circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expval = self.qnode(x, self.weights)
        return self.readout_scale * expval + self.readout_bias


def run_vqc(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    n_layers: int = 3,
    topology: str = "domain_grouped",
    encoding: str = "angle_ry",
    alpha: float = np.pi,
    reupload: bool = False,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 0.05,
    patience: int = 8,
    seed: int = 42,
    use_batched_backprop: bool = True,
) -> Tuple[ModelEvalResult, HTRU2Preprocessor, TorchVQC]:
    """Train an 8-qubit TorchVQC strictly on training data and evaluate on test data."""
    prep = HTRU2Preprocessor()
    X_train = prep.fit_transform(X_train_raw)
    X_test = prep.transform(X_test_raw)

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = TorchVQC(
        n_layers=n_layers,
        topology=topology,
        encoding=encoding,
        alpha=alpha,
        reupload=reupload,
        seed=seed,
        use_batched_backprop=use_batched_backprop,
    )
    n_params = count_torch_params(model)

    if len(y_train) >= 40 and np.min(np.bincount(y_train.astype(int))) >= 4:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.15, stratify=y_train, random_state=seed
        )
    else:
        X_tr, X_val, y_tr, y_val = X_train, X_train, y_train, y_train

    ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float64),
        torch.tensor(y_tr, dtype=torch.float64),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, generator=gen)

    X_val_t = torch.tensor(X_val, dtype=torch.float64)
    y_val_t = torch.tensor(y_val, dtype=torch.float64)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), y_val_t).item())
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_test = model(torch.tensor(X_test, dtype=torch.float64))
        probs = torch.sigmoid(logits_test).numpy()
    preds = (probs >= 0.5).astype(np.int64)

    label_prefix = "Re-uploading VQC" if reupload else "VQC"
    metrics = compute_metrics(y_test, preds, probs)
    res = ModelEvalResult(
        model_name=f"{label_prefix} ({topology}, {n_params}p)",
        metrics=metrics,
        train_time_s=float(train_time),
        n_params=n_params,
        y_pred=preds,
        y_prob=probs,
        best_params={"n_layers": n_layers, "topology": topology, "alpha": alpha, "reupload": reupload},
    )
    return res, prep, model


def predict_vqc(
    model: TorchVQC,
    prep: HTRU2Preprocessor,
    X_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict binary labels and probabilities on unseen raw features using a trained VQC."""
    X_scaled = prep.transform(X_raw)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X_scaled, dtype=torch.float64))).numpy()
    preds = (probs >= 0.5).astype(np.int64)
    return preds, probs


def evaluate_noisy_qkernel_svm(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    noise_p: float,
    encoding: str = "iqp_zz",
    topology: str = "domain_grouped",
    alpha: float = 0.5,
    reps: int = 2,
    C: float = 10.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate Quantum Kernel SVM under single/two-qubit depolarizing noise on default.mixed.

    Computes density matrices rho_i in N calls and Hilbert-Schmidt inner products Tr(rho_i rho_j).
    """
    prep = HTRU2Preprocessor()
    X_train = prep.fit_transform(X_train_raw)
    X_test = prep.transform(X_test_raw)

    if noise_p == 0.0:
        S_tr = compute_statevector_matrix(X_train, encoding=encoding, topology=topology, alpha=alpha, reps=reps)
        S_te = compute_statevector_matrix(X_test, encoding=encoding, topology=topology, alpha=alpha, reps=reps)
        K_train = fidelity_kernel_from_states(S_tr, S_tr)
        K_test = fidelity_kernel_from_states(S_te, S_tr)
    else:
        dev, _ = make_device(wires=N_QUBITS, noisy=True)

        @qml.qnode(dev)
        def dm_qnode(x_single: np.ndarray) -> np.ndarray:
            apply_feature_map(
                x_single,
                encoding=encoding,
                topology=topology,
                alpha=alpha,
                reps=reps,
                noise_p=noise_p,
            )
            return qml.state()

        R_train = np.array([dm_qnode(row).reshape(-1) for row in X_train], dtype=np.complex128)
        R_test = np.array([dm_qnode(row).reshape(-1) for row in X_test], dtype=np.complex128)
        # Tr(rho_i rho_j) = sum_{a,b} (rho_i)_{ab} (rho_j)_{ba} = vec(rho_i^*)^T vec(rho_j)
        K_train = np.clip((R_train.conj() @ R_train.T).real, 0.0, 1.0)
        K_test = np.clip((R_test.conj() @ R_train.T).real, 0.0, 1.0)

    clf = SVC(kernel="precomputed", C=C, probability=True, random_state=seed)
    clf.fit(K_train, y_train)
    y_prob = clf.predict_proba(K_test)[:, 1]
    y_pred = clf.predict(K_test)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    metrics["off_diag_var"] = float(np.var(K_train[~np.eye(len(K_train), dtype=bool)]))
    return metrics


def evaluate_noisy_vqc(
    trained_model: TorchVQC,
    prep: HTRU2Preprocessor,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    noise_p: float,
) -> Dict[str, float]:
    """Evaluate a trained VQC's test predictions under depolarizing gate noise on default.mixed."""
    X_test = prep.transform(X_test_raw)
    if noise_p == 0.0:
        preds, probs = predict_vqc(trained_model, prep, X_test_raw)
        return compute_metrics(y_test, preds, probs)

    dev, _ = make_device(wires=N_QUBITS, noisy=True)
    w_np = trained_model.weights.detach().cpu().numpy()
    scale = float(trained_model.readout_scale.detach().cpu().item())
    bias = float(trained_model.readout_bias.detach().cpu().item())
    edges = trained_model.edges
    n_layers = trained_model.n_layers
    alpha = trained_model.alpha
    reupload = trained_model.reupload
    encoding = trained_model.encoding

    @qml.qnode(dev)
    def noisy_vqc_qnode(x_single: np.ndarray) -> float:
        if not reupload:
            for i in range(N_QUBITS):
                qml.RY(alpha * x_single[i], wires=i)
                _apply_noise_1q(i, noise_p)
            if encoding == "iqp_zz":
                for i in range(N_QUBITS):
                    qml.Hadamard(wires=i)
                    _apply_noise_1q(i, noise_p)
                    qml.RZ(2.0 * alpha * x_single[i], wires=i)
                    _apply_noise_1q(i, noise_p)
                for i, j in edges:
                    _apply_cnot(i, j, noise_p)
                    qml.RZ(2.0 * alpha * x_single[i] * x_single[j], wires=j)
                    _apply_noise_1q(j, noise_p)
                    _apply_cnot(i, j, noise_p)

        for layer in range(n_layers):
            if reupload:
                for i in range(N_QUBITS):
                    qml.RY(alpha * x_single[i], wires=i)
                    _apply_noise_1q(i, noise_p)
            for i in range(N_QUBITS):
                qml.RY(w_np[layer, i, 0], wires=i)
                _apply_noise_1q(i, noise_p)
                qml.RZ(w_np[layer, i, 1], wires=i)
                _apply_noise_1q(i, noise_p)
            for i, j in edges:
                _apply_cnot(i, j, noise_p)

        return qml.expval(qml.PauliZ(0))

    expvals = np.array([float(noisy_vqc_qnode(row)) for row in X_test], dtype=np.float64)
    logits = scale * expvals + bias
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(np.int64)
    return compute_metrics(y_test, preds, probs)
