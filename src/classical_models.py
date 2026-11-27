"""Fair classical baseline models matched by model family and complexity."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.data import HTRU2Preprocessor, compute_metrics


@dataclass
class ModelEvalResult:
    """Standardized evaluation result for both classical and quantum models."""

    model_name: str
    metrics: Dict[str, float]
    train_time_s: float
    n_params: int
    y_pred: np.ndarray
    y_prob: np.ndarray
    best_params: Optional[Dict[str, Any]] = None


def count_torch_params(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_hidden_dim_for_param_budget(target_params: int, input_dim: int = 8) -> int:
    """Find hidden width h for `input_dim -> h -> 1` matching `target_params`.

    Total params = (input_dim + 2) * h + 1.
    """
    return max(1, round((target_params - 1) / (input_dim + 2)))


class ParameterMatchedMLP(nn.Module):
    """Single-hidden-layer PyTorch MLP parameter-matched to the 8-qubit VQC."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_parameter_matched_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    target_params: int = 50,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 0.05,
    patience: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, int, ParameterMatchedMLP]:
    """Train ParameterMatchedMLP with Adam, BCEWithLogitsLoss, cosine LR, and early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    hidden_dim = compute_hidden_dim_for_param_budget(target_params, input_dim=X_train.shape[1])
    model = ParameterMatchedMLP(input_dim=X_train.shape[1], hidden_dim=hidden_dim).double()
    n_params = count_torch_params(model)

    # Internal validation split for early stopping (15% of training fold)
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
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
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
        if val_loss < best_val_loss - 1e-5:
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
    return preds, probs, train_time, n_params, model


def run_classical_model(
    model_key: str,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    vqc_param_budget: int = 50,
    mlp_epochs: int = 40,
) -> Tuple[ModelEvalResult, HTRU2Preprocessor, Any]:
    """Fit preprocessor + classical model strictly on training data and evaluate on test data."""
    prep = HTRU2Preprocessor()
    X_train = prep.fit_transform(X_train_raw)
    X_test = prep.transform(X_test_raw)

    cv_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    best_params: Optional[Dict[str, Any]] = None

    if model_key == "logreg":
        t0 = time.perf_counter()
        gs = GridSearchCV(
            LogisticRegression(max_iter=2000, random_state=seed),
            param_grid={"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=cv_inner,
            scoring="f1_macro",
            n_jobs=1,
        )
        gs.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        clf = gs.best_estimator_
        best_params = gs.best_params_
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)
        n_params = int(clf.coef_.size + clf.intercept_.size)
        name = "Logistic Regression"

    elif model_key == "rbf_svm":
        t0 = time.perf_counter()
        gs = GridSearchCV(
            SVC(kernel="rbf", probability=True, random_state=seed),
            param_grid={
                "C": [0.1, 1.0, 10.0, 50.0],
                "gamma": ["scale", 0.1, 0.5, 1.0, 2.0],
            },
            cv=cv_inner,
            scoring="f1_macro",
            n_jobs=1,
        )
        gs.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        clf = gs.best_estimator_
        best_params = gs.best_params_
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)
        # Support vector dual coefficients + intercept
        n_params = int(clf.dual_coef_.size + clf.intercept_.size)
        name = "Classical RBF-SVM"

    elif model_key == "mlp_matched":
        y_pred, y_prob, train_time, n_params, clf = train_parameter_matched_mlp(
            X_train,
            y_train,
            X_test,
            target_params=vqc_param_budget,
            epochs=mlp_epochs,
            batch_size=32,
            seed=seed,
        )
        name = f"Param-Matched MLP ({n_params}p)"

    elif model_key == "random_forest":
        t0 = time.perf_counter()
        gs = GridSearchCV(
            RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
            param_grid={
                "max_depth": [4, 6, 10, None],
                "min_samples_leaf": [1, 3, 5],
            },
            cv=cv_inner,
            scoring="f1_macro",
            n_jobs=-1,
        )
        gs.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        clf = gs.best_estimator_
        best_params = gs.best_params_
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)
        n_params = int(sum(est.tree_.node_count for est in clf.estimators_))
        name = "Random Forest (200 trees)"

    else:
        raise ValueError(f"Unknown classical model key: {model_key}")

    metrics = compute_metrics(y_test, y_pred, y_prob)
    return (
        ModelEvalResult(
            model_name=name,
            metrics=metrics,
            train_time_s=float(train_time),
            n_params=n_params,
            y_pred=y_pred,
            y_prob=y_prob,
            best_params=best_params,
        ),
        prep,
        clf,
    )


def predict_classical(clf: Any, prep: HTRU2Preprocessor, X_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predict binary labels and positive-class probabilities on unseen raw features."""
    X_scaled = prep.transform(X_raw)
    if isinstance(clf, nn.Module):
        clf.eval()
        with torch.no_grad():
            probs = torch.sigmoid(clf(torch.tensor(X_scaled, dtype=torch.float64))).numpy()
        preds = (probs >= 0.5).astype(np.int64)
        return preds, probs
    probs = clf.predict_proba(X_scaled)[:, 1]
    preds = clf.predict(X_scaled)
    return preds, probs
