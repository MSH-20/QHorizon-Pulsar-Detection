"""End-to-end reproducible benchmark and Gold-tier ablation runner for HTRU2."""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC

from src.classical_models import (
    ModelEvalResult,
    predict_classical,
    run_classical_model,
)
from src.data import (
    HTRU2Preprocessor,
    HTRU2Regimes,
    compute_metrics,
    get_cv_splits,
    load_htru2,
    make_regimes,
)
from src.quantum_circuits import (
    compute_kernel_diagnostics,
    compute_statevector_matrix,
    evaluate_noisy_qkernel_svm,
    evaluate_noisy_vqc,
    fidelity_kernel_from_states,
    predict_quantum_kernel,
    predict_vqc,
    run_quantum_kernel_svm,
    run_vqc,
)

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
METRIC_KEYS = ["accuracy", "macro_f1", "pulsar_f1", "roc_auc", "pr_auc"]


def _aggregate_fold_results(
    fold_records: List[Dict[str, Any]],
    group_cols: List[str],
) -> List[Dict[str, Any]]:
    """Aggregate per-fold metrics into mean and std summary dictionaries."""
    df = pd.DataFrame(fold_records)
    summaries: List[Dict[str, Any]] = []
    agg_cols = METRIC_KEYS + ["train_time_s", "n_params"]
    extra_cols = [c for c in ["off_diag_var", "off_diag_mean", "effective_rank", "kta_centered"] if c in df.columns]

    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = {col: val for col, val in zip(group_cols, keys)}
        for col in agg_cols + extra_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summaries.append(row)
    return summaries


def run_qkernel_tuned_alpha(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    alpha_grid: List[float] | None = None,
    topology: str = "domain_grouped",
    encoding: str = "iqp_zz",
    seed: int = SEED,
) -> tuple[ModelEvalResult, HTRU2Preprocessor, Dict[str, Any]]:
    """Select bandwidth alpha and SVM C strictly inside training fold via 3-fold CV."""
    if alpha_grid is None:
        alpha_grid = [0.25, 0.5, 1.0]

    prep = HTRU2Preprocessor()
    X_train = prep.fit_transform(X_train_raw)
    X_test = prep.transform(X_test_raw)

    cv_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    t0 = time.perf_counter()

    best_score = -1.0
    best_alpha = alpha_grid[0]
    best_C = 1.0
    best_S_train = None
    best_K_train = None

    for alpha in alpha_grid:
        S_tr = compute_statevector_matrix(
            X_train, encoding=encoding, topology=topology, alpha=alpha, reps=2
        )
        K_tr = fidelity_kernel_from_states(S_tr, S_tr)
        gs = GridSearchCV(
            SVC(kernel="precomputed", probability=True, random_state=seed),
            param_grid={"C": [0.1, 1.0, 10.0, 50.0]},
            cv=cv_inner,
            scoring="f1_macro",
        )
        gs.fit(K_tr, y_train)
        if gs.best_score_ > best_score:
            best_score = float(gs.best_score_)
            best_alpha = float(alpha)
            best_C = float(gs.best_params_["C"])
            best_S_train = S_tr
            best_K_train = K_tr

    assert best_S_train is not None and best_K_train is not None
    clf = SVC(kernel="precomputed", C=best_C, probability=True, random_state=seed)
    clf.fit(best_K_train, y_train)
    S_test = compute_statevector_matrix(
        X_test, encoding=encoding, topology=topology, alpha=best_alpha, reps=2
    )
    K_test = fidelity_kernel_from_states(S_test, best_S_train)
    train_time = time.perf_counter() - t0

    y_prob = clf.predict_proba(K_test)[:, 1]
    y_pred = clf.predict(K_test)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    diagnostics = compute_kernel_diagnostics(best_K_train, y_train)
    n_params = int(clf.dual_coef_.size + clf.intercept_.size)

    artifacts = {
        "clf": clf,
        "S_train": best_S_train,
        "K_train": best_K_train,
        "K_test": K_test,
        "diagnostics": diagnostics,
        "encoding": encoding,
        "topology": topology,
        "alpha": best_alpha,
        "reps": 2,
    }
    res = ModelEvalResult(
        model_name="QKernel SVM (IQP-ZZ, Domain)",
        metrics=metrics,
        train_time_s=float(train_time),
        n_params=n_params,
        y_pred=y_pred,
        y_prob=y_prob,
        best_params={"alpha": best_alpha, "C": best_C},
    )
    return res, prep, artifacts


def run_main_benchmark(regimes: HTRU2Regimes) -> Dict[str, Any]:
    """Experiment 1: Main Fair Benchmark on Regime A (5-Fold CV) and Regime B (Holdout)."""
    print("\n=== Experiment 1: Main Fair Benchmark (Regime A 5-Fold CV + Regime B Holdout) ===")
    splits = get_cv_splits(regimes.X_regime_a, regimes.y_regime_a, n_splits=5, seed=SEED)
    fold_records: List[Dict[str, Any]] = []
    vqc_domain_fold_records: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr = regimes.X_regime_a[tr_idx], regimes.y_regime_a[tr_idx]
        X_va, y_va = regimes.X_regime_a[va_idx], regimes.y_regime_a[va_idx]
        fold_seed = SEED + fold_idx

        models_out: List[ModelEvalResult] = []
        for key in ["logreg", "rbf_svm", "mlp_matched", "random_forest"]:
            res, _, _ = run_classical_model(
                key, X_tr, y_tr, X_va, y_va, seed=fold_seed, vqc_param_budget=50, mlp_epochs=35
            )
            models_out.append(res)

        res_qk, _, _ = run_qkernel_tuned_alpha(
            X_tr, y_tr, X_va, y_va, alpha_grid=[0.25, 0.5, 1.0], topology="domain_grouped", seed=fold_seed
        )
        models_out.append(res_qk)

        res_vqc, _, _ = run_vqc(
            X_tr, y_tr, X_va, y_va,
            n_layers=3, topology="domain_grouped", encoding="angle_ry", alpha=np.pi,
            reupload=False, epochs=35, batch_size=32, lr=0.05, patience=8, seed=fold_seed,
        )
        models_out.append(res_vqc)

        res_reup, _, _ = run_vqc(
            X_tr, y_tr, X_va, y_va,
            n_layers=3, topology="domain_grouped", encoding="angle_ry", alpha=np.pi,
            reupload=True, epochs=35, batch_size=32, lr=0.05, patience=8, seed=fold_seed,
        )
        models_out.append(res_reup)

        for r in models_out:
            rec = {
                "fold": fold_idx,
                "model": r.model_name,
                **r.metrics,
                "train_time_s": r.train_time_s,
                "n_params": r.n_params,
            }
            fold_records.append(rec)
            if r.model_name.startswith("VQC (domain_grouped"):
                vqc_domain_fold_records.append(rec)

        print(
            f"  Fold {fold_idx}: "
            + " | ".join(f"{r.model_name.split(' (')[0]}={r.metrics['macro_f1']:.3f}" for r in models_out)
        )

    cv_summary = _aggregate_fold_results(fold_records, ["model"])

    # Regime B: Train on full Regime A (1,000 samples) -> evaluate on untouched Regime B (2,000 samples)
    print("  Evaluating Regime A-trained models on untouched Regime B (2,000 imbalanced sky-survey samples)...")
    X_a, y_a = regimes.X_regime_a, regimes.y_regime_a
    X_b, y_b = regimes.X_regime_b, regimes.y_regime_b
    regime_b_records: List[Dict[str, Any]] = []

    for key in ["logreg", "rbf_svm", "mlp_matched", "random_forest"]:
        res_dummy, prep, clf = run_classical_model(
            key, X_a, y_a, X_b, y_b, seed=SEED, vqc_param_budget=50, mlp_epochs=35
        )
        regime_b_records.append(
            {
                "model": res_dummy.model_name,
                **res_dummy.metrics,
                "train_time_s": res_dummy.train_time_s,
                "n_params": res_dummy.n_params,
                "best_params": res_dummy.best_params,
            }
        )

    res_qk_b, _, _ = run_qkernel_tuned_alpha(
        X_a, y_a, X_b, y_b, alpha_grid=[0.25, 0.5, 1.0], topology="domain_grouped", seed=SEED
    )
    regime_b_records.append(
        {
            "model": res_qk_b.model_name,
            **res_qk_b.metrics,
            "train_time_s": res_qk_b.train_time_s,
            "n_params": res_qk_b.n_params,
            "best_params": res_qk_b.best_params,
        }
    )

    for reupload in [False, True]:
        res_vqc_b, _, _ = run_vqc(
            X_a, y_a, X_b, y_b,
            n_layers=3, topology="domain_grouped", encoding="angle_ry", alpha=np.pi,
            reupload=reupload, epochs=35, batch_size=32, lr=0.05, patience=8, seed=SEED,
        )
        regime_b_records.append(
            {
                "model": res_vqc_b.model_name,
                **res_vqc_b.metrics,
                "train_time_s": res_vqc_b.train_time_s,
                "n_params": res_vqc_b.n_params,
                "best_params": res_vqc_b.best_params,
            }
        )

    for row in regime_b_records:
        print(
            f"  Regime B | {row['model']:30s} | MacroF1={row['macro_f1']:.4f} "
            f"PulsarF1={row['pulsar_f1']:.4f} PR-AUC={row['pr_auc']:.4f} ROC-AUC={row['roc_auc']:.4f}"
        )

    return {
        "regime_a_folds": fold_records,
        "regime_a_summary": cv_summary,
        "regime_b_holdout": regime_b_records,
        "_vqc_domain_folds": vqc_domain_fold_records,
    }


def run_ablation1_topology(
    regimes: HTRU2Regimes,
    vqc_domain_folds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Gold Ablation 1: Entanglement Topology (none, linear, domain_grouped, full)."""
    print("\n=== Gold Ablation 1: Entanglement Topology (QKernel & VQC) ===")
    splits = get_cv_splits(regimes.X_regime_a, regimes.y_regime_a, n_splits=5, seed=SEED)
    topologies = ["none", "linear", "domain_grouped", "full"]
    records: List[Dict[str, Any]] = []

    for topo in topologies:
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr, y_tr = regimes.X_regime_a[tr_idx], regimes.y_regime_a[tr_idx]
            X_va, y_va = regimes.X_regime_a[va_idx], regimes.y_regime_a[va_idx]
            fold_seed = SEED + fold_idx

            res_qk, _, art_qk = run_quantum_kernel_svm(
                X_tr, y_tr, X_va, y_va,
                encoding="iqp_zz", topology=topo, alpha=0.5, reps=2, seed=fold_seed,
            )
            records.append(
                {
                    "family": "QKernel SVM",
                    "topology": topo,
                    "fold": fold_idx,
                    **res_qk.metrics,
                    "train_time_s": res_qk.train_time_s,
                    "n_params": res_qk.n_params,
                    **art_qk["diagnostics"],
                }
            )

            if topo == "domain_grouped":
                cached = next(r for r in vqc_domain_folds if r["fold"] == fold_idx)
                records.append(
                    {
                        "family": "VQC (50p)",
                        "topology": topo,
                        "fold": fold_idx,
                        **{k: cached[k] for k in METRIC_KEYS},
                        "train_time_s": cached["train_time_s"],
                        "n_params": cached["n_params"],
                    }
                )
            else:
                res_vqc, _, _ = run_vqc(
                    X_tr, y_tr, X_va, y_va,
                    n_layers=3, topology=topo, encoding="angle_ry", alpha=np.pi,
                    reupload=False, epochs=35, batch_size=32, lr=0.05, patience=8, seed=fold_seed,
                )
                records.append(
                    {
                        "family": "VQC (50p)",
                        "topology": topo,
                        "fold": fold_idx,
                        **res_vqc.metrics,
                        "train_time_s": res_vqc.train_time_s,
                        "n_params": res_vqc.n_params,
                    }
                )

        sub = [r for r in records if r["topology"] == topo]
        qk_f1 = np.mean([r["macro_f1"] for r in sub if r["family"] == "QKernel SVM"])
        vqc_f1 = np.mean([r["macro_f1"] for r in sub if r["family"] == "VQC (50p)"])
        print(f"  Topology={topo:14s} | QKernel MacroF1={qk_f1:.4f} | VQC MacroF1={vqc_f1:.4f}")

    summary = _aggregate_fold_results(records, ["family", "topology"])
    return {"folds": records, "summary": summary}


def run_ablation2_bandwidth(regimes: HTRU2Regimes) -> Dict[str, Any]:
    """Gold Ablation 2: Feature Encoding & Kernel Bandwidth (alpha) Sweep."""
    print("\n=== Gold Ablation 2: Feature Encoding & Kernel Bandwidth Sweep ===")
    splits = get_cv_splits(regimes.X_regime_a, regimes.y_regime_a, n_splits=5, seed=SEED)
    configs = [
        ("Angle (RY)", "angle_ry", "none"),
        ("IQP-ZZ (Domain)", "iqp_zz", "domain_grouped"),
        ("IQP-ZZ (Linear)", "iqp_zz", "linear"),
        ("Data Re-uploading", "data_reuploading", "domain_grouped"),
    ]
    alphas = [0.1, 0.25, 0.5, 1.0, 1.5, float(np.pi)]
    records: List[Dict[str, Any]] = []

    for label, enc, topo in configs:
        for alpha in alphas:
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                X_tr, y_tr = regimes.X_regime_a[tr_idx], regimes.y_regime_a[tr_idx]
                X_va, y_va = regimes.X_regime_a[va_idx], regimes.y_regime_a[va_idx]
                res, _, art = run_quantum_kernel_svm(
                    X_tr, y_tr, X_va, y_va,
                    encoding=enc, topology=topo, alpha=alpha, reps=2, seed=SEED + fold_idx,
                )
                records.append(
                    {
                        "encoding_label": label,
                        "encoding": enc,
                        "topology": topo,
                        "alpha": float(alpha),
                        "fold": fold_idx,
                        **res.metrics,
                        "train_time_s": res.train_time_s,
                        "n_params": res.n_params,
                        **art["diagnostics"],
                    }
                )
            sub = [r for r in records if r["encoding_label"] == label and abs(r["alpha"] - alpha) < 1e-9]
            f1_m = float(np.mean([r["macro_f1"] for r in sub]))
            var_m = float(np.mean([r["off_diag_var"] for r in sub]))
            rank_m = float(np.mean([r["effective_rank"] for r in sub]))
            kta_m = float(np.mean([r["kta_centered"] for r in sub]))
            print(
                f"  {label:18s} a={alpha:.2f} | MacroF1={f1_m:.4f} "
                f"OffDiagVar={var_m:.5f} EffRank={rank_m:5.1f} KTA={kta_m:.4f}"
            )

    summary = _aggregate_fold_results(records, ["encoding_label", "encoding", "topology", "alpha"])

    # Pick optimal alpha for IQP-ZZ (Domain) by Macro-F1 (tie-break by KTA) and save 100x100 Gram matrices
    iqp_dom_rows = [r for r in summary if r["encoding_label"] == "IQP-ZZ (Domain)"]
    best_row = max(iqp_dom_rows, key=lambda r: (round(r["macro_f1_mean"], 4), r["kta_centered_mean"]))
    opt_alpha = float(best_row["alpha"])

    # Build a class-sorted 100-sample subset (50 RFI, 50 Pulsars) from Fold 0 train for clean Gram heatmap visualization
    tr0, _ = splits[0]
    prep0 = HTRU2Preprocessor().fit(regimes.X_regime_a[tr0])
    X_tr0 = prep0.transform(regimes.X_regime_a[tr0])
    y_tr0 = regimes.y_regime_a[tr0]
    idx_neg = np.where(y_tr0 == 0)[0][:50]
    idx_pos = np.where(y_tr0 == 1)[0][:50]
    X_vis = X_tr0[np.concatenate([idx_neg, idx_pos])]

    gram_examples: Dict[str, List[List[float]]] = {}
    for tag, a_val in [("under_alpha_0.1", 0.1), ("optimal", opt_alpha), ("concentrated_pi", float(np.pi))]:
        S_vis = compute_statevector_matrix(
            X_vis, encoding="iqp_zz", topology="domain_grouped", alpha=a_val, reps=2
        )
        K_vis = fidelity_kernel_from_states(S_vis, S_vis)
        gram_examples[tag] = K_vis.tolist()

    return {
        "folds": records,
        "summary": summary,
        "optimal_iqp_domain_alpha": opt_alpha,
        "gram_examples": gram_examples,
    }


def run_ablation3_sample_efficiency(regimes: HTRU2Regimes) -> Dict[str, Any]:
    """Gold Ablation 3: Sample Efficiency Curve (N_train in {40, 80, 160, 320, 640})."""
    print("\n=== Gold Ablation 3: Sample Efficiency Curve ===")
    X_pool, X_test, y_pool, y_test = train_test_split(
        regimes.X_regime_a,
        regimes.y_regime_a,
        test_size=200,
        stratify=regimes.y_regime_a,
        random_state=SEED,
    )
    train_sizes = [40, 80, 160, 320, 640]
    seeds = [42, 101, 202]
    records: List[Dict[str, Any]] = []

    for n_tr in train_sizes:
        for s in seeds:
            X_sub, _, y_sub, _ = train_test_split(
                X_pool, y_pool, train_size=n_tr, stratify=y_pool, random_state=s
            )

            res_svm, _, _ = run_classical_model("rbf_svm", X_sub, y_sub, X_test, y_test, seed=s)
            res_mlp, _, _ = run_classical_model(
                "mlp_matched", X_sub, y_sub, X_test, y_test, seed=s, vqc_param_budget=50, mlp_epochs=35
            )
            res_qk, _, _ = run_quantum_kernel_svm(
                X_sub, y_sub, X_test, y_test, encoding="iqp_zz", topology="domain_grouped", alpha=0.5, seed=s
            )
            res_vqc, _, _ = run_vqc(
                X_sub, y_sub, X_test, y_test,
                n_layers=3, topology="domain_grouped", encoding="angle_ry", alpha=np.pi,
                reupload=False, epochs=35, batch_size=32, lr=0.05, patience=8, seed=s,
            )

            for model_label, r in [
                ("Classical RBF-SVM", res_svm),
                ("Param-Matched MLP (51p)", res_mlp),
                ("QKernel SVM (IQP-ZZ)", res_qk),
                ("VQC (50p)", res_vqc),
            ]:
                records.append(
                    {
                        "n_train": n_tr,
                        "seed": s,
                        "model": model_label,
                        **r.metrics,
                        "train_time_s": r.train_time_s,
                        "n_params": r.n_params,
                    }
                )

        sub = [r for r in records if r["n_train"] == n_tr]
        msg = " | ".join(
            f"{m}={np.mean([r['macro_f1'] for r in sub if r['model'] == m]):.3f}"
            for m in ["Classical RBF-SVM", "Param-Matched MLP (51p)", "QKernel SVM (IQP-ZZ)", "VQC (50p)"]
        )
        print(f"  N_train={n_tr:3d} | {msg}")

    summary = _aggregate_fold_results(records, ["model", "n_train"])
    return {"runs": records, "summary": summary}


def run_ablation4_noise_resilience(regimes: HTRU2Regimes) -> Dict[str, Any]:
    """Gold Ablation 4: NISQ Depolarizing Noise Stress Test on default.mixed."""
    print("\n=== Gold Ablation 4: NISQ Depolarizing Noise Stress Test ===")
    X_sub, _, y_sub, _ = train_test_split(
        regimes.X_regime_a,
        regimes.y_regime_a,
        train_size=180,
        stratify=regimes.y_regime_a,
        random_state=SEED,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sub, y_sub, train_size=120, test_size=60, stratify=y_sub, random_state=SEED
    )

    # Train clean VQC once on 120 samples, then test under increasing depolarizing noise
    _, prep_vqc, trained_vqc = run_vqc(
        X_tr, y_tr, X_te, y_te,
        n_layers=3, topology="domain_grouped", encoding="angle_ry", alpha=np.pi,
        reupload=False, epochs=35, batch_size=32, lr=0.05, patience=8, seed=SEED,
    )

    noise_levels = [0.0, 0.005, 0.01, 0.02, 0.05]
    records: List[Dict[str, Any]] = []

    for p in noise_levels:
        m_qk = evaluate_noisy_qkernel_svm(
            X_tr, y_tr, X_te, y_te,
            noise_p=p, encoding="iqp_zz", topology="domain_grouped", alpha=0.5, reps=2, C=10.0, seed=SEED,
        )
        m_vqc = evaluate_noisy_vqc(trained_vqc, prep_vqc, X_te, y_te, noise_p=p)
        records.append({"model": "QKernel SVM (IQP-ZZ)", "noise_p": p, **m_qk})
        records.append({"model": "VQC (50p)", "noise_p": p, **m_vqc})
        print(
            f"  p={p:.3f} | QKernel MacroF1={m_qk['macro_f1']:.4f} (var={m_qk['off_diag_var']:.5f}) "
            f"| VQC MacroF1={m_vqc['macro_f1']:.4f}"
        )

    return {"runs": records}


def main() -> None:
    t_start = time.perf_counter()
    results_dir = PROJECT_ROOT / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X, y, feature_names = load_htru2()
    regimes = make_regimes(X, y, n_balanced=1000, n_holdout=2000, seed=SEED)

    exp1 = run_main_benchmark(regimes)
    exp_abl1 = run_ablation1_topology(regimes, exp1["_vqc_domain_folds"])
    exp_abl2 = run_ablation2_bandwidth(regimes)
    exp_abl3 = run_ablation3_sample_efficiency(regimes)
    exp_abl4 = run_ablation4_noise_resilience(regimes)

    # Save CSV tables
    pd.DataFrame(exp1["regime_a_folds"]).to_csv(tables_dir / "regime_a_cv_folds.csv", index=False)
    pd.DataFrame(exp1["regime_a_summary"]).to_csv(tables_dir / "regime_a_cv_summary.csv", index=False)
    pd.DataFrame(exp1["regime_b_holdout"]).to_csv(tables_dir / "regime_b_holdout.csv", index=False)
    pd.DataFrame(exp_abl1["summary"]).to_csv(tables_dir / "ablation1_topology.csv", index=False)
    pd.DataFrame(exp_abl2["summary"]).to_csv(tables_dir / "ablation2_bandwidth.csv", index=False)
    pd.DataFrame(exp_abl3["summary"]).to_csv(tables_dir / "ablation3_sample_efficiency.csv", index=False)
    pd.DataFrame(exp_abl4["runs"]).to_csv(tables_dir / "ablation4_noise_resilience.csv", index=False)

    payload = {
        "metadata": {
            "seed": SEED,
            "total_rows": int(len(y)),
            "total_pulsars": int(np.sum(y == 1)),
            "total_rfi": int(np.sum(y == 0)),
            "regime_a_size": int(len(regimes.y_regime_a)),
            "regime_a_pulsars": int(np.sum(regimes.y_regime_a == 1)),
            "regime_b_size": int(len(regimes.y_regime_b)),
            "regime_b_pulsars": int(np.sum(regimes.y_regime_b == 1)),
            "regime_b_pulsar_rate": float(np.mean(regimes.y_regime_b)),
            "feature_names": feature_names,
            "total_runtime_s": float(time.perf_counter() - t_start),
        },
        "main_benchmark": {
            "regime_a_folds": exp1["regime_a_folds"],
            "regime_a_summary": exp1["regime_a_summary"],
            "regime_b_holdout": exp1["regime_b_holdout"],
        },
        "ablation1_topology": exp_abl1,
        "ablation2_bandwidth": exp_abl2,
        "ablation3_sample_efficiency": exp_abl3,
        "ablation4_noise_resilience": exp_abl4,
    }

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nAll experiments finished in {time.perf_counter() - t_start:.1f}s. Saved to {results_dir}.")


if __name__ == "__main__":
    main()
