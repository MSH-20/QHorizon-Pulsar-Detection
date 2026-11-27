"""Publication-ready 300-DPI figure generation from logged results/metrics.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import HTRU2Preprocessor, get_cv_splits, load_htru2, make_regimes
from src.quantum_circuits import TOPOLOGIES, compute_statevector_matrix, fidelity_kernel_from_states

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "grey": "#595959",
    "dark": "#1F2937",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_fig1_topology(fig_dir: Path) -> None:
    """Fig 1: 8-Qubit physical register assignment and 4 entanglement topologies."""
    _configure_style()
    fig, axes = plt.subplots(1, 4, figsize=(15.8, 5.0))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.77, wspace=0.10)

    # Place qubits 0..3 (Pulse Profile) on top row and 4..7 (DM-SNR) on bottom row
    moments = ["Mean", "Std Dev", "Kurtosis", "Skewness"]
    coords: Dict[int, tuple[float, float]] = {}
    for idx in range(4):
        coords[idx] = (idx * 1.15, 1.35)
        coords[idx + 4] = (idx * 1.15, 0.0)

    topo_titles = [
        ("none", "1. None (Product State)\n0 Entangling Pairs"),
        ("linear", "2. Linear Chain\n7 Nearest-Neighbor Pairs"),
        ("domain_grouped", "3. Domain-Grouped (Ours)\n12 Intra- & Cross-Moment Pairs"),
        ("full", "4. All-to-All (Full)\n28 Pairwise Connections"),
    ]

    for ax, (topo_key, title) in zip(axes, topo_titles):
        ax.set_title(title, pad=12)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Register group background boxes
        box_prof = FancyBboxPatch(
            (-0.42, 0.94), 4.29, 0.84, boxstyle="round,pad=0.08",
            facecolor="#EBF5FB", edgecolor=PALETTE["blue"], linewidth=1.1, alpha=0.75, zorder=0
        )
        box_dm = FancyBboxPatch(
            (-0.42, -0.44), 4.29, 0.84, boxstyle="round,pad=0.08",
            facecolor="#FEF5E7", edgecolor=PALETTE["orange"], linewidth=1.1, alpha=0.75, zorder=0
        )
        ax.add_patch(box_prof)
        ax.add_patch(box_dm)
        ax.text(1.72, 1.92, "Pulse Profile Register (q0-q3)", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=PALETTE["blue"])
        ax.text(1.72, -0.57, "DM-SNR Curve Register (q4-q7)", ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=PALETTE["orange"])

        edges = TOPOLOGIES[topo_key]
        for i, j in edges:
            x1, y1 = coords[i]
            x2, y2 = coords[j]
            is_cross = (i < 4) != (j < 4)
            is_ring_wrap = (i, j) in [(3, 0), (7, 4)]
            is_full_nonadj_intra = (
                topo_key == "full" and not is_cross and abs(i - j) > 1
            )
            if topo_key == "domain_grouped" and is_cross:
                ax.plot([x1, x2], [y1, y2], color=PALETTE["green"], lw=2.0, ls="-", zorder=2)
            elif is_ring_wrap:
                rad = 0.42 if i < 4 else -0.42
                ax.annotate(
                    "", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-", color=PALETTE["dark"], lw=1.5,
                                    connectionstyle=f"arc3,rad={rad}"),
                    zorder=1,
                )
            elif is_full_nonadj_intra:
                span = abs(i - j)
                rad = (-0.28 if span == 2 else -0.46) if i < 4 else (0.28 if span == 2 else 0.46)
                ax.annotate(
                    "", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-", color=PALETTE["dark"], lw=1.0, alpha=0.55,
                                    connectionstyle=f"arc3,rad={rad}"),
                    zorder=1,
                )
            else:
                alpha_line = 0.45 if topo_key == "full" else 0.85
                lw = 1.0 if topo_key == "full" else 1.7
                ax.plot([x1, x2], [y1, y2], color=PALETTE["dark"], lw=lw, alpha=alpha_line, zorder=1)

        for q in range(8):
            xq, yq = coords[q]
            color = PALETTE["blue"] if q < 4 else PALETTE["orange"]
            ax.scatter([xq], [yq], s=420, facecolor=color, edgecolor="white", linewidth=1.5, zorder=4)
            ax.text(xq, yq, f"q{q}", ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold", zorder=5)
            offset = 0.21 if q < 4 else -0.22
            ax.text(xq, yq + offset, moments[q % 4], ha="center", va="center",
                    fontsize=7.8, color=PALETTE["dark"], zorder=5)

        ax.set_xlim(-0.55, 4.0)
        ax.set_ylim(-0.78, 2.08)

    fig.suptitle(
        "8-Qubit Physics-Informed Feature Mapping & Entanglement Topologies (HTRU2)",
        fontsize=13.5, fontweight="bold", y=0.96,
    )
    fig.savefig(fig_dir / "fig1_circuit_and_topology.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_benchmark(data: Dict[str, Any], fig_dir: Path) -> None:
    """Fig 2: Main benchmark on Regime A (5-fold CV) and Regime B (imbalanced holdout)."""
    _configure_style()
    df_a = pd.DataFrame(data["main_benchmark"]["regime_a_summary"])
    df_b = pd.DataFrame(data["main_benchmark"]["regime_b_holdout"])

    # Clean short labels preserving exact order
    short_map = {
        "Logistic Regression": "LogReg\n(9p)",
        "Classical RBF-SVM": "RBF-SVM\n(Classical)",
        "Param-Matched MLP (51p)": "MLP\n(51p)",
        "Random Forest (200 trees)": "Random\nForest",
        "QKernel SVM (IQP-ZZ, Domain)": "QKernel SVM\n(8q IQP-ZZ)",
        "VQC (domain_grouped, 50p)": "VQC\n(8q, 50p)",
        "Re-uploading VQC (domain_grouped, 50p)": "Re-up VQC\n(8q, 50p)",
    }

    order = [m for m in short_map if m in set(df_a["model"])]
    df_a = df_a.set_index("model").loc[order].reset_index()
    df_b = df_b.set_index("model").loc[order].reset_index()
    labels = [short_map[m] for m in order]
    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True)

    # Panel A: Regime A (Balanced 5-Fold CV)
    b1 = ax1.bar(
        x - w / 2, df_a["macro_f1_mean"], w, yerr=df_a["macro_f1_std"],
        capsize=3, label="Macro-F1", color=PALETTE["blue"], edgecolor="white",
    )
    b2 = ax1.bar(
        x + w / 2, df_a["roc_auc_mean"], w, yerr=df_a["roc_auc_std"],
        capsize=3, label="ROC-AUC", color=PALETTE["sky"], edgecolor="white",
    )
    ax1.set_title("Regime A: Balanced 5-Fold CV (N=1,000, 50/50)")
    ax1.set_ylabel("Score (Mean +/- Std)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.85, 1.033)
    ax1.axvline(3.5, color=PALETTE["grey"], ls=":", lw=1.2)
    ax1.text(1.5, 1.021, "Classical Baselines", ha="center", fontsize=8.8, color=PALETTE["grey"])
    ax1.text(5.0, 1.021, "8-Qubit Quantum", ha="center", fontsize=8.8, color=PALETTE["orange"])
    ax1.legend(loc="lower right", frameon=True)
    for rect, err in zip(b1, df_a["macro_f1_std"]):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + err + 0.005, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=7.6)

    # Panel B: Regime B (Imbalanced Sky-Survey Holdout)
    b3 = ax2.bar(
        x - w / 2, df_b["pr_auc"], w, label="PR-AUC (Threshold-Free)",
        color=PALETTE["green"], edgecolor="white",
    )
    b4 = ax2.bar(
        x + w / 2, df_b["pulsar_f1"], w, label="Pulsar F1 (Class 1 @ 0.5)",
        color=PALETTE["orange"], edgecolor="white",
    )
    ax2.set_title("Regime B: Untouched Sky-Survey Holdout (N=2,000, 9.2% Pulsars)")
    ax2.set_ylabel("Score")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0.65, 1.03)
    ax2.axvline(3.5, color=PALETTE["grey"], ls=":", lw=1.2)
    ax2.legend(loc="lower right", frameon=True)
    for rect in list(b3) + list(b4):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.006, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=7.2, rotation=90)

    fig.suptitle("Fair Classical vs. 8-Qubit Quantum Benchmark on HTRU2", fontsize=13, fontweight="bold")
    fig.savefig(fig_dir / "fig2_model_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_bandwidth_concentration(data: Dict[str, Any], fig_dir: Path) -> None:
    """Fig 3: Encoding bandwidth alpha vs Macro-F1 & kernel variance + Gram matrix heatmaps."""
    _configure_style()
    df = pd.DataFrame(data["ablation2_bandwidth"]["summary"])
    gram_ex = data["ablation2_bandwidth"]["gram_examples"]
    opt_alpha = data["ablation2_bandwidth"]["optimal_iqp_domain_alpha"]

    fig = plt.figure(figsize=(15.0, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    # Top-left & middle (span 2 cols): Macro-F1 across encodings vs alpha
    ax_f1 = fig.add_subplot(gs[0, :2])
    colors = {
        "IQP-ZZ (Domain)": PALETTE["blue"],
        "IQP-ZZ (Linear)": PALETTE["sky"],
        "Data Re-uploading": PALETTE["green"],
        "Angle (RY)": PALETTE["orange"],
    }
    markers = {
        "IQP-ZZ (Domain)": "o",
        "IQP-ZZ (Linear)": "s",
        "Data Re-uploading": "^",
        "Angle (RY)": "D",
    }
    for enc_label, grp in df.groupby("encoding_label", sort=False):
        grp_s = grp.sort_values("alpha")
        ax_f1.plot(
            grp_s["alpha"], grp_s["macro_f1_mean"],
            marker=markers[enc_label], lw=2.2, color=colors[enc_label], label=enc_label,
        )
        ax_f1.fill_between(
            grp_s["alpha"],
            grp_s["macro_f1_mean"] - grp_s["macro_f1_std"],
            grp_s["macro_f1_mean"] + grp_s["macro_f1_std"],
            color=colors[enc_label], alpha=0.08,
        )
    ax_f1.axvline(opt_alpha, color=PALETTE["grey"], ls="--", lw=1.2)
    ax_f1.text(opt_alpha + 0.06, 0.967, f"Peak F1 alpha = {opt_alpha:.2f}",
               fontsize=8.5, color=PALETTE["dark"], fontweight="bold")
    ax_f1.set_title("A. Encoding Bandwidth (alpha) vs. 5-Fold Macro-F1")
    ax_f1.set_xlabel("Encoding Scaling Factor alpha (rad)")
    ax_f1.set_ylabel("5-Fold Macro-F1")
    ax_f1.legend(loc="lower right", frameon=True, ncol=2)

    # Top-right: Dual-axis Kernel Concentration Diagnostics for IQP-ZZ (Domain)
    ax_var = fig.add_subplot(gs[0, 2])
    dom = df[df["encoding_label"] == "IQP-ZZ (Domain)"].sort_values("alpha")
    l1 = ax_var.plot(
        dom["alpha"], dom["off_diag_var_mean"], marker="o", lw=2.2,
        color=PALETTE["purple"], label="Off-Diag Kernel Var",
    )
    ax_var.set_xlabel("Bandwidth alpha (rad)")
    ax_var.set_ylabel("Off-Diagonal Variance", color=PALETTE["purple"])
    ax_var.tick_params(axis="y", labelcolor=PALETTE["purple"])

    ax_kta = ax_var.twinx()
    ax_kta.spines["top"].set_visible(False)
    ax_kta.grid(False)
    l2 = ax_kta.plot(
        dom["alpha"], dom["kta_centered_mean"], marker="s", lw=2.0, ls="--",
        color=PALETTE["orange"], label="Centered KTA",
    )
    ax_kta.set_ylabel("Centered Kernel-Target Alignment", color=PALETTE["orange"])
    ax_kta.tick_params(axis="y", labelcolor=PALETTE["orange"])
    ax_var.set_title("B. Kernel Concentration (IQP-ZZ Domain)")
    lines = l1 + l2
    ax_var.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, fontsize=8.2)

    # Compute Panel D Gram matrix at alpha=0.50 (peak KTA=0.552, Macro-F1=0.944) for crisp block contrast
    seed = int(data["metadata"]["seed"])
    X_all, y_all, _ = load_htru2()
    regimes = make_regimes(X_all, y_all, n_balanced=1000, n_holdout=2000, seed=seed)
    tr0, _ = get_cv_splits(regimes.X_regime_a, regimes.y_regime_a, n_splits=5, seed=seed)[0]
    prep0 = HTRU2Preprocessor().fit(regimes.X_regime_a[tr0])
    X_tr0 = prep0.transform(regimes.X_regime_a[tr0])
    y_tr0 = regimes.y_regime_a[tr0]
    X_vis = X_tr0[np.concatenate([np.where(y_tr0 == 0)[0][:50], np.where(y_tr0 == 1)[0][:50]])]
    S_050 = compute_statevector_matrix(
        X_vis, encoding="iqp_zz", topology="domain_grouped", alpha=0.50, reps=2
    )
    K_050 = fidelity_kernel_from_states(S_050, S_050)

    # Bottom row: 3 Gram Matrix Heatmaps (50 RFI, 50 Pulsars)
    heatmap_specs = [
        (np.asarray(gram_ex["under_alpha_0.1"], dtype=np.float64),
         "C. Under-Scaled (alpha = 0.10)\nNear-Rank-1 Matrix (K_ij ~ 1)"),
        (K_050,
         "D. Peak-KTA Bandwidth (alpha = 0.50)\nClear Pulsar/RFI Block Structure (KTA=0.552)"),
        (np.asarray(gram_ex["concentrated_pi"], dtype=np.float64),
         "E. Concentrated (alpha = pi)\nExponential Concentration (K -> I)"),
    ]
    for col_idx, (K_mat, title) in enumerate(heatmap_specs):
        ax_hm = fig.add_subplot(gs[1, col_idx])
        ax_hm.grid(False)
        im = ax_hm.imshow(K_mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax_hm.axhline(49.5, color="white", ls="--", lw=1.0)
        ax_hm.axvline(49.5, color="white", ls="--", lw=1.0)
        ax_hm.set_title(title, fontsize=10)
        ax_hm.set_xticks([25, 75])
        ax_hm.set_xticklabels(["RFI (0-49)", "Pulsar (50-99)"])
        ax_hm.set_yticks([25, 75])
        ax_hm.set_yticklabels(["RFI", "Pulsar"])
        cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Kernel Concentration & Feature-Map Bandwidth Analysis on 8-Qubit HTRU2",
        fontsize=13, fontweight="bold",
    )
    fig.savefig(fig_dir / "fig3_bandwidth_concentration.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_entanglement_ablation(data: Dict[str, Any], fig_dir: Path) -> None:
    """Fig 4: Entanglement topology ablation across QKernel SVM and VQC."""
    _configure_style()
    df = pd.DataFrame(data["ablation1_topology"]["summary"])
    topo_order = ["none", "linear", "domain_grouped", "full"]
    topo_labels = ["None\n(0 CNOT)", "Linear\n(7 pairs)", "Domain-Grouped\n(12 pairs)", "Full\n(28 pairs)"]

    qk = df[df["family"] == "QKernel SVM"].set_index("topology").loc[topo_order].reset_index()
    vqc = df[df["family"] == "VQC (50p)"].set_index("topology").loc[topo_order].reset_index()

    x = np.arange(len(topo_order))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    b1 = ax1.bar(x - w / 2, qk["macro_f1_mean"], w, yerr=qk["macro_f1_std"], capsize=4,
                 label="QKernel SVM (IQP-ZZ)", color=PALETTE["blue"], edgecolor="white")
    b2 = ax1.bar(x + w / 2, vqc["macro_f1_mean"], w, yerr=vqc["macro_f1_std"], capsize=4,
                 label="VQC (8q, 50p)", color=PALETTE["orange"], edgecolor="white")
    ax1.set_title("A. Entanglement Topology vs. 5-Fold Macro-F1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(topo_labels)
    ax1.set_ylabel("Macro-F1 (Mean +/- Std)")
    min_f1 = min(qk["macro_f1_mean"].min(), vqc["macro_f1_mean"].min())
    ax1.set_ylim(max(0.5, min_f1 - 0.04), 1.012)
    ax1.legend(loc="lower right", frameon=True)
    for rect, err in zip(b1, qk["macro_f1_std"]):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + err + 0.004, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=8.0)
    for rect, err in zip(b2, vqc["macro_f1_std"]):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + err + 0.004, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=8.0)

    b3 = ax2.bar(x - w / 2, qk["roc_auc_mean"], w, yerr=qk["roc_auc_std"], capsize=4,
                 label="QKernel SVM (IQP-ZZ)", color=PALETTE["sky"], edgecolor="white")
    b4 = ax2.bar(x + w / 2, vqc["roc_auc_mean"], w, yerr=vqc["roc_auc_std"], capsize=4,
                 label="VQC (8q, 50p)", color=PALETTE["amber"], edgecolor="white")
    ax2.set_title("B. Entanglement Topology vs. 5-Fold ROC-AUC")
    ax2.set_xticks(x)
    ax2.set_xticklabels(topo_labels)
    ax2.set_ylabel("ROC-AUC (Mean +/- Std)")
    min_auc = min(qk["roc_auc_mean"].min(), vqc["roc_auc_mean"].min())
    ax2.set_ylim(max(0.5, min_auc - 0.03), 1.010)
    ax2.legend(loc="lower right", frameon=True)
    for rect, err in zip(b3, qk["roc_auc_std"]):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + err + 0.004, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=8.0)
    for rect, err in zip(b4, vqc["roc_auc_std"]):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + err + 0.004, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=8.0)

    fig.suptitle("Gold Ablation 1: Impact of Physics-Informed Entanglement Topology", fontsize=13, fontweight="bold")
    fig.savefig(fig_dir / "fig4_entanglement_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_sample_efficiency(data: Dict[str, Any], fig_dir: Path) -> None:
    """Fig 5: Sample efficiency learning curves (N_train vs Test Macro-F1)."""
    _configure_style()
    df = pd.DataFrame(data["ablation3_sample_efficiency"]["summary"])

    styles = {
        "Classical RBF-SVM": (PALETTE["dark"], "s", "--"),
        "Param-Matched MLP (51p)": (PALETTE["amber"], "^", "-."),
        "QKernel SVM (IQP-ZZ)": (PALETTE["blue"], "o", "-"),
        "VQC (50p)": (PALETTE["orange"], "D", "-"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    for model_name, (col, mk, ls) in styles.items():
        grp = df[df["model"] == model_name].sort_values("n_train")
        ax1.plot(grp["n_train"], grp["macro_f1_mean"], color=col, marker=mk, ls=ls, lw=2.2, label=model_name)
        ax1.fill_between(
            grp["n_train"],
            grp["macro_f1_mean"] - grp["macro_f1_std"],
            grp["macro_f1_mean"] + grp["macro_f1_std"],
            color=col, alpha=0.14,
        )

        ax2.plot(grp["n_train"], grp["roc_auc_mean"], color=col, marker=mk, ls=ls, lw=2.2, label=model_name)
        ax2.fill_between(
            grp["n_train"],
            grp["roc_auc_mean"] - grp["roc_auc_std"],
            grp["roc_auc_mean"] + grp["roc_auc_std"],
            color=col, alpha=0.14,
        )

    for ax, title, ylabel in [
        (ax1, "A. Sample Efficiency: Test Macro-F1 (3 Seeds)", "Test Macro-F1 (N_test=200)"),
        (ax2, "B. Sample Efficiency: Test ROC-AUC (3 Seeds)", "Test ROC-AUC (N_test=200)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Training Set Size (N_train, log2 scale)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
        ax.set_xticks([40, 80, 160, 320, 640])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Gold Ablation 3: Small-Sample Regime vs. Larger-Data Regime", fontsize=13, fontweight="bold")
    fig.savefig(fig_dir / "fig5_sample_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_noise_resilience(data: Dict[str, Any], fig_dir: Path) -> None:
    """Fig 6: NISQ depolarizing noise resilience and kernel variance collapse on default.mixed."""
    _configure_style()
    df = pd.DataFrame(data["ablation4_noise_resilience"]["runs"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.3), constrained_layout=True)

    for model_name, col, mk in [
        ("QKernel SVM (IQP-ZZ)", PALETTE["blue"], "o"),
        ("VQC (50p)", PALETTE["orange"], "D"),
    ]:
        grp = df[df["model"] == model_name].sort_values("noise_p")
        ax1.plot(grp["noise_p"] * 100, grp["macro_f1"], color=col, marker=mk, lw=2.3, label=model_name)
        ax2.plot(grp["noise_p"] * 100, grp["roc_auc"], color=col, marker=mk, lw=2.3, label=model_name)

    ax1.set_title("A. Macro-F1 Under Gate Noise")
    ax1.set_xlabel("Depolarizing Error Rate p (%)")
    ax1.set_ylabel("Test Macro-F1 (N_test=60)")
    ax1.set_ylim(0.55, 1.00)
    ax1.legend(loc="lower left", frameon=True)

    ax2.set_title("B. ROC-AUC & Calibration Shift")
    ax2.set_xlabel("Depolarizing Error Rate p (%)")
    ax2.set_ylabel("Test ROC-AUC (N_test=60)")
    ax2.set_ylim(0.18, 1.05)
    ax2.legend(loc="lower left", frameon=True)
    ax2.annotate(
        "VQC ranking holds (0.904);\nbias shift hurts F1",
        xy=(5.0, 0.904), xytext=(2.25, 0.72),
        arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.4),
        fontsize=8.3, color=PALETTE["orange"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["orange"], alpha=0.9),
    )
    ax2.annotate(
        "Platt scaling inversion\n(var=1.8e-8)",
        xy=(5.0, 0.261), xytext=(2.15, 0.42),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.4),
        fontsize=8.3, color=PALETTE["blue"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["blue"], alpha=0.9),
    )

    # Panel C: QKernel Off-Diagonal Variance (log10) vs p (%) + 10^4-shot noise floor
    qk_grp = df[df["model"] == "QKernel SVM (IQP-ZZ)"].sort_values("noise_p")
    ax3.semilogy(
        qk_grp["noise_p"] * 100, qk_grp["off_diag_var"],
        color=PALETTE["purple"], marker="s", lw=2.3, label="QKernel Off-Diag Var",
    )
    ax3.axhline(1e-4, color=PALETTE["dark"], ls="--", lw=1.4)
    ax3.text(
        0.15, 1.5e-4, "10^4-shot noise floor (~1/N_shots)",
        fontsize=8.3, color=PALETTE["dark"], fontweight="bold", va="bottom",
    )
    ax3.annotate(
        "2,300x collapse\n(var=2.0e-5) at p=2%",
        xy=(2.0, 2.03e-5), xytext=(0.18, 2.5e-6),
        arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.4),
        fontsize=8.2, color=PALETTE["purple"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["purple"], alpha=0.9),
    )
    ax3.set_title("C. QKernel Variance Collapse")
    ax3.set_xlabel("Depolarizing Error Rate p (%)")
    ax3.set_ylabel("Off-Diagonal Kernel Variance (log10)")
    ax3.set_ylim(5e-9, 2e-1)
    ax3.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Gold Ablation 4: NISQ Depolarizing Noise Stress Test (default.mixed)",
        fontsize=13, fontweight="bold",
    )
    fig.savefig(fig_dir / "fig6_noise_resilience.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(metrics_path: Path | None = None, fig_dir: Path | None = None) -> None:
    """Load metrics.json and render all 6 publication-quality 300-DPI PNG figures."""
    if metrics_path is None:
        metrics_path = PROJECT_ROOT / "results" / "metrics.json"
    if fig_dir is None:
        fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_fig1_topology(fig_dir)
    plot_fig2_benchmark(data, fig_dir)
    plot_fig3_bandwidth_concentration(data, fig_dir)
    plot_fig4_entanglement_ablation(data, fig_dir)
    plot_fig5_sample_efficiency(data, fig_dir)
    plot_fig6_noise_resilience(data, fig_dir)
    print(f"Generated all 6 figures in {fig_dir}")


if __name__ == "__main__":
    generate_all_figures()
