# Quantum vs. Classical Radio Pulsar Classification on HTRU2: When Is an 8-Qubit Quantum Model Worth It?

**Competition:** Q//Horizon 2026 Quantum Computing Competition (The American University in Cairo & Afretec Network)  
**Team:** `[Team Name]` — `[Member 1]`, `[Member 2]`, `[Member 3]`, `[Member 4]`  
**Repository:** `qhorizon-2026-htru2/` (Seed = 42, Python 3.14, PennyLane 0.45.1, PyTorch 2.15, scikit-learn 1.9.1)

---

## 1. Research Question & Dataset (Page 1)

**Core Question:** *Can an 8-qubit quantum machine learning (QML) classifier learn to separate real radio pulsars from Radio Frequency Interference (RFI) on the HTRU2 dataset—and under what regimes is it worth it compared to fair classical baselines?*

**Dataset:** We use the **HTRU2** pulsar candidate dataset (UCI Machine Learning Repository ID 372; **R. J. Lyon et al., *MNRAS* 459(1), 1104–1123, 2016**), containing **17,898** candidates, **8** continuous astrophysical summary features, zero missing values, and a realistic natural imbalance of **1,639 real pulsars (9.16%)** vs. **16,259 RFI/noise examples (90.84%)**. Because HTRU2 has exactly 8 features, we assign **1 feature per qubit (8 qubits total, within the 10-qubit limit)** with zero PCA distortion, grouped into two physical registers:
- **Qubits 0–3 (Integrated Pulse Profile):** Mean (`q0`), Std Dev (`q1`), Excess Kurtosis (`q2`), Skewness (`q3`).
- **Qubits 4–7 (DM-SNR Curve):** Mean (`q4`), Std Dev (`q5`), Excess Kurtosis (`q6`), Skewness (`q7`).  
*(Data integrity check: `ucimlrepo` metadata corrects the raw CSV column header swap between kurtosis and skewness, verified via Pearson's bound $\gamma_2 \ge \gamma_1^2 - 2$ holding for 100% of rows on both curves.)*

**Two Strictly Leak-Free Regimes:**
1. **Regime A (Balanced 5-Fold Stratified CV):** After holding out Regime B, we sample **1,000** candidates (**500 pulsars, 500 RFI**, `seed=42`) so every classical and quantum model trains and validates on identical folds without class-imbalance artifacts obscuring circuit comparisons.
2. **Regime B (Untouched Sky-Survey Holdout):** **2,000** naturally imbalanced candidates (**183 pulsars, 9.15%**; zero overlap with Regime A), isolated prior to any model selection. Models trained on Regime A are evaluated directly on Regime B to measure real-world precision/recall transfer under prior shift.
3. **Fold-Safe Preprocessing:** `StandardScaler -> clip[-3, 3] -> MinMaxScaler(0, 1)` is fitted **strictly inside each training fold**, then scaled by encoding bandwidth $\alpha$ inside the quantum circuit.

---

## 2. Quantum Model Design & Fair Classical Baselines (Page 2)

### Quantum Models (Strictly 8 Qubits)
1. **Quantum Kernel SVM (`QKernel SVM`):** Encodes $\mathbf{x} \in [0, 1]^8$ via an `IQP-ZZ` feature map ($r=2$ repetitions of $H^{\otimes 8}$, single-qubit $R_Z(2\alpha x_i)$, and two-qubit $ZZ$ phase gates $\text{CNOT}_{ij} R_Z(2\alpha x_i x_j) \text{CNOT}_{ij}$). Rather than running $O(N^2)$ pairwise overlap circuits, we evaluate statevectors $S \in \mathbb{C}^{N \times 256}$ in $O(N)$ calls and compute $K_{ij} = |\langle \psi(\mathbf{x}_i) | \psi(\mathbf{x}_j) \rangle|^2 = |(S S^\dagger)_{ij}|^2$ (unit-tested to match compute-uncompute circuits to $< 10^{-10}$). Bandwidth $\alpha \in \{0.25, 0.5, 1.0\}$ and SVM $C \in \{0.1, 1, 10, 50\}$ are tuned strictly inside each training fold.
2. **Physics-Informed Dual-Register Entanglement (`domain_grouped`, 12 pairs):** Couples intra-curve rings `(0,1)-(1,2)-(2,3)-(3,0)` and `(4,5)-(5,6)-(6,7)-(7,4)` plus cross-moment bridges `(0,4), (1,5), (2,6), (3,7)` linking identical statistical moments across the Pulse Profile and DM-SNR curves (see **Figure 1**).
3. **Variational Quantum Classifier (`VQC`, 50 params) & Data Re-uploading VQC (`50` params):** Uses $L=3$ layers of $R_Y(\theta_{l,q,0}) R_Z(\theta_{l,q,1})$ + `domain_grouped` CNOTs (`48` circuit params) plus an affine $\langle Z_0 \rangle$ readout (`2` params; **50 total**). Data Re-uploading interleaves $R_Y(\pi x_q)$ before each of the 3 variational blocks under the exact same 50-parameter budget. Both train for up to 35 epochs with PyTorch `Adam (lr=0.05)`, `BCEWithLogitsLoss`, `CosineAnnealingLR`, batch size 32, and early stopping (`patience=8`).

### Fair Classical Baselines (Matched by Model Family)
- **Logistic Regression** (9 params, L2 tuned $C$) — linear ceiling.
- **Classical RBF-SVM** (tuned $C, \gamma$) — direct classical kernel counterpart to `QKernel SVM`.
- **Parameter-Matched PyTorch MLP** (`8 -> 5 -> 1`, **51 params**) — directly matched to the **50-param** VQC and trained with identical `Adam`, `BCEWithLogitsLoss`, `CosineAnnealingLR`, batch size 32, and early stopping.
- **Random Forest** (`200` trees, tuned `max_depth` and `min_samples_leaf`) — strong classical tabular ceiling.

> *[Embed Figure 1: `results/figures/fig1_circuit_and_topology.png` — 8-Qubit Physics-Informed Register Map & 4 Entanglement Topologies]*

---

## 3. Main Benchmark Results: Regime A & Regime B (Page 2–3)

| Model | Params | Regime A: Macro-F1 (5-Fold CV) | Regime A: ROC-AUC | Regime A: Time (s) | Regime B: Macro-F1 | Regime B: Pulsar F1 | Regime B: PR-AUC | Regime B: ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 9 | $0.9389 \pm 0.0226$ | $0.9728 \pm 0.0164$ | 0.16 | 0.9103 | 0.8384 | **0.9221** | 0.9718 |
| **Classical RBF-SVM** | 130 | **$0.9459 \pm 0.0229$** | $0.9749 \pm 0.0149$ | 1.47 | 0.9075 | 0.8333 | 0.9154 | **0.9723** |
| **Param-Matched MLP** | 51 | $0.9309 \pm 0.0214$ | $0.9680 \pm 0.0151$ | 0.60 | 0.8958 | 0.8128 | 0.9118 | 0.9695 |
| **Random Forest (200)** | ~12,183 | $0.9379 \pm 0.0206$ | **$0.9757 \pm 0.0119$** | 4.37 | 0.8958 | 0.8128 | 0.9072 | 0.9688 |
| **QKernel SVM (IQP-ZZ)** | 137 | $0.9439 \pm 0.0231$ | $0.9745 \pm 0.0146$ | 15.88 | **0.9144** | **0.8454** | 0.8996 | 0.9703 |
| **VQC (`domain_grouped`)** | 50 | $0.9339 \pm 0.0208$ | $0.9668 \pm 0.0143$ | 43.13 | 0.9038 | 0.8265 | 0.9178 | 0.9682 |
| **Re-uploading VQC** | 50 | $0.9339 \pm 0.0217$ | $0.9662 \pm 0.0161$ | 53.30 | 0.8589 | 0.7483 | 0.8762 | 0.9711 |

**Key Observations (Figure 2):**
1. **Parity—Not Supremacy—on Balanced HTRU2:** On Regime A, **Classical RBF-SVM leads** (`0.9459` Macro-F1) in 1.47 s, with **QKernel SVM** essentially tied within $0.002$ (`0.9439`, 15.88 s). All 7 models achieve ROC-AUC between `0.966` and `0.976` because pulsar vs. RFI moments are strongly structured in 8D space.
2. **Parameter-Matched VQC Outperforms the 51-Param MLP:** Under an equal ~50-parameter budget and identical optimizer schedule, **8-qubit VQC (`0.9339` Regime A / `0.9038` Regime B)** consistently edges out **MLP (`0.9309` / `0.8958`)** and achieves the second-highest Regime B PR-AUC (`0.9178`), though at ~70× longer simulation runtime.
3. **Prior-Shift Sensitivity on Regime B:** Training on 50/50 balanced Regime A and evaluating on 9.15%-pulsar Regime B lowers threshold-0.50 F1 for models whose uncalibrated logits drift (`Re-uploading VQC` retains `0.9711` ROC-AUC while Pulsar F1 drops to `0.7483` without prior recalibration), whereas `QKernel SVM` generalizes cleanly to the top Regime B Pulsar F1 (`0.8454`, Macro-F1 `0.9144`).

> *[Embed Figure 2: `results/figures/fig2_model_benchmark.png` — Regime A & Regime B Classical vs. Quantum Comparison]*

---

## 4. Depth of Insight: 4 Gold Ablations — When Is Quantum Worth It? (Page 3–4)

### Ablation 1: Physics-Informed Entanglement Topology (`fig4_entanglement_ablation.png`)
| Topology (CNOT Pairs) | QKernel Macro-F1 | QKernel KTA | VQC (50p) Macro-F1 | VQC ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `none` (0 pairs) | **$0.9469 \pm 0.0240$** | **0.5734** | $0.8728 \pm 0.0189$ | $0.9448 \pm 0.0173$ |
| `linear` (7 pairs) | $0.9449 \pm 0.0249$ | 0.5442 | $0.9008 \pm 0.0230$ | $0.9534 \pm 0.0171$ |
| `domain_grouped` (12 pairs) | $0.9439 \pm 0.0231$ | 0.5521 | **$0.9339 \pm 0.0208$** | **$0.9668 \pm 0.0143$** |
| `full` (28 pairs) | $0.9429 \pm 0.0245$ | 0.5253 | $0.9179 \pm 0.0208$ | $0.9627 \pm 0.0164$ |

- **Why `domain_grouped` Wins for VQC (+6.1% over `none`, +1.6% over `full`):** Measuring $\langle Z_0 \rangle$ without entanglement (`none`) isolates Qubit 0 (`Profile_mean`) from Qubits 1–7 (`0.8728`). A `linear` chain forces up to 7 CNOT hops from `q7` to `q0` (`0.9008`). `full` entanglement adds 28 CNOTs/layer (84 total), diluting gradients (`0.9179`). `domain_grouped` uses 12 physics-aligned CNOTs/layer so every feature sits within 2 hops of `q0`, achieving **`0.9339`**.
- **Why `none` Leads for QKernel SVM:** On HTRU2, a product-state kernel (`none`, `0.9469`) already captures smooth low-order statistical boundaries, whereas adding 28 $ZZ$ phases increases kernel effective rank without adding separable signal.

### Ablation 2: Bandwidth $\alpha$ & Exponential Kernel Concentration (`fig3_bandwidth_concentration.png`)
Sweeping $\alpha \in \{0.1, 0.25, 0.5, 1.0, 1.5, \pi\}$ on `IQP-ZZ (Domain)` exposes three distinct regimes:
1. **Under-scaled ($\alpha = 0.10$):** Off-diagonal kernel variance is $0.0001$, effective rank is $1.09$ ($K \approx \mathbf{1}\mathbf{1}^\top$), and Macro-F1 is `0.9318`.
2. **Optimal Window ($\alpha \in [0.25, 1.00]$):** Peak Macro-F1 **`0.9449`** at $\alpha=0.25$ (highest ROC-AUC `0.9745`), peak centered KTA **`0.5521`** at $\alpha=0.50$, and peak off-diagonal variance **`0.0941`** at $\alpha=1.00$ (`EffRank = 8.5`), revealing a sharp Pulsar/RFI block Gram matrix.
3. **Exponential Kernel Concentration ($\alpha = \pi$):** Off-diagonal variance collapses **5×** (`0.0941 -> 0.0188`), effective rank explodes **13×** (`8.5 -> 109.5`), KTA halves (`0.5484 -> 0.2798`), and Macro-F1 drops to `0.9359` as $K \to I$.

### Ablation 3: Sample Efficiency — Where Does Quantum Help? (`fig5_sample_efficiency.png`)
Evaluating on a fixed 200-sample test set across 3 seeds ($N_{\text{train}} \in \{40, 80, 160, 320, 640\}$):
- **Small-Sample Regime ($N_{\text{train}} \le 320$):** `QKernel SVM` outperforms `Classical RBF-SVM` at **every** small size (`0.8943` vs `0.8874` at $N=40$; `0.9150` vs `0.9065` at $N=80$; `0.9216` vs `0.9199` at $N=160$; `0.9383` vs `0.9250` at $N=320$), and strongly beats gradient-trained `MLP` (`0.7636`) and `VQC` (`0.7586`) at $N=40$.
- **Larger-Data Regime ($N_{\text{train}} = 640$):** **Classical RBF-SVM overtakes QKernel SVM (`0.9566` vs `0.9533`)** in 0.90 s vs. 4.22 s. Thus, fixed quantum feature maps offer useful geometric inductive bias when labeled training data is scarce ($N \le 320$), but classical kernels dominate once moderate data is available.

### Ablation 4: NISQ Depolarizing Noise Stress Test (`fig6_noise_resilience.png`)
Using `default.mixed` ($N_{\text{train}}=120, N_{\text{test}}=60$) with gate depolarizing probability $p \in \{0.0, 0.005, 0.01, 0.02, 0.05\}$:
- **Exact Density-Matrix Decay:** `VQC (50p)` Macro-F1 holds near `0.8830` through $p=0.02$ (`0.8825`) before collapsing to `0.6480` at $p=0.05$. `QKernel SVM` holds `0.8996` through $p=0.02$ before falling to `0.8286` (ROC-AUC `0.2611`, Platt scaling inversion) at $p=0.05$.
- **Crucial NISQ Hardware Caveat:** Although exact noise-averaged density matrices retain SVM separability up to $p=0.02$, off-diagonal kernel variance shrinks **2,300×** (`0.0461 -> 0.00002`). On shot-limited real QPUs ($10^3\text{–}10^4$ shots, statistical noise $\sigma_{\text{shot}} \sim 10^{-2}$), a $2 \times 10^{-5}$ kernel signal would be completely masked by shot noise even at $p=0.01$ (`var = 0.0007`).

> *[Embed Figures 3–6: `fig3_bandwidth_concentration.png`, `fig4_entanglement_ablation.png`, `fig5_sample_efficiency.png`, `fig6_noise_resilience.png`]*

---

## 5. Honest Conclusions, AI Disclosure & Team Contributions (Page 4)

**Honest Verdict:** On 8-feature tabular pulsar data (HTRU2), **classical ML remains the practical winner**—Classical RBF-SVM (`0.9459` F1, 1.47 s) and Logistic Regression (`0.9389` F1, 0.16 s) match or exceed 8-qubit QML at 10–250× lower compute cost. However, QML demonstrates genuine scientific value in two concrete places: (1) **physics-informed `domain_grouped` entanglement** yields +6.1% F1 over product circuits in VQCs and beats a parameter-matched 51-param MLP, and (2) **quantum fidelity kernels act as strong low-data regularizers** for $N \le 320$ when bandwidth $\alpha \in [0.25, 1.0]$ avoids exponential concentration.

**AI Tool Usage Disclosure & Code Credits:**
- In compliance with Q//Horizon 2026 rules, AI coding assistance (Google Antigravity) was used to scaffold the Python package structure (`src/`), implement the $O(N)$ statevector Gram matrix optimization, automate matplotlib figure formatting, and draft report summaries from logged `results/metrics.json` outputs. All experimental choices, physics-informed circuit topologies, leakage verification tests, and scientific interpretations were verified against actual execution logs by the team.
- Reused open-source frameworks: `PennyLane` (Bergholm et al., 2018), `PyTorch`, `scikit-learn`, `ucimlrepo`, `matplotlib`, `seaborn`.

**Team Contributions:**

| Member | Role & Contributions |
| :--- | :--- |
| `[Member 1]` | Dataset curation, HTRU2 physical register alignment, leak-free Regime A/B split & preprocessing |
| `[Member 2]` | 8-qubit quantum circuit design (`domain_grouped` topology, $O(N)$ QKernel, VQC & Re-uploading) |
| `[Member 3]` | Fair classical baselines (tuned LogReg, RBF-SVM, Param-Matched MLP, Random Forest) & CV harness |
| `[Member 4]` | Gold ablations (bandwidth concentration, sample efficiency, `default.mixed` noise), figures, report & slides |
