# Q//Horizon 2026: 8-Qubit Quantum Machine Learning for Radio Pulsar vs. RFI Classification (HTRU2)

Submission for the **Q//Horizon 2026 Quantum Computing Competition** (The American University in Cairo & Afretec Network).

## Research Question

> *Can an 8-qubit quantum machine learning classifier learn to separate real radio pulsars from Radio Frequency Interference (RFI) on the HTRU2 dataset—and when is it worth it compared to fair classical baselines?*

---

## Key Design Highlights

1. **Exact 8-Qubit Physics-Informed Mapping (Zero PCA Distortion):**
   HTRU2 has 8 continuous astrophysical summary features that split naturally into two 4-feature physical registers:
   - **Qubits 0–3 (Integrated Pulse Profile):** Mean, Std Dev, Excess Kurtosis, Skewness
   - **Qubits 4–7 (DM-SNR Curve):** Mean, Std Dev, Excess Kurtosis, Skewness
2. **Two Strictly Leak-Free Evaluation Regimes:**
   - **Regime A (Balanced 5-Fold Stratified CV):** 1,000 samples (500 Pulsars, 500 RFI, `seed=42`) ensuring identical folds and isolating circuit behavior from class-imbalance artifacts.
   - **Regime B (Untouched Sky-Survey Holdout):** 2,000 naturally imbalanced samples (~9.2% pulsars, zero overlap with Regime A) held out prior to any training.
   - **Fold-Safe Preprocessing:** `StandardScaler -> clip[-3, 3] -> MinMaxScaler(0, 1)` fitted strictly inside each training fold.
3. **Fair Classical & Quantum Suite:**
   - **Classical:** Logistic Regression (L2, tuned `C`), Classical RBF-SVM (grid-searched `C`, `gamma`), Parameter-Matched PyTorch MLP (`51` trainable params matching the `50`-param 8-qubit VQC), and Random Forest (`200` trees, tuned `max_depth`).
   - **Quantum (8 Qubits):** Quantum Kernel SVM (`IQP-ZZ` & `Angle` feature maps via $O(N)$ statevector evaluation $K_{ij} = |\langle \psi(x_i) | \psi(x_j) \rangle|^2$), Variational Quantum Classifier (VQC, `50` params), and Data Re-uploading VQC (`50` params).
4. **Four Gold-Tier Ablations:**
   1. **Entanglement Topology:** `none` vs. `linear` vs. physics-informed `domain_grouped` vs. `full` across both QKernel SVM and VQC.
   2. **Encoding Bandwidth ($\alpha$) & Kernel Concentration:** $\alpha \in \{0.1, 0.25, 0.5, 1.0, 1.5, \pi\}$ with off-diagonal kernel variance, spectral effective rank, and centered Kernel-Target Alignment (KTA).
   3. **Sample Efficiency Curve:** $N_{\text{train}} \in \{40, 80, 160, 320, 640\}$ across 3 seeds.
   4. **NISQ Depolarizing Noise Stress Test:** `default.mixed` density-matrix evaluation across gate error rates $p \in \{0.0, 0.005, 0.01, 0.02, 0.05\}$.

---

## Repository Structure

```text
qhorizon-2026-htru2/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py              # HTRU2 fetch, leak-free preprocessing, Regime A & B splits
│   ├── classical_models.py  # LogReg, RBF-SVM, Parameter-Matched MLP, Random Forest
│   ├── quantum_circuits.py  # 8-qubit topologies, QKernel, VQC, Data Re-uploading, noise
│   ├── experiments.py       # Main benchmark + all 4 Gold ablations -> results/
│   └── plotting.py          # 300-DPI publication figures -> results/figures/
├── tests/
│   └── test_verification.py # Statevector kernel equivalence (<1e-10) & zero-leakage tests
├── notebooks/
│   └── QHorizon_2026_HTRU2_Pulsar.ipynb
├── data/
│   └── htru2_cached.csv     # Cached HTRU2 CSV for instant offline reproducibility
├── results/
│   ├── metrics.json
│   ├── tables/
│   └── figures/
└── report/
    ├── report_content.md
    └── slides_outline.md
```

---

## Quickstart & Reproducibility

```bash
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Run verification unit tests (<2s; statevector kernel equivalence & zero leakage)
python -m pytest tests/test_verification.py -v

# 3. Run full benchmark + all 4 Gold ablations (~45 min full suite; writes results/metrics.json & results/tables/)
python src/experiments.py

# 4. Generate all 6 publication-ready 300-DPI PNG figures (<10s)
python src/plotting.py

# 5. Execute the showcase notebook end-to-end (~25s live Fold-0 demo + logged tables/figures)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/QHorizon_2026_HTRU2_Pulsar.ipynb
```
*Note: `data/htru2_cached.csv` is bundled so all runs reproduce identically offline; if removed, `src/data.py` fetches HTRU2 automatically via `ucimlrepo` (or direct UCI zip fallback).*

---

## Summary of Logged Results

| Model | Params | Regime A: Macro-F1 (5-Fold CV) | Regime A: ROC-AUC | Regime B: Macro-F1 | Regime B: Pulsar F1 | Regime B: PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 9 | `0.9389 ± 0.0226` | `0.9728 ± 0.0164` | `0.9103` | `0.8384` | **`0.9221`** |
| Classical RBF-SVM | ~130 | **`0.9459 ± 0.0229`** | `0.9749 ± 0.0149` | `0.9075` | `0.8333` | `0.9154` |
| Param-Matched MLP | 51 | `0.9309 ± 0.0214` | `0.9680 ± 0.0151` | `0.8958` | `0.8128` | `0.9118` |
| Random Forest (200 trees) | ~12,183 | `0.9379 ± 0.0206` | **`0.9757 ± 0.0119`** | `0.8958` | `0.8128` | `0.9072` |
| QKernel SVM (IQP-ZZ, Domain) | ~137 | `0.9439 ± 0.0231` | `0.9745 ± 0.0146` | **`0.9144`** | **`0.8454`** | `0.8996` |
| VQC (`domain_grouped`) | 50 | `0.9339 ± 0.0208` | `0.9668 ± 0.0143` | `0.9038` | `0.8265` | `0.9178` |
| Re-uploading VQC (`domain_grouped`) | 50 | `0.9339 ± 0.0217` | `0.9662 ± 0.0161` | `0.8589` | `0.7483` | `0.8762` |

*Notes: `Params` reports dual support-vector coefficients + intercept for SVMs, tree node counts for Random Forest, and trainable weights for Logistic Regression / MLP / VQCs. Quantum kernels evaluate statevectors on `lightning.qubit` (fallback `default.qubit`), while batched VQCs use `default.qubit` PyTorch `backprop` for exact, vectorized gradient evaluation.*

---

## AI Tool Usage Disclosure

In accordance with Q//Horizon 2026 competition rules, AI tools were used as follows: **Gemini** supported experimental protocol design, hyperparameter/leakage auditing, and scientific interpretation, while **Google Antigravity** assisted with Python module scaffolding, experiment execution automation, and publication-figure formatting. All code, unit tests, and numerical claims were verified directly against `results/metrics.json` and `results/tables/`.

---

## Dataset & Literature Citations

- **Dataset:** HTRU2, UCI Machine Learning Repository (ID 372).
  R. J. Lyon, B. W. Stappers, S. Cooper, J. M. Brooke, J. D. Knowles, *"Fifty Years of Pulsar Candidate Selection: From simple filters to a new principled real-time classification approach"*, *Monthly Notices of the Royal Astronomical Society (MNRAS)*, 459(1), 1104–1123, 2016.
- **Quantum Software:** Bergholm et al., *PennyLane: Automatic differentiation of hybrid quantum-classical computations*, 2018.
