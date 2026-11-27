# Q//Horizon 2026 — 5-Minute Presentation Script & Slide Outline

**Format:** 7 crisp slides | **Target Time:** 4:45–5:00 minutes + 3 min Q&A  
**Judging Alignment (15 pts):** Problem & Approach (4), Results & Takeaways (4), Clarity & Timing (3), Questions (4)

---

### Slide 1 — Title & Research Question (0:00 – 0:30, ~30s)
- **Visual:** Clean title banner + 1-line pulsar vs. RFI radio signal graphic + team names.
- **On-Slide Text:**
  - *Can an 8-Qubit Quantum Classifier Separate Real Radio Pulsars from RFI—and When Is It Worth It?*
  - HTRU2 Survey (17,898 candidates, 9.16% pulsars) | Strictly 8 qubits | Fair Classical vs. Quantum Benchmark
- **Speaker Script:**  
  "Radio telescopes record thousands of candidate signals every hour, but over 90% are terrestrial interference rather than real neutron stars. We asked a concrete, honest question on the HTRU2 pulsar dataset: can an 8-qubit quantum classifier separate pulsars from RFI, and—more importantly—when is it actually worth it over fair classical baselines?"

---

### Slide 2 — Physics-Informed 8-Qubit Design & Leak-Free Protocol (0:30 – 1:15, ~45s)
- **Visual:** `results/figures/fig1_circuit_and_topology.png` (highlighting Pulse Profile `q0–q3` vs. DM-SNR `q4–q7` and `domain_grouped` bridges).
- **On-Slide Text:**
  - Exact 1-to-1 mapping (0 PCA distortion): Profile `(q0–q3)` & DM-SNR `(q4–q7)`
  - `domain_grouped` entanglement: 2 intra-curve rings + 4 cross-moment bridges (12 CNOTs/layer)
  - **Regime A:** 1,000 balanced 5-fold CV | **Regime B:** 2,000 untouched sky-survey holdout (9.15% pulsars)
  - Fold-only scaling (`StandardScaler -> clip[-3,3] -> MinMax(0,1)`)
- **Speaker Script:**  
  "Because HTRU2 has exactly 8 physical features—mean, standard deviation, kurtosis, and skewness of both the Pulse Profile and DM-SNR curves—we map one feature directly per qubit with zero PCA distortion. To test whether circuit physics matters, we designed a dual-register `domain_grouped` topology that links moments within each curve and bridges matching moments across curves. To keep comparisons completely fair, we isolated a 2,000-sample imbalanced sky-survey holdout before running 5-fold CV on a balanced 1,000-sample benchmark, fitting all scalers strictly inside training folds."

---

### Slide 3 — Main Benchmark: Classical vs. 8-Qubit Quantum (1:15 – 2:00, ~45s)
- **Visual:** `results/figures/fig2_model_benchmark.png` + compact 4-row highlight table.
- **On-Slide Text:**
  - **Regime A (Balanced CV):** RBF-SVM `0.946` F1 (1.5s) vs. QKernel SVM `0.944` F1 (15.9s)
  - **Parameter-Matched Duel:** 8-qubit VQC (`50p`) **`0.934`** beats PyTorch MLP (`51p`) `0.931`
  - **Regime B (9.2% Pulsars):** QKernel SVM **`0.914`** Macro-F1 / **`0.845`** Pulsar F1; VQC PR-AUC `0.918`
- **Speaker Script:**  
  "Here is the honest headline result. On balanced 5-fold CV, Classical RBF-SVM takes first place at 0.946 Macro-F1 in 1.5 seconds, while our 8-qubit Quantum Kernel SVM essentially ties it at 0.944. When we match neural capacity to 50 parameters, our 8-qubit VQC slightly edges out a 51-parameter MLP on both balanced CV and the untouched imbalanced sky-survey holdout—and QKernel SVM leads Regime B Pulsar F1 at 0.845. So quantum models clearly learn real astrophysical structure, even if classical SVMs are far faster."

---

### Slide 4 — Gold Ablation 1: Does Entanglement Help? (2:00 – 2:45, ~45s)
- **Visual:** `results/figures/fig4_entanglement_ablation.png`.
- **On-Slide Text:**
  - **VQC (50p):** `none` `0.873` $\rightarrow$ `linear` `0.901` $\rightarrow$ **`domain_grouped` `0.934`** $\rightarrow$ `full` `0.918`
  - **QKernel SVM:** `none` `0.947` $\ge$ `domain_grouped` `0.944` $\ge$ `full` `0.943`
- **Speaker Script:**  
  "Next we asked: does entanglement actually help? On the VQC, the answer is a dramatic yes—removing entanglement drops Macro-F1 by 6.1 points to 0.873 because a single-qubit Z0 readout cannot see features on qubits 1 through 7. Crucially, our 12-pair `domain_grouped` layout beats both a 7-pair linear chain and a 28-pair all-to-all circuit by avoiding gradient dilution. Conversely, on the Quantum Kernel SVM, a simple product kernel slightly outperforms entangled ZZ maps, showing that HTRU2's margins are already smooth in low-order coordinates."

---

### Slide 5 — Gold Ablation 2: Bandwidth & Kernel Concentration (2:45 – 3:30, ~45s)
- **Visual:** `results/figures/fig3_bandwidth_concentration.png` (highlight Panels B, C, D, E).
- **On-Slide Text:**
  - $\alpha = 0.10$: Under-scaled ($K \approx \mathbf{1}\mathbf{1}^\top$, Var $= 0.0001$, F1 $= 0.932$)
  - $\alpha \in [0.25, 1.00]$: **Sweet spot** (F1 **`0.945`**, peak KTA `0.552`, clear block structure)
  - $\alpha = \pi$: **Kernel concentration** ($K \to I$, EffRank `8.5 -> 109.5`, KTA halves to `0.280`)
- **Speaker Script:**  
  "Why does feature scaling matter so much in quantum kernels? Sweeping the bandwidth alpha from 0.1 to pi reveals three regimes. At 0.1, states cluster together and the Gram matrix is nearly flat. Between 0.25 and 1.0, we see clean Pulsar/RFI block structure and peak accuracy. At pi, however, multi-qubit ZZ phases interfere destructively in 256-dimensional Hilbert space: kernel variance drops 5x, effective rank explodes from 8.5 to 110, and alignment collapses toward the identity matrix."

---

### Slide 6 — Gold Ablations 3 & 4: Sample Efficiency & NISQ Noise (3:30 – 4:25, ~55s)
- **Visual:** Side-by-side `results/figures/fig5_sample_efficiency.png` and `results/figures/fig6_noise_resilience.png`.
- **On-Slide Text:**
  - **Small Data ($N \le 320$):** QKernel SVM beats RBF-SVM at $N=40$ (`0.894` vs `0.887`) through $N=320$ (`0.938` vs `0.925`); RBF-SVM overtakes at $N=640$ (`0.957` vs `0.953`).
  - **NISQ Noise (`default.mixed`):** At $p=2\%$, QKernel variance shrinks **2,300×** (`0.046 -> 0.00002`); at $p=5\%$, VQC drops from `0.883` to `0.648`.
- **Speaker Script:**  
  "Finally, when is quantum worth it, and what happens on noisy hardware? On small training sets from 40 to 320 samples, Quantum Kernel SVM consistently outperforms Classical RBF-SVM and far beats gradient-trained MLPs and VQCs—before RBF-SVM overtakes at 640 samples. Under depolarizing noise, exact density-matrix simulations hold up to 2% gate error, but kernel variance collapses 2,300-fold—meaning finite-shot sampling noise on real NISQ hardware would wash out the kernel long before 5% error."

---

### Slide 7 — Honest Verdict & Takeaways (4:25 – 5:00, ~35s)
- **Visual:** Clean 3-column decision card (*Use Classical When...*, *Quantum Shines When...*, *Open Frontier*).
- **On-Slide Text:**
  1. **Classical wins for production HTRU2:** RBF-SVM (`0.946` F1) in 1.5s vs. 15–43s simulated QML.
  2. **Physics-informed circuits matter:** `domain_grouped` boosts VQC +6.1% and beats a 51p MLP.
  3. **Sweet spot:** Small-data kernels ($N \le 320$) with tuned bandwidth ($\alpha \approx 0.25\text{–}0.50$) and error mitigation for real QPUs.
- **Speaker Script:**  
  "To conclude: for large-scale tabular pulsar surveys today, classical SVMs and logistic regression are faster and just as accurate. But 8-qubit quantum models provide a real inductive bias in low-data regimes, domain-informed entanglement measurably beats generic circuits, and avoiding kernel concentration and shot-noise collapse is the key engineering bottleneck for real hardware. Thank you—we welcome your questions."

---

## Prepared Q&A Backup Notes (3-Minute Defense)
1. *"Why didn't you test 10 qubits with PCA or extra engineered features?"*  
   HTRU2 naturally has 8 physical moments; keeping 8 qubits preserves exact 1-to-1 physical interpretability (`Profile` vs `DM-SNR`) with zero PCA information loss while staying safely under the 10-qubit cap.
2. *"How do you know your statevector kernel speedup is mathematically exact?"*  
   Our pytest suite verifies `max |K_statevector - K_compute_uncompute| < 1e-10` across all feature maps and topologies (`tests/test_verification.py`).
3. *"Why did Re-uploading VQC drop to 0.748 Pulsar F1 on Regime B despite 0.971 ROC-AUC?"*  
   Because Regime A is 50/50 balanced while Regime B is 9.15% pulsars; ranking (ROC-AUC 0.971) stayed high, but the uncalibrated `0.50` logit threshold over-predicted pulsars under prior shift—solvable via Bayes prior threshold adjustment.
4. *"How did you prevent data leakage?"*  
   Regime B (2,000 samples) was split out first and verified disjoint (`set(idx_a).isdisjoint(idx_b)`), and `HTRU2Preprocessor` fits strictly inside each training fold.
