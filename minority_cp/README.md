# Who Gets the Minority Samples?

**JAM-CAL**: Joint Allocation of Training, Rebalancing, and Conformal Calibration Budgets under Class Imbalance.

## Problem Statement & Research Objectives

Under severe class imbalance, finite-sample Mondrian (class-conditional) split conformal prediction requires dedicated real minority samples in the calibration set to construct a valid rare-class threshold. However, classifier training and SMOTE oversampling also compete for the same limited pool of real minority examples. Misallocating samples or leaking calibration/test observations into preprocessing, SMOTE, or training breaks validity or inflates prediction-set sizes.

This project investigates five core research questions plus real-dataset benchmarks:

| Question / Study | Script | Output CSV | Figure |
|---|---|---|---|
| RQ1: Minimum calibration size | `experiments/exp_min_size.py` | `results/min_size.csv` | `fig1_min_size.png` |
| RQ2: When does rebalancing help? | `experiments/exp_regime_map.py` | `results/regime_map.csv` | `fig2_regime_map.png` |
| RQ3: Leakage & the safe protocol | `experiments/exp_leakage.py` | `results/leakage.csv` | `fig3_leakage.png` |
| RQ4: Allocation rule vs. baselines | `experiments/exp_allocation_rule.py` | `results/rule_vs_baselines.csv` | `fig4_rule_vs_baselines.png` |
| RQ5: Cross-conformal reuse at small `m` | `experiments/exp_cross_conformal.py` | `results/cross_conformal.csv` | `fig5_small_m.png` |
| Real-dataset CP comparison | `experiments/exp_real_datasets.py` | `results/real_datasets.csv` | `fig6_real_datasets.png` |
| Real-dataset regime map & tie check | `experiments/exp_real_regime.py` | `results/real_regime.csv`, `tie_check.csv` | `fig7_real_regime_map.png`, `fig8_real_regime_ties_broken.png` |
| Real-dataset allocation (methods A–E) | `experiments/exp_real_allocation.py` | `results/real_allocation.csv` | `fig9_real_allocation.png` |

## Technical Methodology

### 1. Leakage-Safe Data & Preprocessing Protocol
Every experiment and the `RareClassConformal` API follow this strict pipeline:
1. Split the original real minority samples into disjoint **test**, **calibration**, and **training** sets *before* any preprocessing or synthetic data generation.
2. Fit imputers, scalers, and categorical encoders (`LeakageSafePreprocessor`) **only on training observations** (`train_com` + `train_rare`), then transform calibration and test sets with the fitted preprocessor.
3. Generate SMOTE synthetic minority samples **only from real minority training observations** (`train_rare`). For mixed numerical and categorical/one-hot data, `rebalance/smote.py` never applies blind linear interpolation to one-hot columns (using SMOTENC-style neighbor sampling on categorical/one-hot blocks when `on_categorical="safe"`, or skipping SMOTE with a warning when `on_categorical="skip"`).
4. Never include synthetic samples or training observations in the conformal calibration set.
5. Never use the test set for model training, preprocessing, hyperparameter tuning, or allocation decisions.

### 2. Conformal Prediction Methods
- **Mondrian (class-conditional) split CP** (`conformal/core.py`): Computes separate finite-sample quantile thresholds `threshold(scores, alpha)` at rank `k = ceil((n + 1)(1 - alpha))` for the rare class (`s = 1 - P(rare | x)`) and common class (`s = P(rare | x)`), returning `+inf` when `n == 0` or `k > n`. Under exchangeability within each class, this carries the standard split-conformal finite-sample class-conditional guarantee.
- **Marginal split CP**: Uses a single pooled threshold across both classes (demonstrated to under-cover the minority class under imbalance).
- **Experimental cross-conformal (CV+)** (`conformal/cross.py`): Evaluates out-of-fold p-values `(1 + #cal >= test) / (n + 1) > alpha` for small `m`. Note: cross-conformal carries only a weaker worst-case marginal guarantee (roughly `1 - 2*alpha`, Barber et al., 2021) and does **not** have a proven finite-sample class-conditional guarantee here.

### 3. Allocation Rule (`allocation/rule.py`)
Given a rare training+calibration budget `m`, miscoverage `alpha`, tolerance `delta`, and failure risk `eta` (all validated: `0 < alpha < 1`, `0 <= delta < 1 - alpha`, `0 < eta < 1`):
1. For candidate calibration sizes `n` in `[min_calibration_size(alpha), m - 1]` (never allocating all `m` samples to calibration), check the Beta-model reliability criterion `P(Beta(k, n + 1 - k) >= 1 - alpha - delta) >= 1 - eta`, where `k = ceil((n + 1)(1 - alpha))` (exact for continuous exchangeable scores, conservative under ties).
2. Find the smallest feasible `n0`, then filter the local period `[n0, min(n0 + ceil(1 / alpha), m))` so **every** considered candidate satisfies the reliability criterion.
3. Select the feasible candidate minimizing conformal quantile slack `k / (n + 1) - (1 - alpha)`, breaking ties by smallest `n`.
4. Return `None` when no feasible allocation exists.

### 4. Allocation Strategies Compared (Methods A–E)
- **A**: Uniform 50/50 split (`n_cal = round(0.5 * m)`, `lambda = 0`)
- **B**: Conventional 80/20 split (`n_cal = round(0.2 * m)`, `lambda = 0`)
- **C**: Proposed rule-based allocation (`n_cal = rule_n_cal(m, alpha, delta, eta)`, `lambda = 0`)
- **D**: Proposed rule-based allocation with SMOTE rebalancing (`n_cal = rule_n_cal(...)`, `lambda = 300`)
- **E**: Uniform 50/50 split with SMOTE rebalancing (`n_cal = round(0.5 * m)`, `lambda = 300`)

## Classifiers, Datasets & Experimental Design

- **Classifiers**: `RandomForestClassifier(n_estimators=50, min_samples_leaf=3)` and `LogisticRegression(max_iter=1000)`.
- **Datasets**:
  - Synthetic benchmark (`make_classification`, `60,000` rows, 2% minority).
  - Offline semi-natural real datasets: `digits9` (`1,667` rows, `50` minority) and `cancer_imb` (`397` rows, `40` minority).
  - Local CSV datasets (when present in `minority_cp/data/`, `data/`, or `MINORITY_CP_DATA_DIR`): `creditcard_local` (`creditcard.csv`) and `IEEE-CIS` (`train_transaction.csv` + optional `train_identity.csv`). Missing local datasets are skipped cleanly without fabricating results.
  - Optional OpenML / `imbalanced-learn` datasets (`mammography`, `ozone-level-8hr`, `pc1`, etc.) when network / `imbalanced-learn` is available.
- **Experimental design**: Quick mode runs `3` repetitions and saves separate `*_quick.csv` files (`rule_vs_baselines_quick.csv`, `real_datasets_quick.csv`, `real_allocation_quick.csv`); full mode runs `30` repetitions (`60` for `exp_leakage`, `3000` for `exp_min_size`) using identical paired splits and fixed seeds (`1000 + r`, `2000 + r`) across methods. Real-dataset scripts use dataset-wise upsert so running one dataset preserves previously saved rows for other datasets.

## Evaluation Metrics

- **Rare-class coverage** (`rare_cov`, mean and sample SD `cov_sd`) and **common-class coverage** (`common_cov`).
- **Worst observed rare-class coverage** (`worst_cov`): empirical minimum observed across repetitions (explicitly distinct from a statistical lower confidence bound and from formal theoretical guarantees).
- **Balanced prediction-set size** (`set_size`, average of rare-test and common-test mean set sizes) and **overall prediction-set size** (`overall_set_size`, unweighted mean across all test samples).
- **Paired 95% confidence interval** (`ci95`) for set-size differences across identical splits using Student-t critical values (`df = reps - 1`).
- **Budget counts**: `n_cal`, `n_train_rare`, and `n_synthetic`.

## Installation & Execution

```bash
cd minority_cp
pip install -r requirements.txt

# Unit & boundary tests
python tests/test_core.py
python tests/test_advisor.py

# Quick smoke tests (writes *_quick.csv for allocation/real experiments)
python run_all.py --quick

# Individual experiments (add --quick for 3-rep smoke runs)
python -m experiments.exp_min_size
python -m experiments.exp_regime_map
python -m experiments.exp_leakage
python -m experiments.exp_allocation_rule
python -m experiments.exp_cross_conformal
python -m experiments.exp_real_datasets digits9 cancer_imb
python -m experiments.exp_real_allocation digits9 cancer_imb
python -m experiments.exp_real_regime

# Reproduce figures from available CSVs
python -m analysis.make_figures          # full figures
python -m analysis.make_figures --quick  # quick figures from *_quick.csv
```

## Advisor & User-Facing API

```bash
python advise.py --m 60 --alpha 0.1
python examples/use_on_your_data.py
```

```python
from allocation.advisor import recommend
from allocation.api import RareClassConformal

print(recommend(m=60, alpha=0.1))
cp = RareClassConformal(alpha=0.1).fit(X_train, y_train)  # y: 1 = rare class
sets = cp.predict_sets(X_new)                            # (n, 2) booleans: [common, rare]
```

## Known Limitations & Future Work

- The Xie et al. (2025) frequency-based splitting baseline and RC3P are not implemented.
- Cross-conformal prediction does not have a proven class-conditional finite-sample guarantee here (only the weaker marginal CV+ guarantee ~`1 - 2*alpha`).
- `creditcard_local` and `IEEE-CIS` require external local CSV files and are skipped when not present on disk.
- The `recommend()` advisor thresholds (`CROSS_MAX_M = 50`, `CROSS_MIN_M = 15`, rule validation at `m = 30–120`, `alpha = 0.1`) are empirically calibrated on the benchmark datasets studied here and emit warnings outside that range.
