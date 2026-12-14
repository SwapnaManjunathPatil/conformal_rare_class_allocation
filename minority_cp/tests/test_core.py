import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from rebalance.smote import smote
from scipy.stats import beta
from conformal.core import threshold, min_calibration_size, slack, validate_alpha
from conformal.cross import cross_conformal_inclusion
from allocation.rule import rule_n_cal, reliability_prob

assert min_calibration_size(0.1) == 9 and min_calibration_size(0.05) == 19
assert min_calibration_size(0.3) == 3 and min_calibration_size(0.7) == 1
assert np.isinf(threshold(np.random.rand(8), 0.1))           # 8 points: too few
assert np.isfinite(threshold(np.random.rand(9), 0.1))        # 9 points: just enough
assert np.isinf(threshold([], 0.1))                          # empty calibration set -> +inf
assert abs(slack(19, 0.1)) < 1e-12 and slack(15, 0.1) > 0.03

# Floating-point boundary: n=9, alpha=0.7 -> 10*(1-0.7)=3.0000000000000004 must pick rank k=3 (0-indexed 2)
fp_scores = np.arange(1, 10, dtype=float)
assert threshold(fp_scores, 0.7) == 3.0

# Alpha validation across core & cross-conformal
for bad_alpha in (0.0, 1.0, -0.1, 1.5, np.nan, np.inf, -np.inf, True, "0.1"):
    for fn in (
        lambda a=bad_alpha: validate_alpha(a),
        lambda a=bad_alpha: threshold([0.1, 0.2], a),
        lambda a=bad_alpha: min_calibration_size(a),
        lambda a=bad_alpha: slack(20, a),
        lambda a=bad_alpha: cross_conformal_inclusion(np.array([[0.5]]), [0.2], [0], [0.2], [0], a),
    ):
        try:
            fn()
            raise AssertionError(f"Expected ValueError for alpha={bad_alpha!r}")
        except ValueError:
            pass

# Cross-conformal boundary & empty calibration set checks
P1 = np.array([[0.1, 0.5, 0.9]])  # K=1 equivalence with split conformal
sr1 = np.linspace(0.05, 0.95, 19)
sc1 = np.linspace(0.05, 0.95, 19)
fr1, fc1 = np.zeros(19, dtype=int), np.zeros(19, dtype=int)
in_r, in_c = cross_conformal_inclusion(P1, sr1, fr1, sc1, fc1, 0.1)
assert np.array_equal(in_r, (1.0 - P1[0]) <= threshold(sr1, 0.1))
assert np.array_equal(in_c, P1[0] <= threshold(sc1, 0.1))

# Empty calibration arrays in cross_conformal_inclusion -> all-True inclusion
in_r_empty, in_c_empty = cross_conformal_inclusion(P1, [], np.empty(0, dtype=int), [], np.empty(0, dtype=int), 0.1)
assert in_r_empty.all() and in_c_empty.all()

# Allocation rule checks: corrected from buggy 19 (rel=0.8015 < 0.90) to 15 (rel=0.9126 >= 0.90)
assert rule_n_cal(0) is None and rule_n_cal(15) is None
assert rule_n_cal(16) == 15 and rule_n_cal(30) == 15 and rule_n_cal(60) == 15 and rule_n_cal(120) == 15
assert reliability_prob(19, 0.1, 0.05) < 0.90
assert reliability_prob(15, 0.1, 0.05) >= 0.90

# Verify reliability, never-all-to-cal, and independent Beta CDF across parameter grid
for alpha in (0.05, 0.1, 0.15, 0.2):
    for delta in (0.02, 0.05, 0.08):
        if delta >= 1.0 - alpha:
            continue
        for eta in (0.05, 0.10, 0.20):
            for m in (5, 10, 16, 25, 40, 80, 150):
                n = rule_n_cal(m, alpha=alpha, delta=delta, eta=eta)
                if n is not None:
                    assert min_calibration_size(alpha) <= n < m, (m, n, alpha)
                    k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-12))
                    l = (n + 1) - k
                    indep_rel = 1.0 - beta.cdf(1.0 - alpha - delta, k, l)
                    assert indep_rel >= 1.0 - eta, (m, n, alpha, delta, eta, indep_rel)

# Invalid parameter validation
for bad_call in (
    lambda: rule_n_cal(-1),
    lambda: rule_n_cal(60.5),
    lambda: rule_n_cal(True),
    lambda: rule_n_cal(60, alpha=0.0),
    lambda: rule_n_cal(60, alpha=1.0),
    lambda: rule_n_cal(60, delta=-0.01),
    lambda: rule_n_cal(60, alpha=0.1, delta=0.9),
    lambda: rule_n_cal(60, eta=0.0),
    lambda: rule_n_cal(60, eta=1.0),
):
    try:
        bad_call()
        raise AssertionError("Expected ValueError for invalid parameters")
    except ValueError:
        pass

rng = np.random.default_rng(0)                               # coverage ~ 1 - alpha on average
cov = [(rng.random(5000) <= threshold(rng.random(30), 0.1)).mean() for _ in range(500)]
assert 0.89 < np.mean(cov) < 0.93, np.mean(cov)

# --- SMOTE validation & categorical-safety tests ---
num_seeds = np.array([
    [0.0, 1.0, 2.0],
    [1.0, 2.0, 3.0],
    [2.0, 3.0, 4.0],
    [3.0, 4.0, 5.0],
])
s1 = smote(num_seeds, 10, np.random.default_rng(7), k=2)
s2 = smote(num_seeds, 10, np.random.default_rng(7), k=2)
assert s1.shape == (10, 3) and np.all(np.isfinite(s1)) and np.array_equal(s1, s2)
assert np.all(s1 >= num_seeds.min(axis=0)) and np.all(s1 <= num_seeds.max(axis=0))

# Fewer than 3 seeds and n_new == 0
for small in (np.empty((0, 3)), num_seeds[:1], num_seeds[:2]):
    out_small = smote(small, 5, np.random.default_rng(0))
    assert out_small.shape == (0, 3)
assert smote(num_seeds, 0, np.random.default_rng(0)).shape == (0, 3)

# Mixed numerical + ungrouped categorical feature validity
mixed_cat = np.array([
    [0.1, 10.0, 0.0],
    [0.2, 11.0, 1.0],
    [0.3, 12.0, 0.0],
    [0.4, 13.0, 2.0],
    [0.5, 14.0, 1.0],
])
with warnings.catch_warnings(record=True) as w_cat:
    warnings.simplefilter("always")
    s_cat = smote(mixed_cat, 12, np.random.default_rng(3), k=2, categorical_cols=[2])
    assert any("without one-hot group structure" in str(w.message) for w in w_cat)
assert s_cat.shape == (12, 3)
assert np.all(np.isin(s_cat[:, 2], [0.0, 1.0, 2.0]))
assert np.all(s_cat[:, :2] >= mixed_cat[:, :2].min(axis=0)) and np.all(s_cat[:, :2] <= mixed_cat[:, :2].max(axis=0))

# One-hot group validity (binary values and group row sums == 1)
mixed_oh = np.array([
    [1.0, 0.0, 1.0, 0.0, 0.0],
    [1.5, 1.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 1.0],
    [2.5, 1.0, 1.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 1.0, 0.0],
])
oh_groups = [[2, 3, 4]]
s_oh = smote(mixed_oh, 15, np.random.default_rng(5), k=2, categorical_cols=[1], onehot_groups=oh_groups)
assert s_oh.shape == (15, 5)
assert np.all(np.isin(s_oh[:, 1], [0.0, 1.0]))
assert np.all(np.isin(s_oh[:, [2, 3, 4]], [0.0, 1.0]))
assert np.allclose(s_oh[:, [2, 3, 4]].sum(axis=1), 1.0)

# Skip mode warning and empty output
with warnings.catch_warnings(record=True) as w_skip:
    warnings.simplefilter("always")
    s_skip = smote(mixed_oh, 10, np.random.default_rng(5), onehot_groups=oh_groups, on_categorical="skip")
    assert s_skip.shape == (0, 5)
    assert any("Skipping ordinary SMOTE" in str(w.message) for w in w_skip)

# All-categorical warning and empty output
all_cat = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 1.0, 0.0],
])
with warnings.catch_warnings(record=True) as w_allcat:
    warnings.simplefilter("always")
    s_allcat = smote(all_cat, 8, np.random.default_rng(1), onehot_groups=[[0, 1], [2, 3]])
    assert s_allcat.shape == (0, 4)
    assert any("All features are categorical/one-hot" in str(w.message) for w in w_allcat)

# Invalid SMOTE inputs
bad_smote_calls = [
    lambda: smote([1.0, 2.0, 3.0], 5, np.random.default_rng(0)),                                  # 1D seeds
    lambda: smote(np.zeros((3, 2, 2)), 5, np.random.default_rng(0)),                              # 3D seeds
    lambda: smote(np.empty((4, 0)), 5, np.random.default_rng(0)),                                 # 0 features
    lambda: smote(np.array([[True, False], [False, True], [True, True]]), 5, np.random.default_rng(0)),  # bool seeds
    lambda: smote(np.array([["a", "b"], ["c", "d"], ["e", "f"]]), 5, np.random.default_rng(0)),   # string seeds
    lambda: smote(np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 3.0]]), 5, np.random.default_rng(0)),# NaN seeds
    lambda: smote(np.array([[0.0, np.inf], [1.0, 2.0], [2.0, 3.0]]), 5, np.random.default_rng(0)),# inf seeds
    lambda: smote(num_seeds, -1, np.random.default_rng(0)),                                       # negative n_new
    lambda: smote(num_seeds, True, np.random.default_rng(0)),                                     # bool n_new
    lambda: smote(num_seeds, 2.5, np.random.default_rng(0)),                                      # float n_new
    lambda: smote(num_seeds, 5, np.random.default_rng(0), k=0),                                   # k <= 0
    lambda: smote(num_seeds, 5, np.random.default_rng(0), k=-2),                                  # negative k
    lambda: smote(num_seeds, 5, np.random.default_rng(0), k=True),                                # bool k
    lambda: smote(num_seeds, 5, np.random.default_rng(0), k=1.5),                                 # float k
    lambda: smote(num_seeds, 5, np.random.default_rng(0), categorical_cols=[-1]),                 # out-of-range
    lambda: smote(num_seeds, 5, np.random.default_rng(0), categorical_cols=[3]),                  # out-of-range
    lambda: smote(num_seeds, 5, np.random.default_rng(0), categorical_cols=[1, 1]),               # duplicate
    lambda: smote(num_seeds, 5, np.random.default_rng(0), categorical_cols=[True, False]),        # wrong bool mask len
    lambda: smote(num_seeds, 5, np.random.default_rng(0), onehot_groups=[[]]),                    # empty group
    lambda: smote(num_seeds, 5, np.random.default_rng(0), onehot_groups=[[0, 3]]),                # group out-of-range
    lambda: smote(num_seeds, 5, np.random.default_rng(0), onehot_groups=[[0, 0]]),                # duplicate in group
    lambda: smote(num_seeds, 5, np.random.default_rng(0), onehot_groups=[[0, 1], [1, 2]]),        # overlapping groups
    lambda: smote(num_seeds, 5, np.random.default_rng(0), on_categorical="invalid"),              # invalid mode
]
for fn in bad_smote_calls:
    try:
        fn()
        raise AssertionError("Expected ValueError for invalid SMOTE input")
    except ValueError:
        pass


print("all tests passed")
