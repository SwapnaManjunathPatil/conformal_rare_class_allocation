"""Cross-conformal reuse for the rare class (Step 8).

Theoretical note:
  This implementation uses pooled fold-specific calibration scores.
  It is an experimental cross-conformal procedure and should not be
  assumed to inherit the standard split-conformal finite-sample
  class-conditional guarantee. Any marginal coverage guarantee requires
  a separate theoretical justification for this exact procedure.
"""
import numpy as np
from conformal.core import validate_alpha


def _validate_cal_fold(scores, folds, n_folds, name):
    s = np.asarray(scores, dtype=float)
    f = np.asarray(folds, dtype=int)
    if s.ndim != 1 or f.ndim != 1 or len(s) != len(f):
        raise ValueError(f"{name} scores and folds must be 1D arrays of equal length.")
    if len(s) > 0:
        if np.isnan(s).any():
            raise ValueError(f"{name} calibration scores must not contain NaN.")
        if np.any(f < 0) or np.any(f >= n_folds):
            raise ValueError(f"{name} fold indices must be in [0, {n_folds - 1}].")
    return s, f


def cross_conformal_inclusion(P, s_rare, f_rare, s_com, f_com, alpha):
    """Decide, for every test point, whether each label is in its prediction set.

    P[k, j]   : P(rare | x_j) from the model of fold k (never trained on fold k)
    s_rare[i] : score 1 - P(rare | x_i) of rare calibration point i, from its own fold's model
    s_com[i]  : score P(rare | x_i) of common calibration point i, from its own fold's model
    f_*       : fold index of each calibration point
    A label is kept when its p-value (1 + #calibration scores >= test score) / (n + 1) > alpha.
    Empty calibration sets yield all-True inclusion (matching a +inf split threshold).
    """
    a = validate_alpha(alpha)
    P_arr = np.asarray(P, dtype=float)
    if P_arr.ndim != 2 or P_arr.shape[0] < 1:
        raise ValueError(f"P must be a 2D array with at least 1 fold, got shape {P_arr.shape}.")
    if np.isnan(P_arr).any():
        raise ValueError("P must not contain NaN values.")

    n_folds, n_test = P_arr.shape
    sr, fr = _validate_cal_fold(s_rare, f_rare, n_folds, "rare")
    sc, fc = _validate_cal_fold(s_com, f_com, n_folds, "common")

    if len(sr) == 0:
        in_rare = np.ones(n_test, dtype=bool)
    else:
        p_rare = (1 + (sr[:, None] >= (1.0 - P_arr[fr])).sum(0)) / (len(sr) + 1)
        in_rare = p_rare > a + 1e-12

    if len(sc) == 0:
        in_com = np.ones(n_test, dtype=bool)
    else:
        p_com = (1 + (sc[:, None] >= P_arr[fc]).sum(0)) / (len(sc) + 1)
        in_com = p_com > a + 1e-12

    return in_rare, in_com
