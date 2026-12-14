"""Basic split-conformal building blocks (Steps 1-3)."""
import numpy as np


def validate_alpha(alpha):
    """Validate miscoverage level alpha in (0, 1)."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)) or not np.isfinite(alpha):
        raise ValueError(f"alpha must be a finite number in (0, 1), got {alpha!r}.")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}.")
    return a


def threshold(scores, alpha):
    """Finite-sample corrected quantile of calibration scores.

    Uses rank k = ceil((n + 1)(1 - alpha)) with a small floating-point tolerance (-1e-12).
    Returns +inf when the calibration set is empty or k > n (prediction set includes all labels).
    """
    a = validate_alpha(alpha)
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1-dimensional, got shape {arr.shape}.")
    if len(arr) > 0 and np.isnan(arr).any():
        raise ValueError("scores must not contain NaN values.")
    n = len(arr)
    if n == 0:
        return float(np.inf)
    k = int(np.ceil((n + 1) * (1.0 - a) - 1e-12))
    return float(np.inf) if k > n else float(np.sort(arr)[k - 1])


def min_calibration_size(alpha):
    """Smallest per-class calibration size that gives a finite threshold: n >= 1/alpha - 1."""
    a = validate_alpha(alpha)
    return max(1, int(np.ceil(1.0 / a - 1.0 - 1e-12)))


def slack(n, alpha):
    """Over-coverage: the quantile level actually used, ceil((n+1)(1-alpha))/(n+1), minus 1-alpha."""
    a = validate_alpha(alpha)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}.")
    n = int(n)
    k = int(np.ceil((n + 1) * (1.0 - a) - 1e-12))
    return float(k / (n + 1) - (1.0 - a))
