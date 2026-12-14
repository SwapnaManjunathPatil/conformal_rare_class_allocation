"""The calibration-size rule (Step 7)."""
import numpy as np
from scipy.stats import beta
from conformal.core import slack


def _validate_rule_params(m, alpha, delta, eta):
    """Validate inputs for calibration-size allocation."""
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)):
        raise ValueError(f"m must be an integer, got {m!r}.")
    if m < 0:
        raise ValueError(f"m must be non-negative, got {m!r}.")
    for name, val in (("alpha", alpha), ("delta", delta), ("eta", eta)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)) or not np.isfinite(val):
            raise ValueError(f"{name} must be a finite number, got {val!r}.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    if not (0.0 <= float(delta) < 1.0 - float(alpha)):
        raise ValueError(f"delta must be in [0, 1 - alpha), got {delta!r} for alpha={alpha!r}.")
    if not (0.0 < float(eta) < 1.0):
        raise ValueError(f"eta must be in (0, 1), got {eta!r}.")


def reliability_prob(n, alpha=0.1, delta=0.05):
    """Exact Beta-model reliability P(coverage >= 1 - alpha - delta) for continuous exchangeable scores.

    Under exchangeability without ties, conditional split-conformal coverage with n calibration
    points follows Beta(k, l), where k = ceil((n + 1)(1 - alpha)) and l = (n + 1) - k.
    Returns 0.0 when k > n (infinite threshold gives coverage 1, not a finite conformal quantile).
    """
    n = int(n)
    if n < 1:
        return 0.0
    k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    l = (n + 1) - k
    if k > n or l <= 0:
        return 0.0
    return float(1.0 - beta.cdf(1.0 - alpha - delta, k, l))


def rule_n_cal(m, alpha=0.1, delta=0.05, eta=0.10):
    """Number of real rare points to keep for calibration, or None if m is too small.

    1. Reliability: with n points and continuous exchangeable scores, coverage ~ Beta(k, l),
       k = ceil((n+1)(1-alpha)), l = n+1-k. Require P(coverage >= 1 - alpha - delta) >= 1 - eta.
    2. Feasible candidates: consider sizes n in [n_min, m - 1] (never allocating all m points to
       calibration). Let n0 be the smallest feasible size, and restrict to feasible sizes in the
       local period [n0, min(n0 + ceil(1/alpha), m)).
    3. Efficiency & tie-breaking: among those feasible candidates, minimize conformal quantile
       slack, breaking ties in favor of smaller n (more training samples).
    """
    _validate_rule_params(m, alpha, delta, eta)
    m = int(m)
    alpha, delta, eta = float(alpha), float(delta), float(eta)

    n_min = int(np.ceil(1.0 / alpha - 1.0 - 1e-12))
    if m <= n_min:
        return None

    is_feasible = lambda n: reliability_prob(n, alpha, delta) >= 1.0 - eta

    n0 = next((n for n in range(n_min, m) if is_feasible(n)), None)
    if n0 is None:
        return None

    period = int(np.ceil(1.0 / alpha - 1e-12))
    window_end = min(n0 + period, m)
    feasible = [n for n in range(n0, window_end) if is_feasible(n)]
    return min(feasible, key=lambda n: (round(slack(n, alpha), 6), n))
