"""Categorical-safe SMOTE (Step 4): interpolate numerical features and preserve categorical/one-hot structure."""
import warnings
import numpy as np


def _mode_row(arr, rng):
    """Pick the most frequent row among candidates (tie-broken by rng)."""
    if len(arr) == 1:
        return arr[0]
    vals, counts = np.unique(arr, axis=0, return_counts=True)
    best = np.where(counts == counts.max())[0]
    return vals[rng.choice(best)]


def _parse_int_indices(values, n_features, name):
    """Validate and return a list of unique integer column indices in [0, n_features)."""
    items = list(values)
    parsed = []
    for v in items:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} indices must be integers, got {v!r}.")
        idx = int(v)
        if idx < 0 or idx >= n_features:
            raise ValueError(f"{name} index {idx} out of range [0, {n_features - 1}].")
        parsed.append(idx)
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must not contain duplicate column indices.")
    return parsed


def smote(seeds, n_new, rng, k=5, categorical_cols=None, onehot_groups=None, on_categorical="safe"):
    """Generate synthetic minority examples from training-only seeds.

    For purely numerical data (`categorical_cols` and `onehot_groups` unset), performs standard SMOTE.
    For mixed numerical + categorical/one-hot data:
      - `on_categorical="skip"`: skips ordinary SMOTE with a warning and returns an empty array.
      - `on_categorical="safe"`: interpolates only numerical columns and preserves categorical /
        one-hot columns via nearest-neighbor sampling (never linear interpolation).
    """
    raw_seeds = np.asarray(seeds)
    if raw_seeds.dtype == bool:
        raise ValueError("seeds must be a numeric array, not boolean.")
    try:
        seeds = np.asarray(raw_seeds, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("seeds must be a valid 2D numeric array.") from exc
    if seeds.ndim != 2 or seeds.shape[1] == 0:
        raise ValueError(f"seeds must be a 2D array with at least 1 feature, got shape {seeds.shape}.")
    if not np.all(np.isfinite(seeds)):
        raise ValueError("seeds must contain only finite numeric values.")
    n_features = seeds.shape[1]

    if isinstance(n_new, bool) or not isinstance(n_new, (int, np.integer)) or int(n_new) < 0:
        raise ValueError(f"n_new must be a non-negative integer, got {n_new!r}.")
    n_new = int(n_new)

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    k = int(k)

    if on_categorical not in ("safe", "skip"):
        raise ValueError(f"Unsupported on_categorical mode: {on_categorical!r}")

    cat_indices = set()
    if categorical_cols is not None:
        cat_arr = np.asarray(categorical_cols)
        if cat_arr.dtype == bool:
            if cat_arr.ndim != 1 or len(cat_arr) != n_features:
                raise ValueError(
                    f"Boolean categorical_cols mask must have length {n_features}, got shape {cat_arr.shape}."
                )
            cat_indices.update(np.where(cat_arr)[0].tolist())
        else:
            if cat_arr.ndim != 1:
                raise ValueError(f"categorical_cols must be 1D, got shape {cat_arr.shape}.")
            cat_indices.update(_parse_int_indices(categorical_cols, n_features, "categorical_cols"))

    groups = []
    seen_group_cols = set()
    if onehot_groups is not None:
        for grp in onehot_groups:
            g_arr = np.asarray(grp)
            if g_arr.ndim != 1:
                raise ValueError(f"Each one-hot group must be 1D, got shape {g_arr.shape}.")
            g_list = _parse_int_indices(grp, n_features, "onehot_groups")
            if not g_list:
                raise ValueError("onehot_groups must not contain empty groups.")
            g_set = set(g_list)
            if seen_group_cols & g_set:
                raise ValueError("onehot_groups must not overlap.")
            seen_group_cols.update(g_set)
            groups.append(np.asarray(g_list, dtype=int))
            cat_indices.update(g_list)

    if len(seeds) < 3 or n_new == 0:
        return np.empty((0, n_features), dtype=float)

    has_categorical = len(cat_indices) > 0
    if has_categorical and on_categorical == "skip":
        warnings.warn(
            "Skipping ordinary SMOTE because categorical/one-hot columns are present "
            "(on_categorical='skip').",
            UserWarning,
            stacklevel=2,
        )
        return np.empty((0, n_features), dtype=float)

    k = min(k, len(seeds) - 1)
    if not has_categorical:
        d = np.linalg.norm(seeds[:, None] - seeds[None], axis=2)
        nbrs = np.argsort(d, axis=1)[:, 1:k + 1]
        i = rng.integers(len(seeds), size=n_new)
        j = nbrs[i, rng.integers(nbrs.shape[1], size=n_new)]
        return seeds[i] + rng.random((n_new, 1)) * (seeds[j] - seeds[i])

    # Mixed numerical and categorical / one-hot SMOTENC-style generation
    cat_mask = np.zeros(n_features, dtype=bool)
    cat_mask[list(cat_indices)] = True
    num_mask = ~cat_mask

    if not num_mask.any():
        warnings.warn(
            "All features are categorical/one-hot; skipping ordinary SMOTE interpolation.",
            UserWarning,
            stacklevel=2,
        )
        return np.empty((0, n_features), dtype=float)

    if categorical_cols is not None and not groups:
        warnings.warn(
            "Categorical columns provided without one-hot group structure; applying "
            "nearest-neighbor categorical sampling instead of linear interpolation.",
            UserWarning,
            stacklevel=2,
        )

    num_seeds = seeds[:, num_mask]
    num_stds = num_seeds.std(axis=0)
    med_std = float(np.median(num_stds[num_stds > 0])) if np.any(num_stds > 0) else 1.0

    # Pairwise SMOTENC distance: squared Euclidean on numerical + med_std^2 per differing group/column
    diff_num = num_seeds[:, None, :] - num_seeds[None, :, :]
    d2 = np.sum(diff_num ** 2, axis=2)
    grouped_cols = set()
    for g in groups:
        grouped_cols.update(g.tolist())
        mismatch = np.any(seeds[:, None, g] != seeds[None, :, g], axis=2)
        d2 = d2 + (med_std ** 2) * mismatch
    ungrouped_cats = sorted(cat_indices - grouped_cols)
    for c in ungrouped_cats:
        mismatch = (seeds[:, None, c] != seeds[None, :, c])
        d2 = d2 + (med_std ** 2) * mismatch

    nbrs = np.argsort(d2, axis=1)[:, 1:k + 1]
    i = rng.integers(len(seeds), size=n_new)
    j = nbrs[i, rng.integers(nbrs.shape[1], size=n_new)]

    synth = np.empty((n_new, n_features), dtype=float)
    alpha_u = rng.random((n_new, 1))
    synth[:, num_mask] = seeds[i][:, num_mask] + alpha_u * (seeds[j][:, num_mask] - seeds[i][:, num_mask])

    # Preserve exact categorical / one-hot structure by selecting from neighbor pool or seed/neighbor
    for row_idx in range(n_new):
        cand_idx = np.concatenate([[i[row_idx]], nbrs[i[row_idx]]])
        for g in groups:
            synth[row_idx, g] = _mode_row(seeds[cand_idx][:, g], rng)
        for c in ungrouped_cats:
            vals, counts = np.unique(seeds[cand_idx, c], return_counts=True)
            best = np.where(counts == counts.max())[0]
            synth[row_idx, c] = vals[rng.choice(best)]
    return synth
