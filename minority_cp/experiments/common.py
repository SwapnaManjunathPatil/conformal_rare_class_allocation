"""Shared experiment helpers: data, leakage-safe preprocessing, splits, models, split-CP and cross-CP."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from conformal.core import threshold, validate_alpha
from conformal.cross import cross_conformal_inclusion
from rebalance.smote import smote

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
ALPHA, LAM, K = 0.1, 300, 5            # miscoverage, synthetic points, cross-conformal folds

MODELS = {"logistic": lambda: LogisticRegression(max_iter=1000),
          "forest": lambda: RandomForestClassifier(n_estimators=50, min_samples_leaf=3,
                                                   n_jobs=-1, random_state=0)}


# ------------------------------------------------------------------ data & preprocessing
def synthetic_data():
    return make_classification(n_samples=60000, n_features=20, n_informative=6,
                               weights=[0.98, 0.02], class_sep=0.8, random_state=0)


# Real imbalanced datasets fetched with scikit-learn from OpenML (internet needed, no extra install)
OPENML = ("mammography", "ozone-level-8hr", "pc1", "creditcard")
IEEE_CIS_ALIASES = ("ieee-cis", "ieee_cis", "ieeecis")


def _local_data_dirs():
    dirs = []
    env_dir = os.environ.get("MINORITY_CP_DATA_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.extend([ROOT / "data", ROOT.parent / "data"])
    return dirs


def _find_local_file(candidates):
    for base in _local_data_dirs():
        for rel in candidates:
            p = base / rel
            if p.is_file():
                return p
    return None


def _slice_rows(X, idx):
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def _detect_categorical_cols(X, categorical_cols=None):
    if isinstance(X, pd.DataFrame):
        if categorical_cols is not None:
            cols = []
            for c in categorical_cols:
                cols.append(c if isinstance(c, str) else X.columns[int(c)])
            return cols
        return list(X.select_dtypes(include=["object", "category", "string", "bool"]).columns)
    X_arr = np.asarray(X)
    if categorical_cols is not None:
        arr = np.asarray(categorical_cols)
        if arr.dtype == bool:
            return np.where(arr)[0].tolist()
        return [int(c) for c in arr.tolist()]
    if X_arr.dtype == object:
        cat_cols = []
        for j in range(X_arr.shape[1]):
            try:
                X_arr[:, j].astype(float)
            except (TypeError, ValueError):
                cat_cols.append(j)
        return cat_cols
    return []


class LeakageSafePreprocessor:
    """Preprocessor fit strictly on training data and applied to calibration/test data."""

    def __init__(self, categorical_cols=None):
        self.categorical_cols = categorical_cols
        self.transformer = None
        self.onehot_groups = []
        self._is_df = False
        self._cat_cols_resolved = []

    def fit(self, X_train):
        self._is_df = isinstance(X_train, pd.DataFrame)
        cat_cols = _detect_categorical_cols(X_train, self.categorical_cols)
        self._cat_cols_resolved = cat_cols

        if not cat_cols:
            arr = X_train.to_numpy(dtype=float) if self._is_df else np.asarray(X_train, dtype=float)
            self.transformer = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            self.transformer.fit(arr)
            self.onehot_groups = []
            return self

        if self._is_df:
            all_cols = list(X_train.columns)
            cat_set = set(cat_cols)
            num_cols = [c for c in all_cols if c not in cat_set]
            df_fit = X_train
        else:
            X_arr = np.asarray(X_train)
            all_cols = list(range(X_arr.shape[1]))
            cat_set = set(cat_cols)
            num_cols = [c for c in all_cols if c not in cat_set]
            df_fit = pd.DataFrame(X_arr, columns=all_cols)

        transformers = []
        if num_cols:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("num", num_pipe, num_cols))
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

        self.transformer = ColumnTransformer(transformers=transformers, remainder="drop")
        self.transformer.fit(df_fit)

        # Record exact one-hot column index groups so SMOTE never interpolates one-hot indicators.
        n_num = len(num_cols)
        ohe = self.transformer.named_transformers_["cat"].named_steps["ohe"]
        groups = []
        offset = n_num
        if hasattr(ohe, "infrequent_categories_"):
            for i, cats in enumerate(ohe.categories_):
                infreq = ohe.infrequent_categories_[i]
                width = (len(cats) - len(infreq) + 1) if infreq is not None else len(cats)
                groups.append(np.arange(offset, offset + width, dtype=int))
                offset += width
        else:
            for cats in ohe.categories_:
                width = len(cats)
                groups.append(np.arange(offset, offset + width, dtype=int))
                offset += width
        self.onehot_groups = groups
        return self

    def transform(self, X):
        if self.transformer is None:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")
        if not self._cat_cols_resolved:
            arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
            return self.transformer.transform(arr)
        if isinstance(X, pd.DataFrame):
            return np.asarray(self.transformer.transform(X), dtype=float)
        X_arr = np.asarray(X)
        df = pd.DataFrame(X_arr, columns=list(range(X_arr.shape[1])))
        return np.asarray(self.transformer.transform(df), dtype=float)


def fit_preprocessor(X_train, categorical_cols=None):
    """Fit a leakage-safe preprocessor on training rows only."""
    prep = LeakageSafePreprocessor(categorical_cols=categorical_cols).fit(X_train)
    meta = {"onehot_groups": prep.onehot_groups, "categorical_cols": prep._cat_cols_resolved}
    return prep, meta


def load_dataset(name, return_metadata=False):
    """Return raw (unscaled) `(X, y)` with `y = 1` for the minority class.

    Preprocessing (imputation, scaling, encoding) is intentionally NOT performed here so that
    it is fitted exclusively on training folds after splitting.

    Supported datasets:
      - 'digits9', 'cancer_imb': scikit-learn real data with thinned minority class (offline).
      - 'creditcard_local': local Kaggle creditcard.csv (searched under data/ or MINORITY_CP_DATA_DIR).
      - 'IEEE-CIS' / 'ieee_cis': local train_transaction.csv (+ optional train_identity.csv).
      - OPENML ('mammography', 'ozone-level-8hr', 'pc1', 'creditcard'): OpenML via scikit-learn.
      - Anything else: imbalanced-learn fetch_datasets().
    """
    meta = {"categorical_cols": [], "is_mixed": False, "dataset": name}
    if name in ("digits9", "cancer_imb"):
        rng = np.random.default_rng(0)
        if name == "digits9":
            from sklearn.datasets import load_digits
            d = load_digits(); lab = (d.target == 9).astype(int); n_keep = 50
        else:
            from sklearn.datasets import load_breast_cancer
            d = load_breast_cancer(); lab = (d.target == 0).astype(int); n_keep = 40
        keep = np.concatenate([np.where(lab == 0)[0],
                               rng.choice(np.where(lab == 1)[0], n_keep, replace=False)])
        X, y = np.asarray(d.data[keep], dtype=float), lab[keep]
    elif name == "creditcard_local":
        path = _find_local_file(["creditcard.csv", "creditcard_local.csv", "creditcard/creditcard.csv"])
        if path is None:
            searched = ", ".join(str(p) for p in _local_data_dirs())
            raise FileNotFoundError(
                f"Local dataset 'creditcard_local' not found. Expected creditcard.csv in: {searched}"
            )
        df = pd.read_csv(path)
        target_col = "Class" if "Class" in df.columns else df.columns[-1]
        y = df[target_col].to_numpy(dtype=int)
        X = df.drop(columns=[target_col]).to_numpy(dtype=float)
    elif name.lower() in IEEE_CIS_ALIASES:
        tx_path = _find_local_file(["train_transaction.csv", "ieee-cis/train_transaction.csv",
                                    "ieee_cis/train_transaction.csv"])
        if tx_path is None:
            searched = ", ".join(str(p) for p in _local_data_dirs())
            raise FileNotFoundError(
                f"Local dataset 'IEEE-CIS' not found. Expected train_transaction.csv in: {searched}"
            )
        df = pd.read_csv(tx_path)
        id_path = tx_path.parent / "train_identity.csv"
        if id_path.is_file() and "TransactionID" in df.columns:
            df_id = pd.read_csv(id_path)
            df = df.merge(df_id, on="TransactionID", how="left")
        if "isFraud" not in df.columns:
            raise ValueError(f"Expected 'isFraud' target column in {tx_path}")
        y = df["isFraud"].to_numpy(dtype=int)
        drop_cols = [c for c in ("isFraud", "TransactionID") if c in df.columns]
        X = df.drop(columns=drop_cols)
        known_cats = {
            "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
            "addr1", "addr2", "P_emaildomain", "R_emaildomain",
            *[f"M{i}" for i in range(1, 10)],
            "DeviceType", "DeviceInfo", *[f"id_{i}" for i in range(12, 39)],
        }
        cat_cols = [c for c in X.columns if c in known_cats or str(X[c].dtype) in ("object", "category", "string", "bool")]
        meta = {"categorical_cols": cat_cols, "is_mixed": len(cat_cols) > 0, "dataset": name}
    elif name in OPENML:
        import sklearn.datasets as skd
        try:
            d = skd.fetch_openml(name, version=1, as_frame=False)
        except Exception:                      # some OpenML files trip the default reader; use the other one
            d = skd.fetch_openml(name, version=1, as_frame=False, parser="liac-arff")
        lab = np.asarray(d.target).astype(str)
        values, counts = np.unique(lab, return_counts=True)
        y = (lab == values[np.argmin(counts)]).astype(int)       # the rarer label becomes 1
        X = np.asarray(d.data, dtype=float)
    else:
        from imblearn.datasets import fetch_datasets
        d = fetch_datasets()[name]
        X, y = np.asarray(d.data, dtype=float), (d.target == 1).astype(int)

    return (X, y, meta) if return_metadata else (X, y)


def new_split(y, seed, m=None, n_test_rare=500, n_train_com=2000):
    """Random split. 'pool' = the budget of m real rare points we may use (all remaining if None)."""
    rng = np.random.default_rng(seed)
    rare = rng.permutation(np.where(y == 1)[0]); common = rng.permutation(np.where(y == 0)[0])
    if n_test_rare <= 0 or n_test_rare >= len(rare):
        raise ValueError(f"n_test_rare={n_test_rare} invalid for {len(rare)} rare samples.")
    if m is not None and m > len(rare) - n_test_rare:
        raise ValueError(f"Requested budget m={m} exceeds available non-test rare samples ({len(rare) - n_test_rare}).")
    nt = min(1000, len(common) // 4)
    sp = dict(test_rare=rare[:n_test_rare], test_com=common[:nt], cal_com=common[nt:2 * nt],
              train_com=common[2 * nt:2 * nt + n_train_com],
              pool=rare[n_test_rare:] if m is None else rare[n_test_rare:n_test_rare + m])
    sp["test"] = np.concatenate([sp["test_rare"], sp["test_com"]])
    return sp, rng


# ------------------------------------------------------------------ models
class Predictor:
    """P(rare) from a fitted model. jitter=True adds a tiny random amount (1e-6) to break tied scores."""
    def __init__(self, mod, X, jitter=False, preprocessor=None):
        self.mod, self.X, self.jitter = mod, X, jitter
        self.preprocessor = preprocessor
        self._rng = np.random.default_rng(12345)

    def _noise(self, p):
        return p + 1e-6 * self._rng.random(len(p)) if self.jitter else p

    def __call__(self, idx):                       # P(rare) for rows of X
        Z = _slice_rows(self.X, idx)
        if self.preprocessor is not None:
            Z = self.preprocessor.transform(Z)
        return self._noise(self.mod.predict_proba(Z)[:, 1])

    def raw(self, Z):                              # P(rare) for already-preprocessed rows (e.g. synthetic)
        return self._noise(self.mod.predict_proba(Z)[:, 1])


def fit_predictor(X, train_com, train_rare, lam, rng, model="forest", seed_pts=None, jitter=False,
                  categorical_cols=None, on_categorical="safe"):
    """Train on common + real rare + lam synthetic points (preprocessor and SMOTE fit on training only)."""
    train_idx = np.concatenate([train_com, train_rare])
    prep, prep_meta = fit_preprocessor(_slice_rows(X, train_idx), categorical_cols=categorical_cols)
    X_tr_com = prep.transform(_slice_rows(X, train_com))
    X_tr_rare = prep.transform(_slice_rows(X, train_rare))

    seeds_idx = train_rare if seed_pts is None else seed_pts
    X_seeds = prep.transform(_slice_rows(X, seeds_idx))
    synth = (
        smote(X_seeds, lam, rng, onehot_groups=prep_meta["onehot_groups"], on_categorical=on_categorical)
        if lam else np.empty((0, X_tr_rare.shape[1]), dtype=float)
    )
    Xtr = np.vstack([X_tr_com, X_tr_rare, synth])
    ytr = np.concatenate([np.zeros(len(train_com)), np.ones(len(train_rare) + len(synth))])
    return Predictor(MODELS[model]().fit(Xtr, ytr), X, jitter=jitter, preprocessor=prep), synth


def summarize_detailed(incl_rare, incl_com, nr):
    """Compute rare coverage, common coverage, balanced set size, and overall set size."""
    rare_cov = float(incl_rare[:nr].mean())
    common_cov = float(incl_com[nr:].mean()) if len(incl_com) > nr else float("nan")
    sizes = incl_com.astype(int) + incl_rare.astype(int)
    rare_size = float(sizes[:nr].mean())
    com_size = float(sizes[nr:].mean()) if len(sizes) > nr else rare_size
    balanced_set_size = (rare_size + com_size) / 2.0
    overall_set_size = float(sizes.mean())
    return {
        "rare_cov": rare_cov,
        "common_cov": common_cov,
        "balanced_set_size": balanced_set_size,
        "overall_set_size": overall_set_size,
    }


def summarize(incl_rare, incl_com, nr):
    """Rare-class coverage and balanced average set size, from label-inclusion flags (rare tests first)."""
    d = summarize_detailed(incl_rare, incl_com, nr)
    return d["rare_cov"], d["balanced_set_size"]


# ------------------------------------------------------------------ conformal runs
def split_cp(X, sp, n_cal, lam, rng, model, alpha=ALPHA, jitter=False,
             categorical_cols=None, on_categorical="safe", detailed=False):
    """Leakage-safe dedicated split: first n_cal pool points calibrate, the rest train.
    Returns {'mondrian': (cov, size), 'marginal': (cov, size)} (or detailed dicts if detailed=True)."""
    alpha = validate_alpha(alpha)
    pool, nr = sp["pool"], len(sp["test_rare"])
    if isinstance(n_cal, bool) or not isinstance(n_cal, (int, np.integer)):
        raise ValueError(f"n_cal must be an integer, got {n_cal!r}.")
    n_cal = int(n_cal)
    if n_cal < 0 or n_cal >= len(pool):
        raise ValueError(f"n_cal={n_cal} must satisfy 0 <= n_cal < len(pool)={len(pool)}.")
    pred, synth = fit_predictor(
        X, sp["train_com"], pool[n_cal:], lam, rng, model, jitter=jitter,
        categorical_cols=categorical_cols, on_categorical=on_categorical,
    )
    p = pred(sp["test"])
    s_r = (1.0 - pred(pool[:n_cal])) if n_cal > 0 else np.empty(0, dtype=float)
    s_c = pred(sp["cal_com"]) if len(sp["cal_com"]) > 0 else np.empty(0, dtype=float)
    t_r, t_c = threshold(s_r, alpha), threshold(s_c, alpha)
    q = threshold(np.concatenate([s_r, s_c]), alpha)
    fn = summarize_detailed if detailed else summarize
    out = {"mondrian": fn((1.0 - p) <= t_r, p <= t_c, nr),
           "marginal": fn((1.0 - p) <= q, p <= q, nr)}
    if detailed:
        out["n_cal"] = n_cal
        out["n_train_rare"] = int(len(pool) - n_cal)
        out["n_synthetic"] = int(len(synth))
    return out


def cross_cp(X, sp, lam, rng, model, k=K, alpha=ALPHA,
             categorical_cols=None, on_categorical="safe", detailed=False):
    """Cross-conformal: each fold's model never sees that fold (nor seeds from it)."""
    alpha = validate_alpha(alpha)
    pool, cal_com, test, nr = sp["pool"], sp["cal_com"], sp["test"], len(sp["test_rare"])
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError(f"k must be an integer >= 2, got {k!r}.")
    k = int(k)
    if len(pool) < k:
        raise ValueError(f"Cross-conformal requires at least k={k} rare pool samples, got {len(pool)}.")
    f_r, f_c = np.arange(len(pool)) % k, np.arange(len(cal_com)) % k
    P = np.zeros((k, len(test))); s_r = np.zeros(len(pool)); s_c = np.zeros(len(cal_com))
    synth_counts = []
    for j in range(k):
        pred, synth = fit_predictor(
            X, sp["train_com"], pool[f_r != j], lam, rng, model,
            categorical_cols=categorical_cols, on_categorical=on_categorical,
        )
        synth_counts.append(len(synth))
        P[j] = pred(test)
        s_r[f_r == j] = 1.0 - pred(pool[f_r == j])
        if np.any(f_c == j):
            s_c[f_c == j] = pred(cal_com[f_c == j])
    in_r, in_c = cross_conformal_inclusion(P, s_r, f_r, s_c, f_c, alpha)
    if not detailed:
        return summarize(in_r, in_c, nr)
    out = summarize_detailed(in_r, in_c, nr)
    out["n_cal"] = int(len(pool))
    out["n_train_rare"] = int(round(len(pool) * (k - 1) / k))
    out["n_synthetic"] = int(round(float(np.mean(synth_counts))))
    return out
