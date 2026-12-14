"""All methods on real datasets (Step 9)
-> results/real_datasets.csv (full) or results/real_datasets_quick.csv (--quick)

  python -m experiments.exp_real_datasets                        built-in sets, no internet
  python -m experiments.exp_real_datasets mammography yeast_me2  needs imbalanced-learn + internet

Preserves previously saved rows for other datasets via dataset-wise upsert.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from allocation.rule import rule_n_cal
from experiments.common import ALPHA, LAM, RESULTS, load_dataset, new_split, split_cp, cross_cp


def _paired_ci95(diff):
    n = len(diff)
    if n <= 1:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd == 0.0:
        return 0.0
    return float(student_t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))


def upsert_dataset_csv(out_path, dataset_name, new_rows):
    """Save rows for `dataset_name` without deleting rows saved for other datasets."""
    new_df = pd.DataFrame(new_rows)
    if out_path.exists():
        old_df = pd.read_csv(out_path)
        if "dataset" in old_df.columns:
            old_df = old_df[old_df["dataset"] != dataset_name]
            combined = pd.concat([old_df, new_df], ignore_index=True)
        else:
            combined = new_df
    else:
        combined = new_df
    combined.to_csv(out_path, index=False)


def run(quick=False, datasets=None):
    datasets = datasets or ["digits9", "cancer_imb"]
    reps = 3 if quick else 30
    out_path = RESULTS / ("real_datasets_quick.csv" if quick else "real_datasets.csv")

    for name in datasets:
        try:
            X, y, meta = load_dataset(name, return_metadata=True)
        except Exception as e:                 # missing local file or failed download must not lose other datasets
            print(f"real: SKIPPED {name} ({type(e).__name__}: {str(e)[:150]})", flush=True)
            continue

        cat_cols = meta.get("categorical_cols") or None
        n_te = min(500, max(10, int(0.4 * y.sum())))     # 40% of rare points held out for testing (capped at 500)
        res = {}; m = None
        for r in range(reps):
            sp, _ = new_split(y, 1000 + r, None, n_te, 4000)
            m = len(sp["pool"]); n_half = int(round(0.5 * m))

            plain = split_cp(X, sp, n_half, 0, np.random.default_rng(2000 + r), "forest",
                             categorical_cols=cat_cols, detailed=True)
            res.setdefault("Mondrian 50/50, plain", []).append((
                plain["mondrian"]["rare_cov"], plain["mondrian"]["common_cov"],
                plain["mondrian"]["balanced_set_size"], plain["mondrian"]["overall_set_size"],
                plain["n_cal"], plain["n_train_rare"], plain["n_synthetic"],
            ))
            res.setdefault("Marginal 50/50, plain", []).append((
                plain["marginal"]["rare_cov"], plain["marginal"]["common_cov"],
                plain["marginal"]["balanced_set_size"], plain["marginal"]["overall_set_size"],
                plain["n_cal"], plain["n_train_rare"], plain["n_synthetic"],
            ))

            rebal = split_cp(X, sp, n_half, LAM, np.random.default_rng(2000 + r), "forest",
                             categorical_cols=cat_cols, detailed=True)
            res.setdefault("Mondrian 50/50 + rebal.", []).append((
                rebal["mondrian"]["rare_cov"], rebal["mondrian"]["common_cov"],
                rebal["mondrian"]["balanced_set_size"], rebal["mondrian"]["overall_set_size"],
                rebal["n_cal"], rebal["n_train_rare"], rebal["n_synthetic"],
            ))

            n_rule = rule_n_cal(m, ALPHA)
            if n_rule is not None and m - n_rule >= 5:
                r_res = split_cp(X, sp, n_rule, LAM, np.random.default_rng(2000 + r), "forest",
                                 categorical_cols=cat_cols, detailed=True)
                res.setdefault("Rule split + rebal.", []).append((
                    r_res["mondrian"]["rare_cov"], r_res["mondrian"]["common_cov"],
                    r_res["mondrian"]["balanced_set_size"], r_res["mondrian"]["overall_set_size"],
                    r_res["n_cal"], r_res["n_train_rare"], r_res["n_synthetic"],
                ))

            c_res = cross_cp(X, sp, LAM, np.random.default_rng(2000 + r), "forest",
                             categorical_cols=cat_cols, detailed=True)
            res.setdefault("Cross-conformal + rebal.", []).append((
                c_res["rare_cov"], c_res["common_cov"],
                c_res["balanced_set_size"], c_res["overall_set_size"],
                c_res["n_cal"], c_res["n_train_rare"], c_res["n_synthetic"],
            ))

        base = np.array(res["Mondrian 50/50, plain"], dtype=float)[:, 2]
        ds_rows = []
        for meth, vals in res.items():
            arr = np.array(vals, dtype=float)
            rare_cov, common_cov, bal_size, all_size, n_cal, n_tr, n_syn = arr.T
            diff = bal_size - base
            ds_rows.append(dict(
                dataset=name,
                m=int(m),
                method=meth,
                n_cal=int(round(n_cal.mean())),
                n_train_rare=int(round(n_tr.mean())),
                n_synthetic=int(round(n_syn.mean())),
                rare_cov=float(rare_cov.mean()),
                cov_sd=float(rare_cov.std(ddof=1)) if len(rare_cov) > 1 else 0.0,
                worst_cov=float(rare_cov.min()),
                common_cov=float(common_cov.mean()),
                set_size=float(bal_size.mean()),
                overall_set_size=float(all_size.mean()),
                size_vs_plain=float(diff.mean()),
                ci95=_paired_ci95(diff),
            ))
        print("real:", name, f"({len(y)} rows, {int(y.sum())} minority, m = {m})", flush=True)
        upsert_dataset_csv(out_path, name, ds_rows)
        print(f"saved {name} to {out_path}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run("--quick" in sys.argv, args or None)
