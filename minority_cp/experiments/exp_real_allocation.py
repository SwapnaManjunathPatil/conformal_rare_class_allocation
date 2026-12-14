"""Real-dataset comparison of allocation methods A-E across Logistic Regression and Random Forest.

  python -m experiments.exp_real_allocation --quick   # 3 reps -> results/real_allocation_quick.csv
  python -m experiments.exp_real_allocation           # 30 reps -> results/real_allocation.csv

Evaluates digits9 and cancer_imb, plus creditcard_local and IEEE-CIS when their local CSV files
are present. Preserves previously saved rows for other datasets via dataset-wise upsert.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from allocation.rule import rule_n_cal
from experiments.common import ALPHA, LAM, MODELS, RESULTS, load_dataset, new_split, split_cp
from experiments.exp_real_datasets import upsert_dataset_csv

DELTA = 0.05
DEFAULT_DATASETS = ["digits9", "cancer_imb", "creditcard_local", "IEEE-CIS"]


def _paired_ci95(diff):
    n = len(diff)
    if n <= 1:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd == 0.0:
        return 0.0
    return float(student_t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))


def run(quick=False, datasets=None, models=None):
    datasets = datasets or DEFAULT_DATASETS
    models = list(models) if models is not None else list(MODELS.keys())
    reps = 3 if quick else 30
    out_path = RESULTS / ("real_allocation_quick.csv" if quick else "real_allocation.csv")

    for name in datasets:
        try:
            X, y, meta = load_dataset(name, return_metadata=True)
        except FileNotFoundError as e:
            print(f"real_alloc: SKIPPED {name} ({e})", flush=True)
            continue
        except Exception as e:
            print(f"real_alloc: SKIPPED {name} ({type(e).__name__}: {str(e)[:150]})", flush=True)
            continue

        cat_cols = meta.get("categorical_cols") or None
        n_rare = int(y.sum())
        n_te = min(500, max(10, int(0.4 * n_rare)))
        m = n_rare - n_te
        n_rule = rule_n_cal(m, ALPHA, DELTA)

        candidates = [
            ("A uniform 50/50", int(round(0.5 * m)), 0),
            ("B conventional 80/20", int(round(0.2 * m)), 0),
            ("C rule", n_rule, 0),
            ("D rule + rebalancing", n_rule, LAM),
            ("E uniform 50/50 + rebalancing", int(round(0.5 * m)), LAM),
        ]
        methods = [
            (meth, n_cal, lam)
            for meth, n_cal, lam in candidates
            if n_cal is not None and 1 <= n_cal < m
        ]

        ds_rows = []
        for model in models:
            out = {}
            for meth, n_cal, lam in methods:
                rep_records = []
                for r in range(reps):
                    sp, _ = new_split(y, 1000 + r, None, n_te, 4000)
                    rng = np.random.default_rng(2000 + r)
                    res = split_cp(
                        X, sp, n_cal, lam, rng, model,
                        categorical_cols=cat_cols, detailed=True,
                    )
                    mon = res["mondrian"]
                    rep_records.append((
                        mon["rare_cov"],
                        mon["common_cov"],
                        mon["balanced_set_size"],
                        mon["overall_set_size"],
                        res["n_train_rare"],
                        res["n_synthetic"],
                    ))
                out[meth] = (n_cal, np.array(rep_records, dtype=float))
                print("real_alloc:", name, model, meth, flush=True)

            base = out["A uniform 50/50"][1][:, 2]
            for meth, (n_cal, arr) in out.items():
                rare_cov, common_cov, bal_size, all_size, n_tr, n_syn = arr.T
                diff = bal_size - base
                ds_rows.append(dict(
                    dataset=name,
                    model=model,
                    m=int(m),
                    method=meth,
                    n_cal=int(n_cal),
                    n_train_rare=int(round(n_tr.mean())),
                    n_synthetic=int(round(n_syn.mean())),
                    rare_cov=float(rare_cov.mean()),
                    cov_sd=float(rare_cov.std(ddof=1)) if len(rare_cov) > 1 else 0.0,
                    worst_cov=float(rare_cov.min()),
                    common_cov=float(common_cov.mean()),
                    common_cov_sd=float(common_cov.std(ddof=1)) if len(common_cov) > 1 else 0.0,
                    reliable=float((rare_cov >= 1 - ALPHA - DELTA).mean()),
                    set_size=float(bal_size.mean()),
                    overall_set_size=float(all_size.mean()),
                    size_vs_A=float(diff.mean()),
                    ci95=_paired_ci95(diff),
                ))

        upsert_dataset_csv(out_path, name, ds_rows)
        print(f"real_alloc: saved {name} (m={m}) to {out_path}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run("--quick" in sys.argv, args or None)
