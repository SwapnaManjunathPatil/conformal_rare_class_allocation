"""RQ4: does the derived rule beat simple splits? (Step 7)
-> results/rule_vs_baselines.csv (full) or results/rule_vs_baselines_quick.csv (--quick)

Evaluates both Random Forest and Logistic Regression across methods A-E on identical splits.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from allocation.rule import rule_n_cal
from experiments.common import ALPHA, LAM, MODELS, RESULTS, synthetic_data, new_split, split_cp

DELTA = 0.05


def _paired_ci95(diff):
    """Two-sided 95% Student-t paired CI half-width for mean(diff)."""
    n = len(diff)
    if n <= 1:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd == 0.0:
        return 0.0
    return float(student_t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))


def _save_dataset_or_full(rows, out_path):
    pd.DataFrame(rows).to_csv(out_path, index=False)


def run(quick=False, models=None):
    X, y = synthetic_data()
    reps = 3 if quick else 30
    ms = [30, 60] if quick else [30, 60, 120]
    models = list(models) if models is not None else list(MODELS.keys())
    out_path = RESULTS / ("rule_vs_baselines_quick.csv" if quick else "rule_vs_baselines.csv")
    rows = []

    for model in models:
        for m in ms:
            n_rule = rule_n_cal(m, ALPHA, DELTA)
            candidates = [
                ("A uniform 50/50", int(round(0.5 * m)), 0),
                ("B conventional 80/20", int(round(0.2 * m)), 0),
                ("C rule", n_rule, 0),
                ("D rule + rebalancing", n_rule, LAM),
                ("E uniform 50/50 + rebalancing", int(round(0.5 * m)), LAM),
            ]
            methods = [
                (name, n_cal, lam)
                for name, n_cal, lam in candidates
                if n_cal is not None and 1 <= n_cal < m
            ]
            out = {}
            for name, n_cal, lam in methods:
                rep_records = []
                for r in range(reps):                       # identical splits & seeds across methods
                    sp, rng = new_split(y, 1000 + r, m)
                    res = split_cp(X, sp, n_cal, lam, rng, model, detailed=True)
                    mon = res["mondrian"]
                    rep_records.append((
                        mon["rare_cov"],
                        mon["common_cov"],
                        mon["balanced_set_size"],
                        mon["overall_set_size"],
                        res["n_train_rare"],
                        res["n_synthetic"],
                    ))
                out[name] = (n_cal, np.array(rep_records, dtype=float))
                print("rule:", model, m, name, flush=True)

            base = out["A uniform 50/50"][1][:, 2]
            for name, (n_cal, arr) in out.items():
                rare_cov, common_cov, bal_size, all_size, n_tr, n_syn = arr.T
                diff = bal_size - base
                rows.append(dict(
                    model=model,
                    m=m,
                    method=name,
                    n_cal=int(n_cal),
                    n_train_rare=int(round(n_tr.mean())),
                    n_synthetic=int(round(n_syn.mean())),
                    rare_cov=float(rare_cov.mean()),
                    cov_sd=float(rare_cov.std(ddof=1)) if len(rare_cov) > 1 else 0.0,
                    worst_cov=float(rare_cov.min()),
                    common_cov=float(common_cov.mean()),
                    reliable=float((rare_cov >= 1 - ALPHA - DELTA).mean()),
                    set_size=float(bal_size.mean()),
                    overall_set_size=float(all_size.mean()),
                    size_vs_A=float(diff.mean()),
                    ci95=_paired_ci95(diff),
                ))
    _save_dataset_or_full(rows, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    run("--quick" in sys.argv)
