
"""Real-dataset validation of the JAM-CAL allocation rule.

Output:
    results/real_allocation_rule.csv

Quick test:
    python -m experiments.exp_real_allocation_rule --quick

Selected datasets:
    python -m experiments.exp_real_allocation_rule --quick digits9 cancer_imb

Full experiment:
    python -m experiments.exp_real_allocation_rule
"""

import sys
import numpy as np
import pandas as pd
from scipy.stats import t

from allocation.rule import rule_n_cal
from experiments.common import (
    ALPHA,
    LAM,
    RESULTS,
    load_dataset,
    new_split,
    split_cp,
)


DELTA = 0.05
MODELS = ["forest", "logistic"]

DATASETS = [
    "digits9",
    "cancer_imb",
    "creditcard_local",
]


def paired_t_interval(differences):
    """Paired 95% Student's t confidence interval."""

    differences = np.asarray(differences, dtype=float)

    n = len(differences)
    mean_diff = differences.mean()

    if n < 2:
        return mean_diff, np.nan, np.nan, np.nan

    std_diff = differences.std(ddof=1)
    standard_error = std_diff / np.sqrt(n)

    critical = t.ppf(0.975, df=n - 1)
    half_width = critical * standard_error

    return (
        mean_diff,
        mean_diff - half_width,
        mean_diff + half_width,
        half_width,
    )


def get_methods(m):
    """Define allocation methods for the available minority budget."""

    n_rule = rule_n_cal(m, ALPHA, DELTA)

    methods = {
        "A uniform 50/50": (
            int(round(0.5 * m)), 0
        ),
        "B conventional 80/20": (
            int(round(0.2 * m)), 0
        ),
        "E uniform 50/50 + rebalancing": (
            int(round(0.5 * m)), LAM
        ),
    }

    if n_rule is not None and m - n_rule >= 5:
        methods["C rule"] = (n_rule, 0)
        methods["D rule + rebalancing"] = (
            n_rule, LAM
        )
    else:
        print(
            f"No feasible rule allocation for m={m}. "
            "Methods C and D will be skipped.",
            flush=True,
        )

    return methods


def run(quick=False, datasets=None):

    datasets = datasets or DATASETS

    reps = 3 if quick else 30
    rows = []

    print("=" * 65)
    print("JAM-CAL REAL-DATASET ALLOCATION EXPERIMENT")
    print("Classifiers:", ", ".join(MODELS))
    print("Repetitions:", reps)
    print("=" * 65)

    for dataset_name in datasets:

        print(f"\nLoading dataset: {dataset_name}", flush=True)

        try:
            X, y = load_dataset(dataset_name)

        except Exception as e:
            print(
                f"SKIPPED {dataset_name}: "
                f"{type(e).__name__}: {str(e)[:150]}",
                flush=True,
            )
            continue

        n_test_rare = max(10, int(0.4 * y.sum()))

        # Construct the same train/calibration/test splits
        # for every method and classifier.
        splits = []

        for r in range(reps):
            sp, _ = new_split(
                y,
                seed=1000 + r,
                m=None,
                n_test_rare=n_test_rare,
                n_train_com=4000,
            )

            splits.append(sp)

        m = len(splits[0]["pool"])

        methods = get_methods(m)

        print(
            f"Dataset: {dataset_name} | "
            f"Rows: {len(y)} | "
            f"Minority: {int(y.sum())} | "
            f"Test minority: {n_test_rare} | "
            f"Available budget: {m}",
            flush=True,
        )

        for model in MODELS:

            print(
                f"\nClassifier: {model.upper()}",
                flush=True,
            )

            output = {}

            for method_name, (n_cal, lam) in methods.items():

                results = []

                for r, sp in enumerate(splits):

                    # Give every method a reproducible RNG.
                    # The data split itself remains identical.
                    rng = np.random.default_rng(50000 + r)

                    result = split_cp(
                        X,
                        sp,
                        n_cal,
                        lam,
                        rng,
                        model,
                    )

                    results.append(result["mondrian"])

                output[method_name] = np.asarray(
                    results,
                    dtype=float,
                )

                print(
                    f"Completed: {dataset_name} | "
                    f"{model} | {method_name}",
                    flush=True,
                )

            # Uniform 50/50 is the reference method.
            baseline_size = output[
                "A uniform 50/50"
            ][:, 1]

            for method_name, arr in output.items():

                rare_cov = arr[:, 0]
                set_size = arr[:, 1]

                differences = set_size - baseline_size

                mean_diff, ci_low, ci_high, ci_half = (
                    paired_t_interval(differences)
                )

                n_cal, lam = methods[method_name]

                rows.append({
                    "dataset": dataset_name,
                    "classifier": model,
                    "m": m,
                    "method": method_name,
                    "n_cal": n_cal,
                    "lambda": lam,
                    "repetitions": reps,
                    "rare_cov": rare_cov.mean(),
                    "cov_sd": rare_cov.std(ddof=1) if reps > 1 else np.nan,
                    "worst_cov": rare_cov.min(),
                    "reliable": (
                        rare_cov >= 1 - ALPHA - DELTA
                    ).mean(),
                    "balanced_set_size": set_size.mean(),
                    "size_vs_A": mean_diff,
                    "ci95": ci_half,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                })

        # Save after every dataset so completed results are preserved.
        output_path = RESULTS / "real_allocation_rule.csv"

        pd.DataFrame(rows).to_csv(
            output_path,
            index=False,
        )

        print(
            f"\nSaved results for {dataset_name}: {output_path}",
            flush=True,
        )

    print("\n" + "=" * 65)
    print("REAL-DATASET ALLOCATION EXPERIMENT COMPLETED")
    print("Results:", RESULTS / "real_allocation_rule.csv")
    print("=" * 65)


if __name__ == "__main__":

    args = [
        arg for arg in sys.argv[1:]
        if not arg.startswith("--")
    ]

    run(
        quick="--quick" in sys.argv,
        datasets=args or None,
    )
