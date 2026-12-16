"""IEEE-CIS calibration allocation experiment.

Tests different fractions of the available minority budget used
for conformal calibration.
"""

import numpy as np
import pandas as pd

from experiments.common import (
    ALPHA,
    LAM,
    RESULTS,
    load_dataset,
    new_split,
    split_cp,
)


def run():
    X, y = load_dataset("ieee_cis")

    # Same test-budget protocol as exp_real_datasets.py
    n_test_rare = max(10, int(0.4 * y.sum()))

    # Calibration fractions to investigate
    rhos = [0.05, 0.10, 0.20, 0.30, 0.50]

    rows = []

    for r in range(3):
        sp, rng = new_split(
            y,
            1000 + r,
            None,
            n_test_rare,
            4000,
        )

        m = len(sp["pool"])

        for rho in rhos:
            n_cal = max(5, int(round(rho * m)))

            if n_cal >= m:
                continue

            result = split_cp(
                X,
                sp,
                n_cal,
                LAM,
                rng,
                "forest",
            )

            cov, size = result["mondrian"]

            rows.append({
                "dataset": "ieee_cis",
                "rho": rho,
                "m": m,
                "n_cal": n_cal,
                "n_train_rare": m - n_cal,
                "rare_cov": cov,
                "set_size": size,
            })

            print(
                f"rho={rho:.2f} | "
                f"n_cal={n_cal} | "
                f"train={m-n_cal} | "
                f"coverage={cov:.4f} | "
                f"set_size={size:.4f}",
                flush=True,
            )

    out = pd.DataFrame(rows)

    path = RESULTS / "ieee_allocation.csv"
    out.to_csv(path, index=False)

    print()
    print("Saved:", path)


if __name__ == "__main__":
    run()