
"""Turn results/*.csv into figures/*.png.

Run from the minority_cp folder:
    python -m analysis.make_figures
    python -m analysis.make_figures --quick
"""

import sys
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import RESULTS, FIGURES, ALPHA


# Consistent project color palette
C = ["#1F2A44", "#0F8B8D", "#E0A030", "#B5483A", "#7A8AA8"]


# ------------------------------------------------------------
# Common helpers
# ------------------------------------------------------------

def read(name):
    """Read a CSV from the project results directory."""
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def save(fig, name):
    """Save a figure in the project figures directory."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


# ------------------------------------------------------------
# Figure 1: Minimum set size
# ------------------------------------------------------------


def fig_min_size():
    """Show finite-estimate availability, empirical coverage, and SD."""
    d = read("min_size.csv")
    required = {"n_cal", "finite_share", "cov_mean", "cov_sd", "theory_sd"}

    if d is None or d.empty:
        print("Missing or empty: min_size.csv")
        return
    if not required.issubset(d.columns):
        print("Missing min_size columns:", required - set(d.columns))
        return

    d = d.copy()
    for col in required:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.sort_values("n_cal")
    valid = d["cov_mean"].notna() & d["cov_sd"].notna()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel A: fraction of repetitions with finite estimates.
    axes[0].plot(d["n_cal"], d["finite_share"], marker="o",
                 color=C[0], linewidth=2)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_xlabel("Calibration sample size (n_cal)")
    axes[0].set_ylabel("Finite-estimate share")
    axes[0].set_title("Availability of finite estimates")
    axes[0].grid(alpha=0.2)

    # Panel B: empirical coverage; missing estimates remain missing.
    axes[1].plot(d.loc[valid, "n_cal"], d.loc[valid, "cov_mean"],
                 marker="o", color=C[1], linewidth=2,
                 label="Empirical coverage")
    axes[1].axhline(1 - ALPHA, color="black", linestyle=":",
                    label=f"Target ({1 - ALPHA:.0%})")
    if (~valid).any():
        first_valid = d.loc[valid, "n_cal"].min() if valid.any() else None
        if first_valid is not None:
            axes[1].axvspan(d.loc[~valid, "n_cal"].min(),
                            first_valid, color="grey", alpha=0.15,
                            label="No finite estimates")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Calibration sample size (n_cal)")
    axes[1].set_ylabel("Empirical coverage")
    axes[1].set_title("Coverage at available sample sizes")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)

    # Panel C: compare observed and theoretical standard deviations.
    axes[2].plot(d.loc[valid, "n_cal"], d.loc[valid, "cov_sd"],
                 marker="o", color=C[2], label="Empirical SD")
    axes[2].plot(d.loc[valid, "n_cal"], d.loc[valid, "theory_sd"],
                 marker="s", linestyle="--", color=C[3],
                 label="Theoretical SD")
    axes[2].set_xlabel("Calibration sample size (n_cal)")
    axes[2].set_ylabel("Standard deviation")
    axes[2].set_title("Empirical vs theoretical variability")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.2)

    fig.suptitle("Effect of calibration sample size", fontsize=13)
    fig.tight_layout()
    save(fig, "fig1_min_size.png")



# ------------------------------------------------------------
# Figure 2: Regime map
# ------------------------------------------------------------


def fig_regime_map():
    """Plot the observed allocation regimes by model, m, and lambda."""
    d = read("regime_map.csv")
    required = {"model", "m", "lam", "rare_cov", "set_size"}

    if d is None or d.empty:
        print("Missing or empty: regime_map.csv")
        return
    if not required.issubset(d.columns):
        print("Missing regime_map columns:", required - set(d.columns))
        return

    d = d.copy()
    for col in ["m", "lam", "rare_cov", "set_size"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["model", "m", "lam", "rare_cov"])
    if d.empty:
        print("No valid numeric rows in regime_map.csv")
        return

    models = sorted(d["model"].astype(str).unique())
    fig, axes = plt.subplots(1, len(models),
                             figsize=(6 * len(models), 5),
                             squeeze=False)
    vmin = float(d["rare_cov"].min())
    vmax = float(d["rare_cov"].max())

    for ax, model in zip(axes[0], models):
        g = d[d["model"].astype(str) == model]
        points = ax.scatter(g["m"], g["lam"], c=g["rare_cov"],
                            cmap="viridis", vmin=vmin, vmax=vmax,
                            s=95, edgecolors="black", linewidths=0.4)
        for _, row in g.iterrows():
            ax.annotate(f'{row["rare_cov"]:.2f}',
                        (row["m"], row["lam"]),
                        xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7)
        ax.set_title(f"Model: {model}")
        ax.set_xlabel("Minority sample count (m)")
        ax.set_ylabel("Synthetic/rebalancing count (lambda)")
        ax.set_yticks(sorted(g["lam"].unique()))
        ax.grid(alpha=0.2)

    fig.colorbar(points, ax=axes.ravel().tolist(),
                 label="Rare-class coverage", shrink=0.85, pad=0.03)
    fig.suptitle("Allocation regime map: coverage by m and lambda",
                 fontsize=13)
    fig.subplots_adjust(top=0.84, bottom=0.13, left=0.09,
                        right=0.88, wspace=0.32)
    save(fig, "fig2_regime_map.png")



# ------------------------------------------------------------
# Figure 3: Leakage
# ------------------------------------------------------------


def fig_leakage():
    """Compare safe calibration and leakage modes across lambda."""
    d = read("leakage.csv")
    required = {"model", "lam", "mode", "rare_cov", "cov_sd"}

    if d is None or d.empty:
        print("Missing or empty: leakage.csv")
        return
    if not required.issubset(d.columns):
        print("Missing leakage columns:", required - set(d.columns))
        return

    d = d.copy()
    for col in ["lam", "rare_cov", "cov_sd"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["model", "lam", "mode", "rare_cov"])
    if d.empty:
        print("No valid numeric rows in leakage.csv")
        return

    models = sorted(d["model"].astype(str).unique())
    modes = sorted(d["mode"].astype(str).unique())
    fig, axes = plt.subplots(1, len(models),
                             figsize=(6.5 * len(models), 4.8),
                             squeeze=False)

    for ax, model in zip(axes[0], models):
        model_data = d[d["model"].astype(str) == model]
        for i, mode in enumerate(modes):
            g = model_data[model_data["mode"].astype(str) == mode]
            g = g.groupby("lam", as_index=False).agg(
                rare_cov=("rare_cov", "mean"),
                cov_sd=("cov_sd", "mean")
            ).sort_values("lam")
            if g.empty:
                continue
            yerr = g["cov_sd"].fillna(0).to_numpy()
            ax.errorbar(g["lam"], g["rare_cov"], yerr=yerr,
                        marker="o", linewidth=1.8, capsize=3,
                        color=C[i % len(C)], label=mode)
        ax.axhline(1 - ALPHA, color="black", linestyle=":",
                   label=f"Target ({1 - ALPHA:.0%})")
        ax.set_title(f"Model: {model}")
        ax.set_xlabel("Synthetic/rebalancing count (lambda)")
        ax.set_ylabel("Rare-class coverage")
        ax.set_ylim(0, 1.08)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)

    fig.suptitle("Effect of calibration leakage", fontsize=13)
    fig.tight_layout()
    save(fig, "fig3_leakage.png")



# ------------------------------------------------------------
# Figure 4: Rule versus baselines
# ------------------------------------------------------------

def fig_rule(
    csv="rule_vs_baselines.csv",
    out="fig4_rule_vs_baselines.png"
):
    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {"method", "rare_cov", "set_size"}

    if not required.issubset(d.columns):
        print("Missing required columns:", required - set(d.columns))
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    x = np.arange(len(d))
    labels = d["method"].astype(str)

    axes[0].bar(x, d["rare_cov"], color=C[1])

    axes[0].axhline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        label=f"Target ({1 - ALPHA:.0%})"
    )

    axes[0].set_ylabel("Rare-class coverage")
    axes[0].set_title("Rare-class coverage")
    axes[0].set_ylim(0, 1.08)
    axes[0].legend(fontsize=8)

    axes[1].bar(x, d["set_size"], color=C[2])
    axes[1].set_ylabel("Average prediction-set size")
    axes[1].set_title("Prediction-set size")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(
            labels,
            rotation=25,
            ha="right",
            fontsize=8
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle("Allocation rule versus baseline methods")
    fig.tight_layout()

    save(fig, out)


# ------------------------------------------------------------
# Figure 5: Small minority sample regime
# ------------------------------------------------------------

def fig_small_m():
    d = read("small_m.csv")

    if d is None or d.empty:
        print("Missing or empty: small_m.csv")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))

    if {"m", "rare_cov", "method"}.issubset(d.columns):
        for name, group in d.groupby("method"):
            ax.plot(
                group["m"],
                group["rare_cov"],
                marker="o",
                label=name
            )

    ax.axhline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        label=f"Target ({1 - ALPHA:.0%})"
    )

    ax.set_xlabel("Minority sample count (m)")
    ax.set_ylabel("Rare-class coverage")
    ax.set_ylim(0, 1.05)
    ax.set_title("Coverage with small minority samples")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    save(fig, "fig5_small_m.png")


# ------------------------------------------------------------
# Figure 6: Real datasets comparison
# ------------------------------------------------------------

def fig_real(
    csv="real_datasets.csv",
    out="fig6_real_datasets.png"
):
    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {"dataset", "method", "rare_cov"}

    if not required.issubset(d.columns):
        print("Missing required columns:", required - set(d.columns))
        return

    pivot = d.pivot_table(
        index="dataset",
        columns="method",
        values="rare_cov",
        aggfunc="mean"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 5),
        width=0.8
    )

    ax.axhline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        label=f"Target ({1 - ALPHA:.0%})"
    )

    ax.set_ylabel("Rare-class coverage")
    ax.set_xlabel("Dataset")
    ax.set_title("Rare-class coverage across real datasets")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    fig = ax.get_figure()
    fig.tight_layout()

    save(fig, out)


# ------------------------------------------------------------
# Figure 7: Real regime map
# ------------------------------------------------------------


def fig_real_regime():
    """Facet real-data regime results by dataset and model."""
    d = read("real_regime.csv")
    required = {"dataset", "model", "m", "lam", "rare_cov",
                "cov_sd", "set_size"}

    if d is None or d.empty:
        print("Missing or empty: real_regime.csv")
        return
    if not required.issubset(d.columns):
        print("Missing real_regime columns:", required - set(d.columns))
        return

    d = d.copy()
    for col in ["m", "lam", "rare_cov", "cov_sd", "set_size"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["dataset", "model", "m", "lam", "rare_cov"])
    if d.empty:
        print("No valid numeric rows in real_regime.csv")
        return

    datasets = sorted(d["dataset"].astype(str).unique())
    models = sorted(d["model"].astype(str).unique())
    fig, axes = plt.subplots(
        len(datasets), len(models),
        figsize=(6 * len(models), 3.8 * len(datasets)),
        squeeze=False
    )

    m_values = sorted(d["m"].unique())
    m_colors = {m: C[i % len(C)] for i, m in enumerate(m_values)}

    for r, dataset in enumerate(datasets):
        for c, model in enumerate(models):
            ax = axes[r, c]
            subset = d[
                (d["dataset"].astype(str) == dataset) &
                (d["model"].astype(str) == model)
            ]
            for m in sorted(subset["m"].unique()):
                g = subset[subset["m"] == m].groupby(
                    "lam", as_index=False
                ).agg(
                    rare_cov=("rare_cov", "mean"),
                    cov_sd=("cov_sd", "mean")
                ).sort_values("lam")
                if g.empty:
                    continue
                yerr = g["cov_sd"].fillna(0).to_numpy()
                ax.errorbar(
                    g["lam"], g["rare_cov"], yerr=yerr,
                    marker="o", capsize=2, linewidth=1.5,
                    color=m_colors[m], label=f"m = {m}"
                )

            ax.axhline(1 - ALPHA, color="black", linestyle=":",
                       linewidth=1.2, label=f"Target ({1 - ALPHA:.0%})")
            ax.set_title(f"{dataset} | {model}")
            ax.set_xlabel("Synthetic/rebalancing count (lambda)")
            ax.set_ylabel("Rare-class coverage")
            ax.set_ylim(0, 1.08)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)

    fig.suptitle("Real-data allocation regime: coverage by lambda and m",
                 fontsize=13)
    fig.tight_layout()
    save(fig, "fig7_real_regime_map.png")



# ------------------------------------------------------------
# Figure 8: Real regime with ties broken
# ------------------------------------------------------------

def fig_real_regime_ties_broken(
    csv="real_regime_jitter.csv",
    out="fig8_real_regime_ties_broken.png"
):
    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {"m", "rare_cov", "method"}

    if not required.issubset(d.columns):
        print("Missing required columns:", required - set(d.columns))
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    for name, group in d.groupby("method"):
        ax.plot(
            group["m"],
            group["rare_cov"],
            marker="o",
            label=name
        )

    ax.axhline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        label=f"Target ({1 - ALPHA:.0%})"
    )

    ax.set_xlabel("Minority sample count (m)")
    ax.set_ylabel("Rare-class coverage")
    ax.set_title("Real-data regime comparison")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    save(fig, out)


# ------------------------------------------------------------
# Figure 9: Real allocation
# ------------------------------------------------------------

def fig_real_allocation(
    csv="real_allocation.csv",
    out="fig9_real_allocation.png"
):
    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {"dataset", "method", "rare_cov"}

    if not required.issubset(d.columns):
        print("Missing required columns:", required - set(d.columns))
        return

    pivot = d.pivot_table(
        index="dataset",
        columns="method",
        values="rare_cov",
        aggfunc="mean"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 5),
        width=0.8
    )

    ax.axhline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        label=f"Target ({1 - ALPHA:.0%})"
    )

    ax.set_ylabel("Rare-class coverage")
    ax.set_xlabel("Dataset")
    ax.set_title("Real-data allocation comparison")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    fig = ax.get_figure()
    fig.tight_layout()

    save(fig, out)


# ------------------------------------------------------------
# Figure 10: IEEE-CIS allocation analysis
# ------------------------------------------------------------

def fig_ieee_allocation(
    csv="ieee_allocation.csv",
    out="fig10_ieee_cis_results.png"
):
    """Horizontal bar charts of actual IEEE-CIS allocation results."""

    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {"rho", "rare_cov", "set_size"}

    if not required.issubset(d.columns):
        print("Missing required IEEE columns:", required - set(d.columns))
        return

    d = d.copy()

    for col in ["rho", "rare_cov", "set_size"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")

    if d[["rho", "rare_cov", "set_size"]].isna().any().any():
        print("Invalid numeric values found in:", csv)
        return

    agg_columns = {
        "rare_cov_mean": ("rare_cov", "mean"),
        "rare_cov_sd": ("rare_cov", "std"),
        "set_size_mean": ("set_size", "mean"),
        "set_size_sd": ("set_size", "std"),
        "repetitions": ("rare_cov", "count")
    }

    if "n_cal" in d.columns:
        d["n_cal"] = pd.to_numeric(d["n_cal"], errors="coerce")
        agg_columns["n_cal_mean"] = ("n_cal", "mean")

    s = (
        d.groupby("rho", as_index=False)
        .agg(**agg_columns)
        .sort_values("rho")
        .reset_index(drop=True)
    )

    s[["rare_cov_sd", "set_size_sd"]] = (
        s[["rare_cov_sd", "set_size_sd"]].fillna(0)
    )

    labels = []

    for _, row in s.iterrows():
        label = f"rho = {row['rho']:.2f}"

        if "n_cal_mean" in s.columns:
            label += f" (n_cal = {row['n_cal_mean']:.0f})"

        labels.append(label)

    y = np.arange(len(s))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel A: Rare-class coverage
    axes[0].barh(
        y,
        s["rare_cov_mean"],
        xerr=s["rare_cov_sd"],
        color=C[1],
        height=0.68,
        capsize=4,
        error_kw={"elinewidth": 1.2}
    )

    axes[0].axvline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        linewidth=1.8,
        label=f"Target ({1 - ALPHA:.2f})"
    )

    for i, row in s.iterrows():
        axes[0].text(
            row["rare_cov_mean"] + row["rare_cov_sd"] + 0.012,
            i,
            f"{row['rare_cov_mean']:.3f}",
            va="center",
            fontsize=9
        )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("Rare-class coverage")
    axes[0].set_title("Rare-class coverage")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.2)
    axes[0].set_axisbelow(True)

    # Panel B: Prediction-set size
    axes[1].barh(
        y,
        s["set_size_mean"],
        xerr=s["set_size_sd"],
        color=C[2],
        height=0.68,
        capsize=4,
        error_kw={"elinewidth": 1.2}
    )

    for i, row in s.iterrows():
        axes[1].text(
            row["set_size_mean"] + row["set_size_sd"] + 0.015,
            i,
            f"{row['set_size_mean']:.3f}",
            va="center",
            fontsize=9
        )

    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=9)
    axes[1].invert_yaxis()

    max_set_size = (
        s["set_size_mean"] + s["set_size_sd"]
    ).max()

    axes[1].set_xlim(
        0,
        max(1.0, max_set_size * 1.20)
    )

    axes[1].set_xlabel("Average prediction-set size")
    axes[1].set_title("Prediction-set size")
    axes[1].grid(axis="x", alpha=0.2)
    axes[1].set_axisbelow(True)

    fig.suptitle(
        "IEEE-CIS: Comparison across calibration allocation ratios",
        fontsize=13
    )

    fig.text(
        0.5,
        0.015,
        "Bars show means; error bars show +/- 1 standard deviation "
        "across recorded repetitions.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.94])

    save(fig, out)


# ------------------------------------------------------------
# Figure 11: European Credit Card method comparison
# ------------------------------------------------------------

def fig_creditcard(
    csv="creditcard_result_backup.csv",
    out="fig11_creditcard_results.png"
):
    """Horizontal bar chart using actual Credit Card CSV results."""

    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {"method", "rare_cov"}

    if not required.issubset(d.columns):
        print("Missing Credit Card columns:", required - set(d.columns))
        return

    d = d.copy().reset_index(drop=True)

    values = pd.to_numeric(d["rare_cov"], errors="coerce")

    if values.isna().any():
        print("Invalid rare_cov values found in:", csv)
        return

    labels = d["method"].astype(str).tolist()
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        y,
        values,
        color=C[1],
        height=0.72
    )

    ax.axvline(
        1 - ALPHA,
        color="black",
        linestyle=":",
        linewidth=1.8,
        label=f"Target coverage ({1 - ALPHA:.2f})"
    )

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=10
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()

    ax.set_xlim(0, 1.10)
    ax.set_xlabel("Rare-class coverage", fontsize=11)

    dataset = (
        str(d["dataset"].iloc[0])
        if "dataset" in d.columns
        else "European Credit Card"
    )

    if "m" in d.columns:
        title = f"{dataset} (m = {d['m'].iloc[0]})"
    else:
        title = dataset

    ax.set_title(title, fontsize=13, pad=12)

    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    save(fig, out)


# ------------------------------------------------------------
# Figures 12-16: Individual real-dataset results
# ------------------------------------------------------------

def fig_individual_real_datasets(csv="real_datasets.csv"):
    """
    Generate a separate two-panel graph for each dataset.

    Panel A: Rare-class coverage with 90% target.
    Panel B: Prediction-set size.

    All plotted values come from the supplied CSV.
    """

    d = read(csv)

    if d is None or d.empty:
        print("Missing or empty:", csv)
        return

    required = {
        "dataset",
        "method",
        "rare_cov",
        "set_size"
    }

    if not required.issubset(d.columns):
        print("Missing required columns:", required - set(d.columns))
        return

    d = d.copy()

    d["rare_cov"] = pd.to_numeric(
        d["rare_cov"], errors="coerce"
    )

    d["set_size"] = pd.to_numeric(
        d["set_size"], errors="coerce"
    )

    if d[["rare_cov", "set_size"]].isna().any().any():
        print("Invalid coverage or set_size values in:", csv)
        return

    output_names = {
        "digits9": "fig12_digits9_results.png",
        "cancer_imb": "fig13_cancer_imb_results.png",
        "mammography": "fig14_mammography_results.png",
        "ozone-level-8hr": "fig15_ozone_results.png",
        "pc1": "fig16_pc1_results.png"
    }

    for dataset in d["dataset"].dropna().unique():

        group = d[
            d["dataset"].astype(str) == str(dataset)
        ].copy()

        if group.empty:
            continue

        group = group.reset_index(drop=True)

        labels = group["method"].astype(str).tolist()
        y = np.arange(len(group))

        # Use the actual cov_sd column as coverage error bars.
        if "cov_sd" in group.columns:
            coverage_sd = pd.to_numeric(
                group["cov_sd"],
                errors="coerce"
            ).fillna(0).to_numpy()
        else:
            coverage_sd = np.zeros(len(group))

        coverage = group["rare_cov"].to_numpy()
        set_sizes = group["set_size"].to_numpy()

        colors = [
            C[i % len(C)] for i in range(len(group))
        ]

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14, 5.8)
        )

        # Panel A: Rare-class coverage
        axes[0].barh(
            y,
            coverage,
            xerr=coverage_sd,
            color=colors,
            height=0.68,
            capsize=3,
            error_kw={"elinewidth": 1.1}
        )

        axes[0].axvline(
            1 - ALPHA,
            color="black",
            linestyle=":",
            linewidth=1.8,
            label=f"Target ({1 - ALPHA:.0%})"
        )

        for i, value in enumerate(coverage):
            label_position = min(
                value + coverage_sd[i] + 0.012,
                1.105
            )

            axes[0].text(
                label_position,
                i,
                f"{value:.3f}",
                va="center",
                fontsize=9
            )

        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, 1.15)
        axes[0].set_xlabel("Rare-class coverage")
        axes[0].set_title("Rare-class coverage")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="x", alpha=0.2)
        axes[0].set_axisbelow(True)

        # Panel B: Prediction-set size
        axes[1].barh(
            y,
            set_sizes,
            color=colors,
            height=0.68
        )

        for i, value in enumerate(set_sizes):
            axes[1].text(
                value + 0.015,
                i,
                f"{value:.3f}",
                va="center",
                fontsize=9
            )

        axes[1].set_yticks(y)
        axes[1].set_yticklabels(labels, fontsize=8)
        axes[1].invert_yaxis()

        max_set_size = float(np.max(set_sizes))

        axes[1].set_xlim(
            0,
            max(1.0, max_set_size * 1.20)
        )

        axes[1].set_xlabel("Average prediction-set size")
        axes[1].set_title("Prediction-set size")
        axes[1].grid(axis="x", alpha=0.2)
        axes[1].set_axisbelow(True)

        # Dataset title
        if "m" in group.columns:
            m_value = group["m"].iloc[0]
            title = f"{dataset} (m = {m_value})"
        else:
            title = str(dataset)

        fig.suptitle(
            f"{title}: Comparison across methods",
            fontsize=13
        )

        fig.text(
            0.5,
            0.015,
            "Coverage error bars show recorded cov_sd. "
            "Prediction-set sizes show recorded values.",
            ha="center",
            fontsize=9
        )

        fig.tight_layout(rect=[0, 0.06, 1, 0.94])

        output = output_names.get(
            str(dataset).lower(),
            f"fig_{str(dataset).lower()}_results.png"
        )

        save(fig, output)


# ------------------------------------------------------------
# Main execution
# ------------------------------------------------------------

def run(quick=False):

    if quick:
        fig_rule(
            "rule_vs_baselines_quick.csv",
            "fig4_rule_vs_baselines_quick.png"
        )

        fig_real(
            "real_datasets_quick.csv",
            "fig6_real_datasets_quick.png"
        )

        fig_real_allocation(
            "real_allocation_quick.csv",
            "fig9_real_allocation_quick.png"
        )

    else:
        for f in (
            fig_min_size,
            fig_regime_map,
            fig_leakage,
            fig_rule,
            fig_small_m,
            fig_real,
            fig_real_regime,
            fig_real_allocation
        ):
            f()

        fig_real_regime_ties_broken()

    # Individual dataset graphs.
    fig_ieee_allocation()
    fig_creditcard()
    fig_individual_real_datasets()


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    run(quick=quick)
