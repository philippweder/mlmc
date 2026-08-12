import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import logging

from mlmc.utils.paths import project_root
from mlmc.utils.plot import set_plot_style, save_figure, NATURE, STYLES, LINEWIDTH_SIZE

ROOT = project_root(__file__)
DATA_DIR = ROOT / "data" / "asian_option"
PLOT_DIR = ROOT / "plots" / "asian_option"
FIGURE_DIR = ROOT / "docs" / "figures"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def main(
    nsteps_coarse: int,
    style: str = NATURE,
    usetex: bool = False,
    png: bool = False,
) -> None:

    df = pd.read_csv(DATA_DIR / f"nsamp_variation_nsteps_coarse={nsteps_coarse}.csv")
    bias = df["bias"]
    var = df["variance_coarse"]
    var_diff = df["variance_diff"]

    bias_trend = bias.iloc[0] * np.sqrt(df["nsamp"].iloc[0]) / np.sqrt(df["nsamp"])
    var_trend = var.iloc[0] * df["nsamp"].iloc[0] / df["nsamp"]

    set_plot_style(style, usetex)
    fig_bias, ax_bias = plt.subplots(
        1, 1, figsize=LINEWIDTH_SIZE, layout="constrained", sharex=True
    )
    ax_bias.loglog(
        df["nsamp"],
        bias_trend,
        label=r"$\mathcal{O}(N^{-1/2})$",
        linestyle="--",
        color="black",
    )
    ax_bias.loglog(
        df["nsamp"],
        bias,
        label=r"$|\hat{\mu}_h - \hat{\mu}_{h/2}|$",
        marker="o",
    )
    # ax_bias.set_xlim(df["nsamp"].min(), df["nsamp"].max())
    ax_bias.set_xlabel("number of samples $N$")
    h, l = ax_bias.get_legend_handles_labels()
    h = h[1:] + [h[0]]
    l = l[1:] + [l[0]]
    ax_bias.legend(h, l, loc="best")

    save_figure(fig_bias, "asian_nsamp_variation_bias", PLOT_DIR, FIGURE_DIR if png else None)

    fig_var = plt.figure(figsize=LINEWIDTH_SIZE, layout="constrained")
    ax_var = fig_var.subplots(1, 1)
    ax_var.loglog(
        df["nsamp"],
        var_trend,
        label=r"$\mathcal{O}(N^{-1})$",
        linestyle="--",
        color="black",
    )
    ax_var.loglog(df["nsamp"], var, label=r"$\mathbb{V}[\hat{\mu}_h]$", marker="o")
    ax_var.loglog(
        df["nsamp"],
        var_diff,
        label=r"$\mathbb{V}[\hat{\mu}_h - \hat{\mu}_{h/2}]$",
        marker="o",
    )
    ax_var.set_ylim(None, 1e1)
    ax_var.set_xlabel("number of samples $N$")
    h, l = ax_var.get_legend_handles_labels()
    h = h[1:] + [h[0]]
    l = l[1:] + [l[0]]
    ax_var.legend(h, l, loc="best", ncols=3, fontsize=8)

    save_figure(fig_var, "asian_nsamp_variation_variance", PLOT_DIR, FIGURE_DIR if png else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script to analyze the variation of the number of samples."
    )
    parser.add_argument(
        "--nsteps_coarse", type=int, default=1000, help="Number of coarse time steps"
    )
    parser.add_argument(
        "--style", type=str, default=NATURE, choices=STYLES, help="Plot style"
    )
    parser.add_argument(
        "--usetex", action="store_true", help="Use LaTeX for text rendering"
    )
    parser.add_argument(
        "--png", action="store_true", help="Also write a PNG copy to docs/figures"
    )
    args = parser.parse_args()

    main(args.nsteps_coarse, args.style, args.usetex, args.png)
