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
    nsamp: int, style: str = NATURE, usetex: bool = False, png: bool = False
) -> None:

    df = pd.read_csv(DATA_DIR / f"h_variation_nsamp={nsamp}.csv")
    bias = df["bias"]
    var = df["variance_coarse"]

    bias_trend_one = bias.iloc[0] * df["h"] / df["h"].iloc[0]
    var_trend = var.iloc[-1] * np.ones_like(df["h"])

    set_plot_style(style, usetex)
    fig_bias, ax_bias = plt.subplots(
        1, 1, figsize=LINEWIDTH_SIZE, layout="constrained", sharex=True
    )
    ax_bias.loglog(
        df["h"],
        bias_trend_one,
        label="$\mathcal{O}(h)$",
        linestyle="--",
        color="black",
    )
    ax_bias.loglog(
        df["h"],
        bias,
        label=r"$|\hat{\mu}_h - \hat{\mu}_{h/2}|$",
        marker="o",
    )
    h, l = ax_bias.get_legend_handles_labels()
    h = [h[1], h[0]]
    l = [l[1], l[0]]
    ax_bias.legend(h, l, loc="best")
    ax_bias.set_xlabel("time step size $h$")

    save_figure(fig_bias, "asian_h_variation_bias", PLOT_DIR, FIGURE_DIR if png else None)

    fig_var, ax_var = plt.subplots(
        1, 1, figsize=LINEWIDTH_SIZE, layout="constrained", sharex=True
    )

    ax_var.loglog(
        df["h"],
        var_trend,
        label=r"$\mathcal{O}(1)$",
        linestyle="--",
        color="black",
    )
    ax_var.loglog(df["h"], var, label=r"$\mathbb{V}[Y_h]$", marker="o")
    ax_var.set_xlabel("time step size $h$")
    ax_var.set_ylim(1e-7, 1e-5)
    h, l = ax_var.get_legend_handles_labels()
    h = [h[1], h[0]]
    l = [l[1], l[0]]
    ax_var.legend(h, l, loc="best")

    save_figure(fig_var, "asian_h_variation_variance", PLOT_DIR, FIGURE_DIR if png else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script to analyze the variation of the time step."
    )
    parser.add_argument("--nsamp", type=int, default=10000, help="Number of samples")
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

    main(args.nsamp, args.style, args.usetex, args.png)
