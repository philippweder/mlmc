"""
Checks on the estimators that have no closed-form reference: the two-level
estimator against standard Monte Carlo, the level coupling that makes the
multilevel method work at all, and importance sampling at a high strike.
"""

import numpy as np

from mlmc.core.estimators import (
    coarse_fine_mc,
    ic_mc,
    standard_mc,
    two_level_mc,
)
from mlmc.core.options import AsianOption

from conftest import SEED

H_COARSE = 0.2


def test_two_level_agrees_with_standard_mc():
    """
    The two-level estimator and standard Monte Carlo target the same quantity
    and must agree within their combined standard errors.

    Both estimate E[Y_{h/2}]: the two-level estimator as a coarse estimate at
    h plus a correction, standard Monte Carlo directly at h/2.
    """
    np.random.seed(SEED)
    option = AsianOption()

    two_level = two_level_mc(20_000, 20_000, H_COARSE, option)
    standard = standard_mc(20_000, H_COARSE / 2, option)

    difference = abs(two_level["esp"] - standard["esp"])
    combined_stderr = np.sqrt(two_level["var"] + standard["var"])

    assert difference < 3 * combined_stderr, (
        f"two-level {two_level['esp']:.6f} and standard {standard['esp']:.6f} "
        f"differ by {difference / combined_stderr:.1f} combined standard errors"
    )


def test_level_coupling_reduces_the_difference_variance():
    """
    The coarse and fine paths within a level share their Brownian increments,
    so the correction term has a far smaller variance than the fine estimator
    itself. This coupling is what the multilevel method depends on; without it
    there is no saving to be had.
    """
    np.random.seed(SEED)
    result = coarse_fine_mc(20_000, H_COARSE, AsianOption())

    assert result["var_diff"] < 0.1 * result["var_fine"], (
        f"difference variance {result['var_diff']:.3e} is not much smaller "
        f"than the fine-level variance {result['var_fine']:.3e}"
    )


def test_importance_sampling_reduces_variance_at_a_high_strike():
    """
    At a strike well above the initial price, paths finishing in the money are
    rare and the plain estimator has a poor relative accuracy. Shifting the
    drift and reweighting by the likelihood ratio must reduce the variance
    while leaving the estimate unchanged.
    """
    np.random.seed(SEED)
    option = AsianOption(K=1.5)

    plain = standard_mc(50_000, 0.01, option)
    shifted = ic_mc(50_000, 0.01, option, 10 * option.r)

    assert shifted["var"] < plain["var"], (
        f"importance sampling variance {shifted['var']:.3e} is not below "
        f"the plain variance {plain['var']:.3e}"
    )

    difference = abs(shifted["esp"] - plain["esp"])
    combined_stderr = np.sqrt(shifted["var"] + plain["var"])
    assert difference < 3 * combined_stderr, (
        "importance sampling changed the estimate, so the likelihood ratio "
        "is not correcting for the shifted drift"
    )


def test_plain_monte_carlo_misses_the_rare_event_entirely():
    """
    Pushed further out, to a strike twice the initial price, the plain
    estimator never observes a single payoff in 50,000 paths and returns
    exactly zero with zero estimated variance, which would read as a
    converged answer. Importance sampling still returns a positive price.

    This is the case that motivates the technique, so it is worth pinning
    down rather than leaving as a remark in the report.
    """
    np.random.seed(SEED)
    option = AsianOption(K=2.0)

    plain = standard_mc(50_000, 0.01, option)
    shifted = ic_mc(50_000, 0.01, option, 10 * option.r)

    assert plain["esp"] == 0.0 and plain["var"] == 0.0
    assert shifted["esp"] > 0.0
