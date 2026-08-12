"""
Checks on the multilevel machinery: that the per-level variance actually
decays, that the pilot run turns that decay into a sensible number of levels,
and that the Asian and barrier options behave as differently as the report
says they do.
"""

import numpy as np
import pytest

from mlmc.core.helpers import compute_optimal_samps, mlmc_pilot
from mlmc.core.options import AsianOption, BarrierOption

from conftest import SEED

H_COARSE = 0.2
NLEVELS_PILOT = 5
NSAMP_PILOT = 5_000


@pytest.fixture(scope="module")
def asian_pilot():
    np.random.seed(SEED)
    return mlmc_pilot(NLEVELS_PILOT, NSAMP_PILOT, H_COARSE, AsianOption())


@pytest.fixture(scope="module")
def barrier_pilot():
    np.random.seed(SEED)
    return mlmc_pilot(NLEVELS_PILOT, NSAMP_PILOT, H_COARSE, BarrierOption())


def test_variance_decays_with_level(asian_pilot):
    """
    The per-level difference variance decays monotonically for the Asian
    option, and the fitted decay rate is positive.
    """
    variances = np.asarray(asian_pilot["variances"])

    assert np.all(np.diff(variances) < 0), (
        f"per-level variances are not decreasing: {variances}"
    )
    assert asian_pilot["beta"] > 0, (
        f"fitted decay rate beta = {asian_pilot['beta']:.3f} is not positive"
    )


def test_pilot_run_selects_a_sensible_number_of_levels(asian_pilot):
    """
    For a fixed seed and target accuracy, the pilot estimates feed the
    complexity theorem and produce a level count in the expected range, with
    sample sizes that shrink as the levels get finer.
    """
    optimal_nlevels, optimal_nsamps = compute_optimal_samps(
        asian_pilot["E0"],
        asian_pilot["V0"],
        eps=1e-3,
        alpha=asian_pilot["alpha"],
        beta=asian_pilot["beta"],
    )

    assert 1 <= optimal_nlevels <= 8, (
        f"pilot selected {optimal_nlevels} levels for eps = 1e-3"
    )
    assert len(optimal_nsamps) == optimal_nlevels + 1
    assert all(n >= 1 for n in optimal_nsamps)
    assert optimal_nsamps[0] > optimal_nsamps[-1], (
        "the coarsest level should carry the most samples"
    )


def test_barrier_variance_decays_more_slowly_than_asian(
    asian_pilot, barrier_pilot
):
    """
    The report's central negative result: the barrier payoff is discontinuous,
    so coupled coarse and fine paths often land on opposite sides of the
    barrier and their difference does not shrink nearly as fast. That is why
    the multilevel saving is much weaker for the barrier option.
    """
    assert barrier_pilot["beta"] < 1.0 < asian_pilot["beta"], (
        f"expected the barrier decay rate ({barrier_pilot['beta']:.3f}) to be "
        f"well below the Asian one ({asian_pilot['beta']:.3f})"
    )
