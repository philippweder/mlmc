"""
Check the path simulation against a price that is known exactly.

Everything else in this package is built on batch_simulate_path and on payoffs
evaluated over those paths. The Asian and barrier prices the report computes
have no closed form, so they cannot be checked directly. A European call on the
same geometric Brownian motion does have one, which makes this the only test
here that compares against ground truth rather than against another estimator.
"""

import numpy as np

from conftest import SEED, black_scholes_call, european_call_mc

S0, K, R, SIGMA, T = 1.0, 1.0, 0.05, 0.2, 1.0


def test_standard_mc_agrees_with_black_scholes():
    """
    A European call priced by Monte Carlo lies within three standard errors of
    the Black-Scholes price.

    At h = 0.01 the Euler-Maruyama discretisation bias is well below the Monte
    Carlo standard error at this sample count, so the three-sigma band is
    dominated by sampling error and the test is not silently checking the bias.
    """
    np.random.seed(SEED)
    estimate, stderr = european_call_mc(200_000, 0.01, S0, K, R, SIGMA, T)
    exact = black_scholes_call(S0, K, R, SIGMA, T)

    assert abs(estimate - exact) < 3 * stderr, (
        f"MC price {estimate:.6f} is {abs(estimate - exact) / stderr:.1f} "
        f"standard errors from the Black-Scholes price {exact:.6f}"
    )
