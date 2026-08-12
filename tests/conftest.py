"""
Shared helpers for the test suite.

The tests check the estimators against quantities that are known in closed
form, or against each other, rather than against stored numbers. Every test
fixes the random seed so that failures are reproducible.
"""

import numpy as np
from scipy.stats import norm

from mlmc.core.sde import batch_simulate_path

SEED = 9434


def black_scholes_call(
    S0: float, K: float, r: float, sigma: float, T: float
) -> float:
    """
    Closed-form Black-Scholes price of a European call option.

    This is the ground truth the Monte Carlo pricer is checked against, for
    the same geometric Brownian motion the SDE module simulates.
    """
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def european_call_mc(nsamp: int, h: float, S0: float, K: float,
                     r: float, sigma: float, T: float) -> tuple:
    """
    Price a European call by standard Monte Carlo on the same Euler-Maruyama
    paths the rest of the package uses.

    The European payoff only depends on the terminal value, so it is defined
    here rather than in mlmc.core.options: the report covers Asian and barrier
    options, and this exists purely as a check against a closed-form price.

    Returns:
    tuple: the estimated price and its standard error.
    """
    nsteps = int(T / h)
    S = np.zeros((nsamp, nsteps + 1))
    S[:, 0] = S0
    dW = np.random.standard_normal((nsamp, nsteps))
    S = batch_simulate_path(S, r, h, sigma, dW, nsteps, nsamp)

    payoffs = np.maximum(S[:, -1] - K, 0.0) * np.exp(-r * T)
    return float(np.mean(payoffs)), float(np.std(payoffs, ddof=1) / np.sqrt(nsamp))
