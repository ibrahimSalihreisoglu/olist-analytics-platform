"""Experiment design helpers: sample size, simulated power, uncertainty.

Scenario: orders the model flags as high delay-risk get a proactive message
(e.g. updated delivery estimate + apology voucher). Primary metric: share of
bad reviews (score <= 2). Control = no message.
"""
import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest


def sample_size_per_arm(p_base: float, relative_reduction: float, alpha=0.05, power=0.80) -> int:
    """Orders needed in EACH arm to detect a relative reduction of the bad-review rate."""
    p_treat = p_base * (1 - relative_reduction)
    es = proportion_effectsize(p_base, p_treat)
    n = NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power, alternative="two-sided")
    return int(np.ceil(n))


def simulate_power(p_base: float, relative_reduction: float, n_per_arm: int,
                   n_sims=2000, alpha=0.05, seed=42) -> float:
    """Empirical power: share of simulated experiments that reach p < alpha."""
    rng = np.random.default_rng(seed)
    p_treat = p_base * (1 - relative_reduction)
    hits = 0
    for _ in range(n_sims):
        x_c = rng.binomial(n_per_arm, p_base)
        x_t = rng.binomial(n_per_arm, p_treat)
        _, p = proportions_ztest([x_t, x_c], [n_per_arm, n_per_arm])
        hits += p < alpha
    return hits / n_sims


def bootstrap_ci_diff(x_t, n_t, x_c, n_c, n_boot=5000, seed=42, level=0.95):
    """Bootstrap CI for (treatment rate - control rate)."""
    rng = np.random.default_rng(seed)
    t = rng.binomial(n_t, x_t / n_t, n_boot) / n_t
    c = rng.binomial(n_c, x_c / n_c, n_boot) / n_c
    lo, hi = np.quantile(t - c, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
