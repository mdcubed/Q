"""Tests for the BAR estimator used by the non-equilibrium FEP analysis.

The forward and reverse switching work distributions of a process satisfy the Crooks
fluctuation theorem, P_f(W) / P_r(-W) = exp(beta * (W - dF)). For Gaussian works of equal
variance sigma^2 this fixes the means to mu_f = dF + sigma^2/2 (forward) and
mu_r = -dF + sigma^2/2 (reverse), so BAR should recover the known dF. Working in kT units
(beta = 1) keeps the synthetic data unit-agnostic.
"""

import numpy as np
import pytest

from QligFEP.analyze_neq import bar_delta_f, work_overlap


def crooks_consistent_works(true_dF, sigma, n, seed):
    rng = np.random.default_rng(seed)
    work_forward = rng.normal(true_dF + sigma**2 / 2, sigma, n)
    work_reverse = rng.normal(-true_dF + sigma**2 / 2, sigma, n)
    return work_forward, work_reverse


@pytest.mark.parametrize("true_dF", [-5.0, 0.0, 2.5, 8.0])
def test_bar_recovers_known_free_energy(true_dF):
    work_forward, work_reverse = crooks_consistent_works(true_dF, sigma=2.0, n=5000, seed=1)
    estimate = bar_delta_f(work_forward, work_reverse, beta=1.0)
    assert estimate == pytest.approx(true_dF, abs=0.2)


def test_bar_is_antisymmetric_in_swapping_directions():
    work_forward, work_reverse = crooks_consistent_works(3.0, sigma=2.0, n=5000, seed=2)
    forward = bar_delta_f(work_forward, work_reverse, beta=1.0)
    # Swapping forward<->reverse must flip the sign of the estimated free energy.
    reverse = bar_delta_f(work_reverse, work_forward, beta=1.0)
    assert forward == pytest.approx(-reverse, abs=1e-6)


def test_overlap_high_for_identical_distributions():
    rng = np.random.default_rng(4)
    # Wf and -Wr drawn from the same distribution -> near-complete overlap.
    work_forward = rng.normal(0.0, 1.0, 4000)
    work_reverse = -rng.normal(0.0, 1.0, 4000)
    assert work_overlap(work_forward, work_reverse) > 0.8


def test_bar_raises_without_both_directions():
    with pytest.raises(ValueError):
        bar_delta_f([], [1.0, 2.0], beta=1.0)


def test_bar_equal_counts_bitwise_identical_with_and_without_count_correction():
    """F4 acceptance: when n_F == n_R, M = ln(n_F/n_R) = 0 is bitwise-unchanged."""
    work_forward, work_reverse = crooks_consistent_works(2.5, sigma=2.0, n=500, seed=11)
    df_on = bar_delta_f(work_forward, work_reverse, beta=1.0, count_correction=True)
    df_off = bar_delta_f(work_forward, work_reverse, beta=1.0, count_correction=False)
    assert df_on == df_off


def test_bar_unbalanced_counts_matches_exact_bar_and_legacy_opt_out():
    """F4 acceptance: for n_F != n_R, count_correction=True matches exact BAR (solve_bar / pymbar)."""
    from scipy.stats import norm

    from QligFEP.analyze_neq import KB_KCAL
    from QligFEP.qabfe.analysis import solve_bar

    true_df = 3.0
    sigma = 2.0
    var = sigma**2
    n_f, n_r = 2000, 400
    a = true_df + var / 2.0
    q_f = (np.arange(n_f) + 0.5) / n_f
    q_r = (np.arange(n_r) + 0.5) / n_r
    wf_kt = a + sigma * norm.ppf(q_f)
    wr_kt = (var - a) + sigma * norm.ppf(q_r)

    df_on = bar_delta_f(wf_kt, wr_kt, beta=1.0, count_correction=True)
    df_off = bar_delta_f(wf_kt, wr_kt, beta=1.0, count_correction=False)

    # Count-corrected BAR recovers true_df; legacy off-mode is biased for n_F != n_R
    assert df_on == pytest.approx(true_df, abs=0.02)
    assert abs(df_off - true_df) > 0.5

    # Cross-check against qabfe.analysis.solve_bar (exact log-space BAR with M = ln(n_F/n_R))
    T = 298.15
    kt = KB_KCAL * T
    wf_kcal = wf_kt * kt
    wr_kcal = wr_kt * kt
    df_qabfe, _ = solve_bar(wf_kcal, wr_kcal, temperature=T)
    df_neq_kcal = bar_delta_f(wf_kcal, wr_kcal, beta=1.0 / kt, count_correction=True)
    assert df_neq_kcal == pytest.approx(df_qabfe, abs=1e-7)

    # Cross-check against pymbar if installed
    try:
        from pymbar.other_estimators import bar as pymbar_bar
    except ImportError:
        pymbar_bar = None
    if pymbar_bar is not None:
        res_pm = pymbar_bar(wf_kt, wr_kt)
        df_pm = float(res_pm["Delta_f"]) if isinstance(res_pm, dict) else float(res_pm[0])
        assert df_on == pytest.approx(df_pm, abs=1e-7)
