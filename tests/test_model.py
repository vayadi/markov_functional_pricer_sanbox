"""Validation suite: run with `pytest -q tests` after building the module."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
_local = os.path.join(HERE, "..", "python")
if any(f.startswith("_mfm") for f in os.listdir(os.path.join(_local, "mfmodel"))):
    sys.path.insert(0, _local)  # in-place CMake build; otherwise use the pip-installed package
sys.path.insert(0, HERE)

import mfmodel as mf  # noqa: E402
from mfmodel.simulate import simulate_paths  # noqa: E402
from reference import bs_lattice, bs_price  # noqa: E402

S0, R, Q = 100.0, 0.04, 0.015
TIMES = [0.25 * i for i in range(1, 13)]


def skew_surface():
    """Index-style SVI surface (no butterfly/calendar arbitrage on [-1.5, 1])."""
    sl = []
    for T in [0.25, 0.5, 1, 2, 3]:
        atm = 0.04 * T + 0.002 * math.sqrt(T)
        sl.append(mf.SviSlice(T, atm * 0.6, 0.10 * math.sqrt(T), -0.7, 0.05, 0.15 * math.sqrt(T)))
    return mf.VolSurface(sl)


@pytest.fixture(scope="module")
def flat_models():
    surf = mf.flat_surface(0.25)
    return {mode: mf.build_model(surf, S0, TIMES, R, Q, mode=mode) for mode in ("bass", "exact", "terminal")}


@pytest.fixture(scope="module")
def skew_models():
    surf = skew_surface()
    return surf, {mode: mf.build_model(surf, S0, TIMES, R, Q, mode=mode) for mode in ("bass", "exact")}


# ------------------------------------------------------------------ primitives
def test_norm_inv_roundtrip():
    from scipy.stats import norm
    for p in [1e-300, 1e-20, 1e-8, 0.01, 0.3, 0.5, 0.7, 0.99]:
        assert abs(mf.norm_inv(p) - norm.ppf(p)) < 1e-12 * max(1, abs(norm.ppf(p)))


def test_gaussian_kernel_exact_for_cubics():
    # E[g(x + sZ)] for a cubic g is reproduced exactly by cubic Hermite pieces
    # up to the slope approximation; with a fine grid the error is tiny.
    ys = np.linspace(-12, 12, 2001)
    g = 1 + 0.5 * ys - 0.2 * ys**2 + 0.01 * ys**3
    xs = [-1.0, 0.0, 0.7]
    s = 0.8
    out = mf.gaussian_expectation(ys.tolist(), g.tolist(), xs, s)
    exact = [1 + 0.5 * x - 0.2 * (x * x + s * s) + 0.01 * (x**3 + 3 * x * s * s) for x in xs]
    assert np.max(np.abs(np.array(out) - exact)) < 1e-8


def test_gaussian_kernel_jump():
    # Indicator 1{y > 0.3} via a repeated node: E = P(x + sZ > 0.3).
    from scipy.stats import norm
    ys = [-10, 0.3, 0.3, 10]
    g = [0, 0, 1, 1]
    out = mf.gaussian_expectation(ys, g, [0.0, 0.5], 0.4, interp=mf.Interpolation.Linear)
    assert abs(out[0] - norm.sf(0.3 / 0.4)) < 1e-12
    assert abs(out[1] - norm.sf(-0.2 / 0.4)) < 1e-12


def test_svi_fit_recovers_parameters():
    true = mf.SviSlice(1.0, 0.02, 0.1, -0.6, 0.05, 0.2)
    k = np.linspace(-0.8, 0.5, 25)
    iv = np.sqrt([true.w(x) for x in k])
    fit = mf.fit_svi(1.0, k, iv)
    assert np.max(np.abs(np.sqrt([fit.w(x) for x in k]) - iv)) < 1e-6


# ------------------------------------------------------------------ Black-Scholes limit
@pytest.mark.parametrize("mode", ["bass", "exact", "terminal"])
def test_flat_vol_europeans(flat_models, mode):
    # Compare in implied-vol terms: |model vol - 25%| < 0.5bp, OTM options.
    m = flat_models[mode]
    for d in (1, 4, 12):
        T, F, D = TIMES[d - 1], m.forwards[d - 1], m.discounts[d - 1]
        for K in (60, 80, 100, 120, 150):
            call = K >= F
            px = mf.price_european(m, d, K, call)
            assert abs(px - bs_price(S0, K, T, R, Q, 0.25, call)) < 2e-3
            assert abs(mf.implied_vol(px, F, K, T, D, call) - 0.25) < 0.5e-4, (mode, d, K)


@pytest.mark.parametrize("mode", ["bass", "exact", "terminal"])
def test_flat_vol_bermudan(flat_models, mode):
    ref = bs_lattice(S0, R, Q, 0.25, TIMES, lambda S: np.maximum(100 - S, 0), exercise=[True] * 12)
    px = mf.price_bermudan(flat_models[mode], 100.0, False, [True] * 12).price
    assert abs(px - ref) < 2e-3


@pytest.mark.parametrize("mode", ["bass", "exact"])
def test_flat_vol_discrete_barrier(flat_models, mode):
    ref = bs_lattice(S0, R, Q, 0.25, TIMES, lambda S: np.maximum(100 - S, 0),
                     knock=lambda S: S <= 80.0, anchor=80.0, dy=0.00075)
    px = mf.price_barrier_knockout(flat_models[mode], 100.0, False, 80.0, False, [True] * 12)
    assert abs(px - ref) < 3e-4


# ------------------------------------------------------------------ smile
def test_surface_is_arbitrage_free():
    assert skew_surface().arbitrage_report(-1.5, 1.0, 401) == []


@pytest.mark.parametrize("mode,tol_bp", [("bass", 1.0), ("exact", 0.5)])
def test_smile_repricing_all_dates(skew_models, mode, tol_bp):
    surf, models = skew_models
    m = models[mode]
    for d in range(1, 13):
        T, F = TIMES[d - 1], m.forwards[d - 1]
        ks = np.linspace(-0.5, 0.3, 9) * math.sqrt(T)
        iv = mf.model_smile(m, d, F * np.exp(ks))
        mkt = np.array([surf.implied_vol(T, k) for k in ks])
        assert np.max(np.abs(iv - mkt)) * 1e4 < tol_bp, (mode, d)


def test_bass_is_martingale_and_exact_is_not(skew_models):
    _, models = skew_models
    rb, re = models["bass"].report, models["exact"].report
    assert max(rb.martingale_rms) < 1e-6
    assert max(abs(e) for e in rb.mean_error) < 1e-6
    assert all(rb.converged)
    assert max(re.martingale_rms) > 1e-3  # Gaussian copula drift on a skewed surface


def test_forwards_are_martingale_conditional(skew_models):
    # E[S_{T_{d+1}} | x_d] = S_{T_d} * F_{d+1}/F_d at every node (Bass).
    _, models = skew_models
    m = models["bass"]
    for d in (1, 5, 11):
        nxt = np.asarray(m.asset_grid(d + 1)) / m.forwards[d]
        cond = np.asarray(m.expectation(d + 1, nxt.tolist(), d))
        cur = np.asarray(m.asset_grid(d)) / m.forwards[d - 1]
        mid = slice(len(cur) // 10, -len(cur) // 10)  # skip +-8 sd extremes
        # Absolute error in units of the forward (Y ~ 1 in the body).
        assert np.max(np.abs(cond[mid] - cur[mid])) < 1e-5


def test_put_call_parity(skew_models):
    _, models = skew_models
    m = models["bass"]
    for d in (3, 12):
        F, D = m.forwards[d - 1], m.discounts[d - 1]
        for K in (70, 100, 130):
            c = mf.price_european(m, d, K, True)
            p = mf.price_european(m, d, K, False)
            assert abs(c - p - D * (F - K)) < 1e-6 * F


def test_bermudan_bounds(skew_models):
    _, models = skew_models
    m = models["bass"]
    res = mf.price_bermudan(m, 100.0, False, [True] * 12)
    assert res.european <= res.price <= 100.0
    # Exercise boundary of a put is below the strike.
    b = np.array(res.exercise_boundary[:-1])
    assert np.all(b[~np.isnan(b)] < 100.0)


def test_barrier_lattice_matches_model_monte_carlo(skew_models):
    """Backward induction vs forward simulation of the same calibrated model."""
    _, models = skew_models
    m = models["bass"]
    S = simulate_paths(m, 400_000, seed=7)
    alive = np.all(S > 75.0, axis=1)
    pay = np.where(alive, np.maximum(100.0 - S[:, -1], 0.0), 0.0) * m.discounts[-1]
    mc = pay.mean()
    se = pay[: len(pay) // 2].std() / math.sqrt(len(pay) / 2) / math.sqrt(2)
    lat = mf.price_barrier_knockout(m, 100.0, False, 75.0, False, [True] * 12)
    assert abs(lat - mc) < 4 * se + 2e-3, (lat, mc, se)


def test_spline_slices_from_market_quotes():
    """Raw quotes (k, vol) per expiry -> SplineSlice surface -> Bass model."""
    svi = skew_surface()
    expiries = [0.25, 0.5, 1.0, 2.0]
    slices = []
    for T in expiries:
        k = np.linspace(-1.2, 0.8, 41)
        w = [svi.total_var(T, x) for x in k]
        slices.append(mf.SplineSlice(T, k.tolist(), w))
    surf = mf.VolSurface(slices)
    m = mf.build_model(surf, S0, expiries, R, Q)
    assert all(m.report.converged)
    for d, T in enumerate(expiries, start=1):
        F = m.forwards[d - 1]
        ks = np.linspace(-0.4, 0.25, 7) * math.sqrt(T)
        iv = mf.model_smile(m, d, F * np.exp(ks))
        mkt = np.array([surf.implied_vol(T, x) for x in ks])
        assert np.max(np.abs(iv - mkt)) * 1e4 < 1.0
