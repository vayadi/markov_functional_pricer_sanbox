"""Markov functional model for a single asset, calibrated to an implied vol surface.

The numerical core is C++ (module ``_mfm``); this package adds convenience
constructors, an SVI slice fitter and smile diagnostics.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from ._mfm import (  # noqa: F401
    BermudanResult,
    CalibrationMode,
    CalibrationReport,
    Extrapolation,
    Interpolation,
    MarginalQuantile,
    MarkovFunctionalModel,
    ModelConfig,
    SmileSlice,
    SplineSlice,
    SviSlice,
    VolSurface,
    black_implied_total_var,
    black_price,
    gaussian_expectation,
    norm_inv,
    price_barrier_knockout,
    price_bermudan,
    price_european,
)

__all__ = [
    "build_model", "flat_surface", "fit_svi", "model_smile", "implied_vol",
    "MarkovFunctionalModel", "ModelConfig", "CalibrationMode", "VolSurface",
    "SviSlice", "SplineSlice", "price_european", "price_bermudan", "price_barrier_knockout",
]


def build_model(
    surface: VolSurface,
    spot: float,
    times: Sequence[float],
    rate: float = 0.0,
    div_yield: float = 0.0,
    mode: str = "bass",
    mean_reversion: float = 0.0,
    calib_log_moneyness: Sequence[float] | None = None,
    n_grid: int = 801,
    z_max: float = 8.0,
    forwards: Sequence[float] | None = None,
    discounts: Sequence[float] | None = None,
) -> MarkovFunctionalModel:
    """Build and calibrate a model on the given date schedule.

    mode: "bass" (martingale, exact on every slice; default), "terminal"
    (classic single-functional MF, exact on the last slice and one strike per
    date) or "exact" (Gaussian copula: exact slices, not a martingale).

    Forwards/discounts default to flat continuous ``rate`` and ``div_yield``;
    pass them explicitly to use your own curves.
    """
    t = np.asarray(times, dtype=float)
    F = np.asarray(forwards, float) if forwards is not None else spot * np.exp((rate - div_yield) * t)
    D = np.asarray(discounts, float) if discounts is not None else np.exp(-rate * t)
    cfg = ModelConfig()
    cfg.n_grid = int(n_grid)
    cfg.z_max = float(z_max)
    cfg.mode = {"bass": CalibrationMode.Bass,
                "terminal": CalibrationMode.TerminalFunctional,
                "exact": CalibrationMode.ExactMarginals}[mode.lower()]
    cfg.mean_reversion = float(mean_reversion)
    if calib_log_moneyness is not None:
        cfg.calib_log_moneyness = [float(k) for k in calib_log_moneyness]
    return MarkovFunctionalModel(surface, float(spot), t.tolist(), F.tolist(), D.tolist(), cfg)


def flat_surface(vol: float, expiries: Iterable[float] = (0.25, 1.0, 5.0, 30.0)) -> VolSurface:
    """Black-Scholes surface (SVI with b = 0)."""
    return VolSurface([SviSlice(T, vol * vol * T, 0.0, 0.0, 0.0, 0.1) for T in expiries])


def implied_vol(price: float, F: float, K: float, T: float, discount: float, is_call: bool) -> float:
    w = black_implied_total_var(price / discount, F, K, is_call)
    return math.sqrt(w / T) if w == w else float("nan")


def model_smile(model: MarkovFunctionalModel, d: int, strikes: Sequence[float]) -> np.ndarray:
    """Model implied vols at date index d (1-based) for the given strikes (OTM options)."""
    T = model.times[d - 1]
    F = model.forwards[d - 1]
    D = model.discounts[d - 1]
    out = []
    for K in strikes:
        call = K >= F
        px = price_european(model, d, float(K), call)
        out.append(implied_vol(px, F, float(K), T, D, call))
    return np.array(out)


def fit_svi(T: float, k: Sequence[float], iv: Sequence[float], weights: Sequence[float] | None = None) -> SviSlice:
    """Least-squares raw-SVI fit to implied vols at log-moneyness k = ln(K/F).

    Uses the Zeliade quasi-explicit split: for fixed (m, sigma) the problem is
    linear in (a, b*rho, b); the outer 2-D search is Nelder-Mead.
    """
    from scipy.optimize import minimize

    k = np.asarray(k, float)
    w_mkt = np.asarray(iv, float) ** 2 * T
    wts = np.ones_like(k) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(wts)

    def inner(m, sig):
        y = (k - m) / sig
        z = np.sqrt(y * y + 1)
        A = np.column_stack([np.ones_like(k), sig * y, sig * z]) * sw[:, None]
        coef, *_ = np.linalg.lstsq(A, w_mkt * sw, rcond=None)
        a, c, d = coef  # w = a + c*y*sig + d*z*sig, with c = b*rho, d = b
        d = max(d, 1e-10)
        c = float(np.clip(c, -0.999 * d, 0.999 * d))
        a = max(a, -d * sig * math.sqrt(1 - (c / d) ** 2) + 1e-12)
        return a, d, c / d

    def obj(p):
        m, ls = p
        sig = math.exp(ls)
        a, b, rho = inner(m, sig)
        model = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig * sig))
        return float(np.sum(wts * (model - w_mkt) ** 2))

    best = None
    for m0 in (k.mean(), 0.0, k.min() / 2, k.max() / 2):
        for s0 in (0.05, 0.2, 0.5):
            r = minimize(obj, [m0, math.log(s0)], method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-16, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
    m, ls = best.x
    sig = math.exp(ls)
    a, b, rho = inner(m, sig)
    return SviSlice(T, a, b, rho, m, sig)
