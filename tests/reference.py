"""Independent Black-Scholes references (pure numpy, log-spot quadrature)."""
import math

import numpy as np
from scipy.stats import norm


def bs_price(S, K, T, r, q, vol, is_call):
    F = S * math.exp((r - q) * T)
    sw = vol * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sw * sw) / sw
    d2 = d1 - sw
    D = math.exp(-r * T)
    if is_call:
        return D * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def bs_lattice(S0, r, q, vol, times, payoff, exercise=None, knock=None, dy=0.0015, nsd=9.0,
               anchor=None):
    """Backward induction on a uniform ln S grid with exact Gaussian transitions
    (trapezoid rule). exercise[i]: allow early exercise at times[i];
    knock(S) -> bool mask of knocked-out nodes applied at every date.
    anchor: place ln(anchor) exactly half-way between two nodes (use the
    barrier level, so the discrete knock-out has no node-placement bias)."""
    T = times[-1]
    y0 = math.log(S0)
    half = nsd * vol * math.sqrt(T) + 0.5
    y = np.arange(y0 - half, y0 + half + dy, dy)
    if anchor is not None:
        ya = math.log(anchor)
        y = y + (ya - (y[np.searchsorted(y, ya)] - 0.5 * dy))
    S = np.exp(y)
    V = payoff(S)
    if knock is not None:
        V = np.where(knock(S), 0.0, V)
    ts = [0.0] + list(times)
    for i in range(len(times), 0, -1):
        dt = ts[i] - ts[i - 1]
        mu = (r - q - 0.5 * vol * vol) * dt
        s = vol * math.sqrt(dt)
        src = y if i > 1 else np.array([y0])
        z = (y[None, :] - src[:, None] - mu) / s
        Wm = np.exp(-0.5 * z * z) / (s * math.sqrt(2 * math.pi)) * dy
        Wm[:, 0] *= 0.5
        Wm[:, -1] *= 0.5
        V = math.exp(-r * dt) * (Wm @ V)
        if i > 1:
            if exercise is not None and exercise[i - 2]:
                V = np.maximum(V, payoff(S))
            if knock is not None:
                V = np.where(knock(S), 0.0, V)
    return float(V[0])
