"""Forward Monte Carlo of a calibrated model (independent of backward induction).

Paths follow x_d = c_d(x_{d-1}) + s_d Z with the start maps and functionals
interpolated from the lattice, so pricing a path-dependent payoff by MC and by
rollback should agree to MC error. Useful for validation and for payoffs that
are awkward to write backwards.
"""
from __future__ import annotations

import numpy as np


def simulate_paths(model, n_paths: int, seed: int = 0, antithetic: bool = True) -> np.ndarray:
    """Asset paths at the model dates, shape (n_paths, n_dates)."""
    rng = np.random.default_rng(seed)
    n = model.n_dates
    half = n_paths // 2 if antithetic else n_paths
    S = np.empty((half * (2 if antithetic else 1), n))
    x = np.zeros(S.shape[0])
    for d in range(1, n + 1):
        z = rng.standard_normal(half)
        if antithetic:
            z = np.concatenate([z, -z])
        if d == 1:
            start = np.zeros_like(x)
        else:
            start = np.interp(x, np.asarray(model.x_grid(d - 1)), np.asarray(model.start_map(d)))
        x = start + model.step_std(d) * z
        xg = np.asarray(model.x_grid(d))
        Sg = np.asarray(model.asset_grid(d))
        # Log-linear in x; np.interp clamps beyond the grid (+-8 sd, negligible mass).
        S[:, d - 1] = np.exp(np.interp(x, xg, np.log(Sg)))
    return S
