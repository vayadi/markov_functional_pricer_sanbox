"""End-to-end workflow: quotes -> SVI surface -> MF model -> exotics.

Run from the repo root after building:  python examples/demo.py
"""
import math
import os
import sys
import time

import numpy as np

_local = os.path.join(os.path.dirname(__file__), "..", "python")
if any(f.startswith("_mfm") for f in os.listdir(os.path.join(_local, "mfmodel"))):
    sys.path.insert(0, _local)  # in-place CMake build; otherwise use the pip-installed package
import mfmodel as mf  # noqa: E402
from mfmodel.simulate import simulate_paths  # noqa: E402

S0, r, q = 100.0, 0.04, 0.015

# 1) "Market" implied vols per expiry (replace with your own quotes).
expiries = [0.25, 0.5, 1.0, 2.0, 3.0]
quotes = {}
for T in expiries:
    k = np.linspace(-0.6, 0.35, 15) * math.sqrt(T) / 0.6
    atm = 0.04 * T + 0.002 * math.sqrt(T)
    gen = mf.SviSlice(T, atm * 0.6, 0.10 * math.sqrt(T), -0.7, 0.05, 0.15 * math.sqrt(T))
    quotes[T] = (k, np.sqrt([gen.w(x) / T for x in k]))

# 2) Fit SVI per expiry and check static arbitrage.
slices = [mf.fit_svi(T, k, iv) for T, (k, iv) in quotes.items()]
surface = mf.VolSurface(slices)
print("static-arbitrage report:", surface.arbitrage_report(-1.5, 1.0, 401) or "clean")

# 3) Calibrate on a quarterly schedule in all three modes.
times = [0.25 * i for i in range(1, 13)]
print(f"\n{'mode':10s} {'calib s':>8s} {'max smile err bp':>17s} {'mart. rms':>10s} "
      f"{'Bermudan put':>13s} {'DAO put':>8s}")
models = {}
for mode in ("bass", "exact", "terminal"):
    t0 = time.time()
    m = mf.build_model(surface, S0, times, r, q, mode=mode)
    el = time.time() - t0
    models[mode] = m
    worst = 0.0
    for d in range(1, len(times) + 1):
        T, F = times[d - 1], m.forwards[d - 1]
        ks = np.linspace(-0.5, 0.3, 9) * math.sqrt(T)
        iv = mf.model_smile(m, d, F * np.exp(ks))
        mkt = np.array([surface.implied_vol(T, x) for x in ks])
        worst = max(worst, np.max(np.abs(iv - mkt)) * 1e4)
    berm = mf.price_bermudan(m, 100.0, False, [True] * 12)
    dao = mf.price_barrier_knockout(m, 100.0, False, 75.0, False, [True] * 12)
    print(f"{mode:10s} {el:8.2f} {worst:17.2f} {max(m.report.martingale_rms):10.1e} "
          f"{berm.price:13.4f} {dao:8.4f}")

# 4) Path-dependent payoff by forward MC on the calibrated Bass model:
#    3y autocallable, annual calls at 100%, 70% knock-in on model dates.
m = models["bass"]
S = simulate_paths(m, 200_000, seed=1)
coupon, barrier_ac, barrier_ki = 0.02, 100.0, 70.0
pv = np.zeros(len(S))
alive = np.ones(len(S), bool)
for d in range(4, 13, 4):  # annual observations
    called = alive & (S[:, d - 1] >= barrier_ac)
    pv[called] = (1 + coupon * 4 * (d // 4)) * m.discounts[d - 1]
    alive &= ~called
ki = S.min(axis=1) <= barrier_ki
final = np.where(ki, S[:, -1] / S0, 1.0)
pv[alive] = final[alive] * m.discounts[-1]
print(f"\nautocallable (per 1 notional, quarterly KI monitoring): {pv.mean():.4f} "
      f"+- {pv.std() / math.sqrt(len(pv)):.4f}")

# 5) Generic backward induction from Python: Bermudan call with a
#    time-dependent strike, written with model.rollback.
V = np.maximum(np.asarray(m.asset_grid(12)) - 110.0, 0.0)
for d in range(12, 1, -1):
    V = np.asarray(m.rollback(d, V.tolist()))
    K = 100.0 + 10.0 * (d - 1) / 11
    V = np.maximum(V, np.asarray(m.asset_grid(d - 1)) - K)
print(f"Bermudan call, strike ramp 100->110: {m.rollback(1, V.tolist())[0]:.4f}")
