# mfmodel: single-asset Markov functional model on an implied vol surface

A C++17 core with Python bindings that builds a one-factor **Markov functional (MF)** model for an equity, index or FX underlying. The model is calibrated to a full implied-volatility surface and prices Bermudan, barrier and custom path-dependent payoffs by backward induction or forward simulation.

```
include/mfm/   normal.hpp  vol_surface.hpp  gaussian_kernel.hpp  model.hpp  pricers.hpp
src/           C++ implementation
python/        pybind11 bindings (_mfm) + mfmodel package (helpers, SVI fit, MC)
examples/      demo.cpp, demo.py
tests/         pytest validation suite + independent Black-Scholes references
```

## Model

On model dates `T_1 < … < T_n`, the asset is a monotone functional of a 1-D driver:

```
S(T_d) = F(0,T_d) · Y_d(x_d),      x_d = c_d(x_{d-1}) + s_d · Z_d
```

Rates and carry are deterministic, so `Y = S/F(0,·)` must be a Q-martingale. Each `Y_d` maps driver quantiles to market quantiles. The market CDF comes straight from the surface through the digital formula:

```
P(S_T > K) = N(d2) − φ(d2) · w'(k) / (2√w),   k = ln K/F,  d2 = −k/√w − √w/2
```

This is computed in both tails, then mapped to Gaussian coordinates `z(k)`.

### Calibration modes

| mode | martingale | reprices every slice | notes |
|---|---|---|---|
| `bass` (default) | yes | yes | Bass / stretched-Brownian MF (Conze & Henry-Labordère); a 1-D Markov local-vol martingale |
| `terminal` | yes | last slice + one strike per date | classic single-functional MF: `Y_d = E[Y_{d+1} \| x_d]`, driver variances solved per date |
| `exact` | **no** | yes | Gaussian copula: `Y_d = Q_d ∘ Φ(x/√v_d)`, `v(t) = (e^{2at}−1)/2a`; drift error reported |

**Why `bass` is the default.** A single Gaussian driver with a terminal functional has one degree of freedom per date (the variance increment). It can match one strike per expiry but not a smile, and on a skewed index surface the short-dated skew is off by hundreds of bp. Fitting every slice on a Gaussian driver (`exact`) breaks the martingale property, and the arbitrage is material: +1.68 on a 3y Bermudan put, below.

The Bass construction keeps the MF form but lets the driver's law at `T_{d-1}` be a non-Gaussian *Bass distribution* `α_d`:

```
Y_d          = Q_{μ_d} ∘ CDF( α_d * N(0, ΔT) )
G_d(b)       = E[ Y_d(b + √ΔT Z) ]               (conditional mean, increasing)
α_d          = fixed point of   α ← (G_d)^{-1} # μ_{d-1}
c_d          = G_d^{-1} ∘ Y_{d-1}                (re-labels the driver at T_{d-1})
```

`α_d` is solved by Picard iteration. Existence, uniqueness and linear convergence are proved in Acciaio, Marini & Pammer (2023). The result is exact on every slice and a martingale (`E[Y_d | x_{d-1}] = Y_{d-1}` by construction).

### Numerics

* **Gaussian kernel.** `E[g(x + sZ)]` with `g` as C¹ cubic Hermite (three-point slopes) on the node grid, and each piece integrated in closed form against φ (truncated normal moments to order 3). Linear tails; `|a| > 9` is skipped. A repeated node encodes a **jump** and is integrated exactly. Barriers use this, so discrete knock-outs have no node-placement bias.
* **Grids.** `n_grid` Gaussian-quantile nodes (default 801, ±8 sd). Bass driver grids are uniform with spacing ≤ `√ΔT / 12`.
* **Surface.** Raw-SVI or natural-cubic-spline slices (spline = market `(k, w)` points), linear in total variance along T at fixed k. `arbitrage_report` checks Durrleman `g(k) ≥ 0` and calendar monotonicity. CDF points that are not monotone (butterfly arbitrage) are dropped and counted.
* **Bass fixed point.** Atoms at the Gaussian-quantile nodes, warm start from the identity start map, and inversion of `G` by interpolation plus one Newton step. It stops at `bass_tol` or when the residual stalls at the discretisation floor.

## Build

```bash
pip install .                       # scikit-build-core + pybind11, installs `mfmodel`
# or in-place for development:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
python examples/demo.py             # uses python/mfmodel/_mfm*.so
./build/mfm_demo                    # pure C++ usage
pytest -q tests                     # ~90 s
```

You need a C++17 compiler and CMake ≥ 3.18. OpenMP is used if found.

## Python usage

```python
import mfmodel as mf
from mfmodel.simulate import simulate_paths

# surface: fit SVI per expiry from (log-moneyness, implied vol) quotes ...
surface = mf.VolSurface([mf.fit_svi(T, k, iv) for T, (k, iv) in quotes.items()])
# ... or use raw quotes directly: mf.SplineSlice(T, k_list, total_var_list)

model = mf.build_model(surface, spot=100, times=[0.25*i for i in range(1, 13)],
                       rate=0.04, div_yield=0.015)            # mode="bass"
model.report.converged, model.report.martingale_rms, model.report.atm_vol_error

mf.price_european(model, d=12, strike=100, is_call=False)
mf.price_bermudan(model, 100, False, [True]*12)               # .price .european .exercise_boundary
mf.price_barrier_knockout(model, 100, False, barrier=75, is_up=False, monitored=[True]*12)
mf.model_smile(model, d=4, strikes=[80, 90, 100, 110])        # model implied vols

# custom backward induction (date d=1..n is times[d-1]; d=0 is today)
V = payoff(model.asset_grid(12))
for d in range(12, 1, -1):
    V = model.rollback(d, V)                                  # discounted d -> d-1
    V = np.maximum(V, exercise(model.asset_grid(d - 1)))
price = model.rollback(1, V)[0]

S = simulate_paths(model, 200_000)                            # forward MC, shape (paths, dates)
```

Pass `forwards=` and `discounts=` to `build_model` to use your own curves instead of flat `rate`/`div_yield`.

## Validation (`tests/`, 21 tests)

Black–Scholes limit (σ = 25%, r = 4%, q = 1.5%, quarterly to 3y, all three modes). The references are independent numpy code:

* Europeans K = 60–150: < 0.5bp implied-vol error.
* Bermudan put vs a log-space quadrature lattice: < 2e-3.
* Discretely monitored down-and-out put vs the lattice with the barrier anchored between nodes: < 3e-4 (0.69023 vs 0.69029).

Skewed index SVI surface (ρ = −0.7, arbitrage-free on k ∈ [−1.5, 1]), output of `examples/demo.py`:

| mode | calib (s) | max smile err, 9 strikes × 12 dates (bp) | martingale RMS | Bermudan put 100 | DAO put 100/75 |
|---|---|---|---|---|---|
| bass | 5.9 | 0.56 | 1.8e-8 | 11.2610 | 1.0348 |
| exact | 0.9 | 0.13 | 1.7e-2 | 12.9443 | 0.8722 |
| terminal | 1.6 | 1067 | 0 | 11.1269 | 0.9060 |

Also covered:

* Bass backward-induction barrier price vs forward Monte Carlo of the same calibrated model.
* Put–call parity.
* Node-wise conditional martingale check.
* Spline-slice surfaces.
* SVI fitter round trip.
* Exact Gaussian-kernel identities for cubics and jumps.

## Limitations and next steps

* **Deterministic rates and proportional carry only.** Discrete cash dividends would need a dividend-adjusted functional (or a spot-shifted model); stochastic rates need a 2-factor driver.
* **Barrier and exercise monitoring is on model dates only.** Add dates to `times` (the surface is interpolated in total variance) to monitor more finely; continuous barriers need a Brownian-bridge correction.
* **Performance.** Bass calibration is O(iterations × N × window) per date, about 0.5 s per date at 801 nodes on 2 cores. `n_grid=401` roughly halves this at about 1.5bp smile accuracy.
* **Greeks.** Bump the surface or spot and recalibrate; the fixed point warm-starts quickly. Adjoint Greeks are not implemented.
* **Intra-period dynamics.** The Bass model is one specific martingale interpolation between slices. Forward-smile-sensitive products (cliquets, forward-starts) inherit its dynamics, so compare against LV/SLV before relying on it for those.

## References

* Hunt, Kennedy, Pelsser (2000). Markov-functional interest rate models. *Finance & Stochastics*.
* Conze, Henry-Labordère (2021). Bass construction with multi-marginals: lightspeed computation in a new local volatility model.
* Backhoff-Veraguas, Beiglböck, Huesmann, Källblad (2020). Martingale Benamou–Brenier.
* Acciaio, Marini, Pammer (2023). Calibration of the Bass local volatility model. arXiv:2311.14567.
* Zhou (2024). Markov-functional models with local drift. arXiv:2411.15053.
* Gatheral, Jacquier (2014). Arbitrage-free SVI volatility surfaces.
