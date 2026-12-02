// One-factor Markov functional model for a single asset (equity, index, FX).
//
// On model dates T_1 < ... < T_n the asset is a monotone functional of a
// one-dimensional driver,
//     S(T_d) = F(0, T_d) * Y_d(x_d),
// and between dates the driver moves by a Gaussian increment from a
// (possibly re-mapped) start point:
//     x_d = c_d(x_{d-1}) + s_d Z.
// With deterministic rates and carry, Y = S / F(0, .) must be a Q-martingale.
//
// Calibration modes
//
//  * Bass (default; arbitrage-free AND exact on every slice). Between T_{d-1}
//    and T_d the driver is a Brownian motion B started from the "Bass
//    distribution" alpha_d, Y_d = Q_d o CDF_{alpha_d * N(0, dT)}, and
//    Y_{d-1} = E[Y_d(B_{T_d}) | B_{T_{d-1}}] maps alpha_d onto the market
//    marginal at T_{d-1}. alpha_d is the fixed point of the Conze &
//    Henry-Labordere iteration (linear convergence: Acciaio, Marini, Pammer).
//    The start map c_d = (E[Y_d | .])^{-1} o Y_{d-1} re-labels the driver at
//    each date. The asset is then a 1-D Markov martingale (Bass local vol).
//
//  * TerminalFunctional (classic single-functional MF). x is one Gaussian
//    martingale (c_d = identity), Y_n is fitted to the last slice, Y_d =
//    E[Y_{d+1} | x_d], and the driver variances are solved so one vanilla per
//    date (ATM by default) reprices. Martingale; intermediate smiles are
//    outputs and in general do NOT match a skewed market.
//
//  * ExactMarginals (Gaussian copula). Every Y_d fitted to its slice with
//    v(t) = (e^{2 a t} - 1) / (2 a). All vanillas reprice, but Y is not a
//    martingale unless the surface is flat; the drift error is reported.
#pragma once

#include <vector>

#include "mfm/gaussian_kernel.hpp"
#include "mfm/vol_surface.hpp"

namespace mfm {

enum class CalibrationMode { Bass, TerminalFunctional, ExactMarginals };

struct ModelConfig {
  CalibrationMode mode = CalibrationMode::Bass;
  int n_grid = 801;          // Gaussian-quantile nodes per date (odd)
  double z_max = 8.0;        // grid half-width in standard deviations
  int quantile_points = 4001;
  // Bass
  double bass_points_per_sd = 12.0;  // driver grid resolution vs sqrt(dT)
  int bass_max_iter = 500;
  double bass_tol = 1e-6;            // max |delta alpha| / sqrt(dT) over |z| <= 6
  // Below this residual a stalled iteration is at the discretisation noise
  // floor: stop and flag the date as converged.
  double bass_accept = 1e-3;
  int bass_max_grid = 40001;
  // ExactMarginals
  double mean_reversion = 0.0;
  // TerminalFunctional: log-moneyness of the calibrated vanilla per date
  std::vector<double> calib_log_moneyness;
};

struct CalibrationReport {
  // Per model date (0-based).
  std::vector<double> step_std;          // s_d: std of the driver increment
  std::vector<double> atm_vol_error;     // model - market implied vol at k = 0
  std::vector<double> mean_error;        // E[Y_d] - 1
  std::vector<double> martingale_rms;    // sqrt(E[(E[Y_{d+1}|x_d] - Y_d)^2]); last = 0
  std::vector<int> quantile_dropped;     // CDF points dropped (input butterfly arb)
  std::vector<int> iterations;           // Bass fixed-point iterations
  std::vector<double> residual;          // Bass final residual
  std::vector<bool> converged;           // Bass converged / TerminalFunctional target hit
};

class MarkovFunctionalModel {
 public:
  // times: model dates (> 0, increasing). forwards, discounts: F(0,T_i), P(0,T_i).
  MarkovFunctionalModel(const VolSurface& surface, double spot, std::vector<double> times,
                        std::vector<double> forwards, std::vector<double> discounts,
                        ModelConfig config = {});

  size_t n_dates() const { return T_.size(); }
  double spot() const { return spot_; }
  const std::vector<double>& times() const { return T_; }
  const std::vector<double>& forwards() const { return F_; }
  const std::vector<double>& discounts() const { return D_; }
  const ModelConfig& config() const { return cfg_; }
  const CalibrationReport& report() const { return report_; }

  // Dates are indexed d = 0..n: d = 0 is today (single node), d >= 1 is T_{d-1}.
  const std::vector<double>& x_grid(size_t d) const { return x_.at(d); }
  // Start points c_d(x_{d-1}) of the increment into date d, one per node of
  // grid d-1, and the increment std s_d.
  const std::vector<double>& start_map(size_t d) const { return c_.at(d); }
  double step_std(size_t d) const { return s_.at(d); }
  std::vector<double> asset_grid(size_t d) const;
  double discount(size_t d) const { return d == 0 ? 1.0 : D_[d - 1]; }

  // Discounted one-step rollback from date d to d-1.
  std::vector<double> rollback(size_t d, const std::vector<double>& values,
                               Extrapolation ext = Extrapolation::Linear,
                               Interpolation interp = Interpolation::Cubic) const;
  // Undiscounted conditional expectation from date d back to d0 < d.
  std::vector<double> expectation(size_t d, const std::vector<double>& values, size_t d0,
                                  Extrapolation ext = Extrapolation::Linear,
                                  Interpolation interp = Interpolation::Cubic) const;
  // One-step undiscounted expectation for values on a caller-supplied
  // non-decreasing grid ys at date d (repeated nodes encode a jump).
  std::vector<double> expectation_on(size_t d, const std::vector<double>& ys,
                                     const std::vector<double>& values,
                                     Extrapolation ext = Extrapolation::Linear,
                                     Interpolation interp = Interpolation::Cubic) const;
  // Present value of a cash-flow vector paid at date d.
  double present_value(size_t d, const std::vector<double>& values,
                       Extrapolation ext = Extrapolation::Linear,
                       Interpolation interp = Interpolation::Cubic) const;

 private:
  void calibrate_bass(const VolSurface& surface);
  void calibrate_terminal(const VolSurface& surface);
  void calibrate_exact(const VolSurface& surface);
  void fill_diagnostics(const VolSurface& surface);
  std::vector<double> z_nodes() const;

  ModelConfig cfg_;
  double spot_;
  std::vector<double> T_, F_, D_;
  std::vector<std::vector<double>> x_;  // grid at date d
  std::vector<std::vector<double>> Y_;  // normalised asset at date d
  std::vector<std::vector<double>> c_;  // start map into date d (size of grid d-1)
  std::vector<double> s_;               // increment std into date d
  CalibrationReport report_;
};

}  // namespace mfm
