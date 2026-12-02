// Implied volatility surface in total-variance form w(T, k), k = ln(K / F(T)),
// and the risk-neutral marginal quantile functions it implies.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace mfm {

// One expiry slice of total implied variance w(k).
class SmileSlice {
 public:
  explicit SmileSlice(double T) : T_(T) {}
  virtual ~SmileSlice() = default;
  double expiry() const { return T_; }
  virtual double w(double k) const = 0;
  virtual double dw(double k) const = 0;
  virtual double d2w(double k) const = 0;

 private:
  double T_;
};

// Raw SVI: w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)).
class SviSlice : public SmileSlice {
 public:
  SviSlice(double T, double a, double b, double rho, double m, double sigma);
  double w(double k) const override;
  double dw(double k) const override;
  double d2w(double k) const override;
  double a, b, rho, m, sigma;
};

// Natural cubic spline through market total variances, linear in the wings.
class SplineSlice : public SmileSlice {
 public:
  SplineSlice(double T, std::vector<double> k, std::vector<double> w);
  double w(double k) const override;
  double dw(double k) const override;
  double d2w(double k) const override;

 private:
  std::vector<double> k_, w_, m_;  // m_ = second derivatives at knots
};

using SlicePtr = std::shared_ptr<const SmileSlice>;

// Surface: slices interpolated linearly in total variance along T at fixed k.
// Before the first slice w scales linearly in T; after the last likewise.
class VolSurface {
 public:
  explicit VolSurface(std::vector<SlicePtr> slices);
  double total_var(double T, double k) const;
  double dtotal_var_dk(double T, double k) const;
  double d2total_var_dk2(double T, double k) const;
  double implied_vol(double T, double k) const;
  // Durrleman density g(k) >= 0 is the butterfly no-arbitrage condition.
  double durrleman_g(double T, double k) const;
  // Butterfly (g < 0) and calendar (w decreasing in T) violations on a grid.
  std::vector<std::string> arbitrage_report(double k_min, double k_max, int n_k) const;
  const std::vector<SlicePtr>& slices() const { return slices_; }

 private:
  template <class F>
  double interp(double T, F f) const;
  std::vector<SlicePtr> slices_;
};

// Quantile function of k = ln(S_T / F) under the T-forward measure, in
// Gaussian coordinates: k(z) with Phi(z) = P(ln(S_T/F) <= k).
// Built from digital prices: P(S_T > K) = N(d2) - phi(d2) w'(k) / (2 sqrt(w)).
class MarginalQuantile {
 public:
  MarginalQuantile(const VolSurface& surface, double T, int n_k = 4001,
                   double z_cover = 9.0);
  double k_of_z(double z) const;
  double z_of_k(double k) const;
  // Number of k-grid points dropped because the implied CDF was not
  // increasing (butterfly arbitrage in the input surface).
  int n_dropped() const { return n_dropped_; }

 private:
  std::vector<double> z_, k_;
  int n_dropped_ = 0;
};

}  // namespace mfm
