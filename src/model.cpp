#include "mfm/model.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

#include "mfm/normal.hpp"

namespace mfm {

namespace {

// Brent's method on [a, b] with f(a), f(b) of opposite sign.
double brent(const std::function<double(double)>& f, double a, double b, double fa, double fb,
             double tol, int max_iter = 200) {
  double c = a, fc = fa, d = b - a, e = d;
  for (int it = 0; it < max_iter; ++it) {
    if ((fb > 0) == (fc > 0)) { c = a; fc = fa; d = e = b - a; }
    if (std::abs(fc) < std::abs(fb)) { a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
    double tol1 = 2 * 1e-16 * std::abs(b) + 0.5 * tol;
    double xm = 0.5 * (c - b);
    if (std::abs(xm) <= tol1 || fb == 0) return b;
    if (std::abs(e) >= tol1 && std::abs(fa) > std::abs(fb)) {
      double s = fb / fa, p, q;
      if (a == c) { p = 2 * xm * s; q = 1 - s; }
      else {
        double qq = fa / fc, r = fb / fc;
        p = s * (2 * xm * qq * (qq - r) - (b - a) * (r - 1));
        q = (qq - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q; else p = -p;
      if (2 * p < std::min(3 * xm * q - std::abs(tol1 * q), std::abs(e * q))) { e = d; d = p / q; }
      else { d = xm; e = d; }
    } else { d = xm; e = d; }
    a = b; fa = fb;
    b += std::abs(d) > tol1 ? d : (xm > 0 ? tol1 : -tol1);
    fb = f(b);
  }
  return b;
}

// Undiscounted OTM vanilla on Y under x ~ N(0, v) (single Gaussian step).
double otm_vanilla_mean(const std::vector<double>& x, const std::vector<double>& Y, double v,
                        double k) {
  const double K = std::exp(k);
  std::vector<double> pay(Y.size());
  for (size_t j = 0; j < Y.size(); ++j)
    pay[j] = k >= 0 ? std::max(Y[j] - K, 0.0) : std::max(K - Y[j], 0.0);
  std::vector<double> out;
  gaussian_expectation(x, pay, {0.0}, std::sqrt(v), out);
  return out[0];
}

// Inverse of the increasing map G(b) = E[F(b + s Z)], known on the grid
// (ygrid, gv), at the given targets: linear interpolation (linear
// extrapolation at the ends), then one Newton step with exact evaluations.
std::vector<double> invert_conditional_mean(const std::vector<double>& ygrid,
                                            const std::vector<double>& F, double s,
                                            const std::vector<double>& gv,
                                            const std::vector<double>& targets) {
  std::vector<double> gx2, gv2;
  gx2.reserve(ygrid.size());
  gv2.reserve(ygrid.size());
  for (size_t j = 0; j < ygrid.size(); ++j)
    if (gv2.empty() || gv[j] > gv2.back()) { gx2.push_back(ygrid[j]); gv2.push_back(gv[j]); }
  if (gx2.size() < 2) throw std::runtime_error("Bass: conditional mean is not increasing");
  const size_t M = gx2.size();
  std::vector<double> b(targets.size()), slope(targets.size());
  for (size_t i = 0; i < targets.size(); ++i) {
    const double t = targets[i];
    size_t j = static_cast<size_t>(std::upper_bound(gv2.begin(), gv2.end(), t) - gv2.begin());
    j = j == 0 ? 0 : std::min(j - 1, M - 2);
    slope[i] = (gv2[j + 1] - gv2[j]) / (gx2[j + 1] - gx2[j]);
    b[i] = gx2[j] + (t - gv2[j]) / slope[i];
  }
  std::vector<double> Gb;
  gaussian_expectation(ygrid, F, b, s, Gb);
  for (size_t i = 0; i < b.size(); ++i) b[i] -= (Gb[i] - targets[i]) / slope[i];
  for (size_t i = 1; i < b.size(); ++i)
    if (b[i] < b[i - 1]) b[i] = b[i - 1];
  return b;
}

}  // namespace

MarkovFunctionalModel::MarkovFunctionalModel(const VolSurface& surface, double spot,
                                             std::vector<double> times,
                                             std::vector<double> forwards,
                                             std::vector<double> discounts, ModelConfig config)
    : cfg_(std::move(config)), spot_(spot), T_(std::move(times)), F_(std::move(forwards)),
      D_(std::move(discounts)) {
  const size_t n = T_.size();
  if (n == 0 || F_.size() != n || D_.size() != n)
    throw std::invalid_argument("MarkovFunctionalModel: times/forwards/discounts size mismatch");
  if (!(T_[0] > 0)) throw std::invalid_argument("MarkovFunctionalModel: times must be > 0");
  for (size_t i = 1; i < n; ++i)
    if (!(T_[i] > T_[i - 1])) throw std::invalid_argument("MarkovFunctionalModel: times must increase");
  if (cfg_.n_grid < 21) throw std::invalid_argument("MarkovFunctionalModel: n_grid too small");
  if (cfg_.n_grid % 2 == 0) ++cfg_.n_grid;
  if (cfg_.calib_log_moneyness.empty()) cfg_.calib_log_moneyness.assign(n, 0.0);
  if (cfg_.calib_log_moneyness.size() != n)
    throw std::invalid_argument("MarkovFunctionalModel: calib_log_moneyness needs one entry per date");

  x_.assign(n + 1, {0.0});
  Y_.assign(n + 1, {1.0});
  c_.assign(n + 1, {});
  s_.assign(n + 1, 0.0);
  report_.quantile_dropped.assign(n, 0);
  report_.iterations.assign(n, 0);
  report_.residual.assign(n, 0.0);
  report_.converged.assign(n, true);

  switch (cfg_.mode) {
    case CalibrationMode::Bass: calibrate_bass(surface); break;
    case CalibrationMode::TerminalFunctional: calibrate_terminal(surface); break;
    case CalibrationMode::ExactMarginals: calibrate_exact(surface); break;
  }
  fill_diagnostics(surface);
}

std::vector<double> MarkovFunctionalModel::z_nodes() const {
  const int N = cfg_.n_grid;
  std::vector<double> z(N);
  for (int m = 0; m < N; ++m) z[m] = cfg_.z_max * (-1.0 + 2.0 * m / (N - 1.0));
  return z;
}

// ------------------------------------------------------------ Bass
void MarkovFunctionalModel::calibrate_bass(const VolSurface& surface) {
  const size_t n = T_.size();
  const std::vector<double> zn = z_nodes();
  const size_t N = zn.size();
  // Probability weights of the z-nodes (cells between midpoints).
  std::vector<double> wz(N);
  for (size_t m = 0; m < N; ++m) {
    double lo = m == 0 ? -40.0 : 0.5 * (zn[m - 1] + zn[m]);
    double hi = m + 1 == N ? 40.0 : 0.5 * (zn[m] + zn[m + 1]);
    wz[m] = hi > 0 ? norm_sf(lo) - norm_sf(hi) : norm_cdf(hi) - norm_cdf(lo);
  }
  std::vector<double> cumw(N + 1, 0.0);
  for (size_t m = 0; m < N; ++m) cumw[m + 1] = cumw[m] + wz[m];

  // First period: Brownian motion from 0 (Bass 1983 / Gaussian MF step).
  MarginalQuantile qprev(surface, T_[0], cfg_.quantile_points);
  report_.quantile_dropped[0] = qprev.n_dropped();
  s_[1] = std::sqrt(T_[0]);
  c_[1] = {0.0};
  x_[1].resize(N);
  Y_[1].resize(N);
  for (size_t m = 0; m < N; ++m) {
    x_[1][m] = s_[1] * zn[m];
    Y_[1][m] = std::exp(qprev.k_of_z(zn[m]));
  }
  {
    double mean = expectation(1, Y_[1], 0)[0];
    for (double& y : Y_[1]) y /= mean;
  }

  for (size_t d = 2; d <= n; ++d) {
    const double s = std::sqrt(T_[d - 1] - T_[d - 2]);
    MarginalQuantile qd(surface, T_[d - 1], cfg_.quantile_points);
    report_.quantile_dropped[d - 1] = qd.n_dropped();

    // Target: market marginal at T_{d-1} at the z-node quantiles, mean 1.
    std::vector<double> target(N);
    double tm = 0.0;
    for (size_t m = 0; m < N; ++m) { target[m] = std::exp(qprev.k_of_z(zn[m])); tm += wz[m] * target[m]; }
    for (double& t : target) t /= tm;

    // Bass distribution alpha_d as atoms b[m] with weights wz[m]. Initial
    // guess: identity start map, i.e. the previous driver level whose asset
    // value is the target quantile (b = Y_{d-1}^{-1}(target)).
    std::vector<double> b(N);
    {
      const auto& xp = x_[d - 1];
      const auto& yp = Y_[d - 1];
      for (size_t m = 0; m < N; ++m) {
        size_t j = static_cast<size_t>(std::upper_bound(yp.begin(), yp.end(), target[m]) - yp.begin());
        j = j == 0 ? 0 : std::min(j - 1, yp.size() - 2);
        double dy = yp[j + 1] - yp[j];
        b[m] = dy > 0 ? xp[j] + (target[m] - yp[j]) / dy * (xp[j + 1] - xp[j]) : xp[j];
      }
      for (size_t m = 1; m < N; ++m) b[m] = std::max(b[m], b[m - 1]);
    }

    std::vector<double> ygrid, Fy, Gy;
    auto build = [&]() {
      const double lo = b.front() - cfg_.z_max * s, hi = b.back() + cfg_.z_max * s;
      double h = std::min((hi - lo) / (cfg_.n_grid - 1.0), s / cfg_.bass_points_per_sd);
      size_t Ny = static_cast<size_t>(std::ceil((hi - lo) / h)) + 1;
      Ny = std::min<size_t>(Ny, static_cast<size_t>(cfg_.bass_max_grid));
      h = (hi - lo) / (Ny - 1.0);
      ygrid.resize(Ny);
      Fy.resize(Ny);
      for (size_t j = 0; j < Ny; ++j) ygrid[j] = lo + h * j;
      // Y_d = Q_d o CDF of (alpha * N(0, s^2)), CDF evaluated in both tails.
#pragma omp parallel for schedule(static)
      for (long jj = 0; jj < static_cast<long>(Ny); ++jj) {
        const double y = ygrid[jj];
        size_t a0 = std::lower_bound(b.begin(), b.end(), y - 9 * s) - b.begin();
        size_t a1 = std::upper_bound(b.begin(), b.end(), y + 9 * s) - b.begin();
        double P = cumw[a0], Q = cumw[N] - cumw[a1];
        for (size_t m = a0; m < a1; ++m) {
          double a = (y - b[m]) / s;
          double pa = a < 0 ? norm_cdf(a) : 1.0 - norm_sf(a);
          double qa = a < 0 ? 1.0 - pa : norm_sf(a);
          if (a >= 0) pa = 1.0 - qa;
          P += wz[m] * pa;
          Q += wz[m] * qa;
        }
        double z = P < 0.5 ? (P > 0 ? norm_inv(P) : -37.0) : (Q > 0 ? -norm_inv(Q) : 37.0);
        Fy[jj] = std::exp(qd.k_of_z(z));
      }
      gaussian_expectation(ygrid, Fy, ygrid, s, Gy);
    };

    // Conze & Henry-Labordere fixed point alpha <- (E[Y_d | .])^{-1} # mu_{d-1}
    // (Picard iteration; linear convergence per Acciaio-Marini-Pammer).
    int it = 0, stall = 0;
    double res = 1e300, prev = 1e300;
    for (; it < cfg_.bass_max_iter; ++it) {
      build();
      std::vector<double> bn = invert_conditional_mean(ygrid, Fy, s, Gy, target);
      res = 0.0;
      // Residual over the body of alpha (|z| <= 6, probability 1 - 2e-9);
      // the extreme atoms only carry the tails and sit on extrapolation.
      for (size_t m = 0; m < N; ++m)
        if (std::abs(zn[m]) <= 6.0) res = std::max(res, std::abs(bn[m] - b[m]) / s);
      b.swap(bn);
      if (res < cfg_.bass_tol) break;
      stall = res > 0.95 * prev ? stall + 1 : 0;  // linear rate lost: noise floor
      if (stall >= 5 && res < cfg_.bass_accept) break;  // at the noise floor
      prev = res;
    }
    build();
    report_.iterations[d - 1] = it + 1;
    report_.residual[d - 1] = res;
    report_.converged[d - 1] = res < cfg_.bass_accept;

    s_[d] = s;
    x_[d] = ygrid;
    Y_[d] = Fy;
    // Start map: each node of date d-1 goes to the driver level whose
    // conditional mean equals its asset value, so E[Y_d | x_{d-1}] = Y_{d-1}.
    c_[d] = invert_conditional_mean(ygrid, Fy, s, Gy, Y_[d - 1]);
    qprev = qd;
  }
}

// ------------------------------------------------------------ Gaussian modes
void MarkovFunctionalModel::calibrate_exact(const VolSurface& surface) {
  const size_t n = T_.size();
  const double a = cfg_.mean_reversion;
  const std::vector<double> zn = z_nodes();
  std::vector<double> v(n + 1, 0.0);
  for (size_t d = 1; d <= n; ++d) {
    const double T = T_[d - 1];
    v[d] = std::abs(a) < 1e-10 ? T : std::expm1(2 * a * T) / (2 * a);
    const double sv = std::sqrt(v[d]);
    MarginalQuantile q(surface, T, cfg_.quantile_points);
    report_.quantile_dropped[d - 1] = q.n_dropped();
    x_[d].resize(zn.size());
    Y_[d].resize(zn.size());
    for (size_t m = 0; m < zn.size(); ++m) {
      x_[d][m] = sv * zn[m];
      Y_[d][m] = std::exp(q.k_of_z(zn[m]));
    }
    c_[d] = x_[d - 1];
    s_[d] = std::sqrt(v[d] - v[d - 1]);
    std::vector<double> mean;  // direct one-step mean from today
    gaussian_expectation(x_[d], Y_[d], {0.0}, sv, mean);
    for (double& y : Y_[d]) y /= mean[0];
  }
}

void MarkovFunctionalModel::calibrate_terminal(const VolSurface& surface) {
  const size_t n = T_.size();
  const std::vector<double> zn = z_nodes();
  auto scaled = [&](double v) {
    std::vector<double> x(zn.size());
    for (size_t m = 0; m < zn.size(); ++m) x[m] = std::sqrt(v) * zn[m];
    return x;
  };
  std::vector<double> v(n + 1, 0.0);
  v[n] = T_[n - 1];
  x_[n] = scaled(v[n]);
  {
    MarginalQuantile q(surface, T_[n - 1], cfg_.quantile_points);
    report_.quantile_dropped[n - 1] = q.n_dropped();
    Y_[n].resize(zn.size());
    for (size_t m = 0; m < zn.size(); ++m) Y_[n][m] = std::exp(q.k_of_z(zn[m]));
    std::vector<double> mean;
    gaussian_expectation(x_[n], Y_[n], {0.0}, std::sqrt(v[n]), mean);
    for (double& y : Y_[n]) y /= mean[0];
  }
  for (size_t d = n - 1; d >= 1; --d) {
    const double T = T_[d - 1];
    const double k = cfg_.calib_log_moneyness[d - 1];
    const double target = black_price(1.0, std::exp(k), surface.total_var(T, k), k >= 0);
    const double v_next = v[d + 1];
    std::vector<double> xd, Yd;
    auto build = [&](double t) {
      double vv = t * v_next;
      xd = scaled(vv);
      gaussian_expectation(x_[d + 1], Y_[d + 1], xd, std::sqrt(v_next - vv), Yd);
      return vv;
    };
    auto f = [&](double t) { double vv = build(t); return otm_vanilla_mean(xd, Yd, vv, k) - target; };
    const double lo = 1e-10, hi = 1.0 - 1e-12;
    double flo = f(lo), fhi = f(hi), t_star;
    if (fhi <= 0) { t_star = hi; report_.converged[d - 1] = false; }
    else if (flo >= 0) { t_star = lo; report_.converged[d - 1] = false; }
    else t_star = brent(f, lo, hi, flo, fhi, 1e-14);
    v[d] = build(t_star);
    x_[d] = xd;
    Y_[d] = Yd;
    if (d == 1) break;
  }
  for (size_t d = 1; d <= n; ++d) {
    c_[d] = x_[d - 1];
    s_[d] = std::sqrt(v[d] - v[d - 1]);
  }
}

// ------------------------------------------------------------ diagnostics
void MarkovFunctionalModel::fill_diagnostics(const VolSurface& surface) {
  const size_t n = T_.size();
  auto& r = report_;
  r.step_std.assign(n, 0.0);
  r.atm_vol_error.assign(n, 0.0);
  r.mean_error.assign(n, 0.0);
  r.martingale_rms.assign(n, 0.0);
  for (size_t d = 1; d <= n; ++d) {
    const double T = T_[d - 1];
    r.step_std[d - 1] = s_[d];
    r.mean_error[d - 1] = expectation(d, Y_[d], 0)[0] - 1.0;
    std::vector<double> pay(Y_[d].size());
    for (size_t j = 0; j < pay.size(); ++j) pay[j] = std::max(Y_[d][j] - 1.0, 0.0);
    double px = expectation(d, pay, 0)[0];
    double w = black_implied_total_var(px, 1.0, 1.0, true);
    r.atm_vol_error[d - 1] = std::sqrt(w / T) - std::sqrt(surface.total_var(T, 0.0) / T);
    if (d < n) {
      std::vector<double> cond;
      gaussian_expectation(x_[d + 1], Y_[d + 1], c_[d + 1], s_[d + 1], cond);
      for (size_t m = 0; m < cond.size(); ++m) {
        double e = cond[m] - Y_[d][m];
        cond[m] = e * e;
      }
      r.martingale_rms[d - 1] = std::sqrt(std::max(0.0, expectation(d, cond, 0)[0]));
    }
  }
}

// ------------------------------------------------------------ lattice ops
std::vector<double> MarkovFunctionalModel::asset_grid(size_t d) const {
  if (d == 0) return {spot_};
  std::vector<double> s(Y_.at(d));
  for (double& v : s) v *= F_[d - 1];
  return s;
}

std::vector<double> MarkovFunctionalModel::expectation(size_t d, const std::vector<double>& values,
                                                       size_t d0, Extrapolation ext,
                                                       Interpolation interp) const {
  if (d0 >= d || d >= x_.size()) throw std::out_of_range("expectation: need d0 < d <= n");
  if (values.size() != x_[d].size()) throw std::invalid_argument("expectation: values size");
  std::vector<double> cur = values, out;
  for (size_t k = d; k > d0; --k) {
    gaussian_expectation(x_[k], cur, c_[k], s_[k], out, ext, interp);
    cur.swap(out);
  }
  return cur;
}

std::vector<double> MarkovFunctionalModel::expectation_on(size_t d, const std::vector<double>& ys,
                                                          const std::vector<double>& values,
                                                          Extrapolation ext,
                                                          Interpolation interp) const {
  if (d == 0 || d >= x_.size()) throw std::out_of_range("expectation_on: bad date");
  std::vector<double> out;
  gaussian_expectation(ys, values, c_[d], s_[d], out, ext, interp);
  return out;
}

std::vector<double> MarkovFunctionalModel::rollback(size_t d, const std::vector<double>& values,
                                                    Extrapolation ext, Interpolation interp) const {
  if (d == 0) throw std::out_of_range("rollback: d must be >= 1");
  std::vector<double> out = expectation(d, values, d - 1, ext, interp);
  const double df = discount(d) / discount(d - 1);
  for (double& v : out) v *= df;
  return out;
}

double MarkovFunctionalModel::present_value(size_t d, const std::vector<double>& values,
                                            Extrapolation ext, Interpolation interp) const {
  if (d == 0) return values.at(0);
  return discount(d) * expectation(d, values, 0, ext, interp)[0];
}

}  // namespace mfm
