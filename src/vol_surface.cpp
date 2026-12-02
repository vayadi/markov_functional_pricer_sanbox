#include "mfm/vol_surface.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "mfm/normal.hpp"

namespace mfm {

// ---------------------------------------------------------------- SVI
SviSlice::SviSlice(double T, double a_, double b_, double rho_, double m_, double sigma_)
    : SmileSlice(T), a(a_), b(b_), rho(rho_), m(m_), sigma(sigma_) {
  if (!(T > 0)) throw std::invalid_argument("SviSlice: T must be > 0");
  if (b < 0 || std::abs(rho) >= 1 || sigma < 0)
    throw std::invalid_argument("SviSlice: need b >= 0, |rho| < 1, sigma >= 0");
  if (a + b * sigma * std::sqrt(1 - rho * rho) < 0)
    throw std::invalid_argument("SviSlice: minimum total variance is negative");
}
double SviSlice::w(double k) const {
  double d = k - m;
  return a + b * (rho * d + std::sqrt(d * d + sigma * sigma));
}
double SviSlice::dw(double k) const {
  double d = k - m;
  double r = std::sqrt(d * d + sigma * sigma);
  return b * (rho + (r > 0 ? d / r : 0.0));
}
double SviSlice::d2w(double k) const {
  double d = k - m;
  double r2 = d * d + sigma * sigma;
  return r2 > 0 ? b * sigma * sigma / (r2 * std::sqrt(r2)) : 0.0;
}

// ---------------------------------------------------------------- Spline
SplineSlice::SplineSlice(double T, std::vector<double> k, std::vector<double> w)
    : SmileSlice(T), k_(std::move(k)), w_(std::move(w)) {
  const size_t n = k_.size();
  if (n < 3 || w_.size() != n) throw std::invalid_argument("SplineSlice: need >= 3 points");
  for (size_t i = 1; i < n; ++i)
    if (!(k_[i] > k_[i - 1])) throw std::invalid_argument("SplineSlice: k must increase");
  // Natural cubic spline: solve tridiagonal system for second derivatives.
  m_.assign(n, 0.0);
  std::vector<double> c(n, 0.0), dd(n, 0.0);
  for (size_t i = 1; i + 1 < n; ++i) {
    double h0 = k_[i] - k_[i - 1], h1 = k_[i + 1] - k_[i];
    double a = h0, b = 2 * (h0 + h1), cc = h1;
    double r = 6 * ((w_[i + 1] - w_[i]) / h1 - (w_[i] - w_[i - 1]) / h0);
    double denom = b - a * c[i - 1];
    c[i] = cc / denom;
    dd[i] = (r - a * dd[i - 1]) / denom;
  }
  for (size_t i = n - 2; i >= 1; --i) {
    m_[i] = dd[i] - c[i] * m_[i + 1];
    if (i == 1) break;
  }
}
namespace {
inline size_t seg(const std::vector<double>& x, double v) {
  auto it = std::upper_bound(x.begin(), x.end(), v);
  size_t i = static_cast<size_t>(it - x.begin());
  return i == 0 ? 0 : std::min(i - 1, x.size() - 2);
}
}  // namespace
double SplineSlice::w(double k) const {
  const size_t n = k_.size();
  if (k <= k_[0]) return w_[0] + dw(k_[0]) * (k - k_[0]);
  if (k >= k_[n - 1]) return w_[n - 1] + dw(k_[n - 1]) * (k - k_[n - 1]);
  size_t i = seg(k_, k);
  double h = k_[i + 1] - k_[i], A = (k_[i + 1] - k) / h, B = (k - k_[i]) / h;
  return A * w_[i] + B * w_[i + 1] +
         ((A * A * A - A) * m_[i] + (B * B * B - B) * m_[i + 1]) * h * h / 6.0;
}
double SplineSlice::dw(double k) const {
  const size_t n = k_.size();
  double kk = std::clamp(k, k_[0], k_[n - 1]);
  size_t i = seg(k_, kk);
  double h = k_[i + 1] - k_[i], A = (k_[i + 1] - kk) / h, B = (kk - k_[i]) / h;
  return (w_[i + 1] - w_[i]) / h - (3 * A * A - 1) / 6.0 * h * m_[i] +
         (3 * B * B - 1) / 6.0 * h * m_[i + 1];
}
double SplineSlice::d2w(double k) const {
  const size_t n = k_.size();
  if (k <= k_[0] || k >= k_[n - 1]) return 0.0;
  size_t i = seg(k_, k);
  double h = k_[i + 1] - k_[i], A = (k_[i + 1] - k) / h, B = (k - k_[i]) / h;
  return A * m_[i] + B * m_[i + 1];
}

// ---------------------------------------------------------------- Surface
VolSurface::VolSurface(std::vector<SlicePtr> slices) : slices_(std::move(slices)) {
  if (slices_.empty()) throw std::invalid_argument("VolSurface: no slices");
  std::sort(slices_.begin(), slices_.end(),
            [](const SlicePtr& a, const SlicePtr& b) { return a->expiry() < b->expiry(); });
  for (size_t i = 1; i < slices_.size(); ++i)
    if (!(slices_[i]->expiry() > slices_[i - 1]->expiry()))
      throw std::invalid_argument("VolSurface: duplicate expiries");
}

template <class F>
double VolSurface::interp(double T, F f) const {
  const size_t n = slices_.size();
  if (T <= slices_[0]->expiry()) return f(*slices_[0]) * T / slices_[0]->expiry();
  if (T >= slices_[n - 1]->expiry()) return f(*slices_[n - 1]) * T / slices_[n - 1]->expiry();
  size_t j = 0;
  while (slices_[j + 1]->expiry() < T) ++j;
  double T0 = slices_[j]->expiry(), T1 = slices_[j + 1]->expiry();
  double th = (T - T0) / (T1 - T0);
  return (1 - th) * f(*slices_[j]) + th * f(*slices_[j + 1]);
}
double VolSurface::total_var(double T, double k) const {
  return interp(T, [k](const SmileSlice& s) { return s.w(k); });
}
double VolSurface::dtotal_var_dk(double T, double k) const {
  return interp(T, [k](const SmileSlice& s) { return s.dw(k); });
}
double VolSurface::d2total_var_dk2(double T, double k) const {
  return interp(T, [k](const SmileSlice& s) { return s.d2w(k); });
}
double VolSurface::implied_vol(double T, double k) const {
  return std::sqrt(total_var(T, k) / T);
}
double VolSurface::durrleman_g(double T, double k) const {
  double w = total_var(T, k), w1 = dtotal_var_dk(T, k), w2 = d2total_var_dk2(T, k);
  double t = 1 - k * w1 / (2 * w);
  return t * t - 0.25 * w1 * w1 * (1 / w + 0.25) + 0.5 * w2;
}
std::vector<std::string> VolSurface::arbitrage_report(double k_min, double k_max, int n_k) const {
  std::vector<std::string> out;
  for (size_t j = 0; j < slices_.size(); ++j) {
    double T = slices_[j]->expiry();
    double worst_g = 1e300, worst_k = 0;
    double worst_cal = 0, worst_cal_k = 0;
    for (int i = 0; i < n_k; ++i) {
      double k = k_min + (k_max - k_min) * i / (n_k - 1.0);
      double g = durrleman_g(T, k);
      if (g < worst_g) { worst_g = g; worst_k = k; }
      if (j > 0) {
        double dwT = slices_[j]->w(k) - slices_[j - 1]->w(k);
        if (dwT < worst_cal) { worst_cal = dwT; worst_cal_k = k; }
      }
    }
    std::ostringstream os;
    if (worst_g < 0) {
      os << "butterfly: T=" << T << " g(k)=" << worst_g << " at k=" << worst_k;
      out.push_back(os.str());
      os.str("");
    }
    if (worst_cal < 0) {
      os << "calendar: T=" << T << " w decreases by " << -worst_cal << " at k=" << worst_cal_k;
      out.push_back(os.str());
    }
  }
  return out;
}

// ---------------------------------------------------------------- Quantile
namespace {
// Returns z(k) or NaN where the implied CDF is outside (0, 1).
double z_at(const VolSurface& s, double T, double k) {
  double w = s.total_var(T, k);
  if (!(w > 0)) return std::nan("");
  double sw = std::sqrt(w);
  double d2 = -k / sw - 0.5 * sw;
  double skew = norm_pdf(d2) * s.dtotal_var_dk(T, k) / (2 * sw);
  double cdf = norm_cdf(-d2) + skew;  // P(S_T <= K)
  double sf = norm_cdf(d2) - skew;    // P(S_T > K)
  if (cdf < 0.5) return cdf > 0 ? norm_inv(cdf) : std::nan("");
  return sf > 0 ? -norm_inv(sf) : std::nan("");
}
}  // namespace

MarginalQuantile::MarginalQuantile(const VolSurface& surface, double T, int n_k, double z_cover) {
  if (!(T > 0)) throw std::invalid_argument("MarginalQuantile: T must be > 0");
  double sd = std::sqrt(surface.total_var(T, 0.0));
  // Widen the k-range until it covers +-z_cover in Gaussian coordinates.
  double kL = -6 * sd, kR = 6 * sd;
  for (int it = 0; it < 12; ++it) {
    double z = z_at(surface, T, kL);
    if (std::isnan(z) || z < -z_cover) break;
    kL *= 1.5;
  }
  for (int it = 0; it < 12; ++it) {
    double z = z_at(surface, T, kR);
    if (std::isnan(z) || z > z_cover) break;
    kR *= 1.5;
  }
  z_.reserve(n_k);
  k_.reserve(n_k);
  for (int i = 0; i < n_k; ++i) {
    double k = kL + (kR - kL) * i / (n_k - 1.0);
    double z = z_at(surface, T, k);
    if (std::isnan(z) || (!z_.empty() && !(z > z_.back()))) {
      ++n_dropped_;
      continue;
    }
    z_.push_back(z);
    k_.push_back(k);
  }
  if (z_.size() < 8) throw std::runtime_error("MarginalQuantile: degenerate smile");
}

namespace {
double lin_interp(const std::vector<double>& x, const std::vector<double>& y, double v) {
  size_t i = seg(x, v);  // extrapolates linearly with the end segments
  double t = (v - x[i]) / (x[i + 1] - x[i]);
  return y[i] + t * (y[i + 1] - y[i]);
}
}  // namespace
double MarginalQuantile::k_of_z(double z) const { return lin_interp(z_, k_, z); }
double MarginalQuantile::z_of_k(double k) const { return lin_interp(k_, z_, k); }

}  // namespace mfm
