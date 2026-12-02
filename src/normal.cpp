#include "mfm/normal.hpp"

#include <algorithm>
#include <limits>

namespace mfm {

double norm_inv(double p) {
  if (!(p > 0.0)) return -std::numeric_limits<double>::infinity();
  if (!(p < 1.0)) return std::numeric_limits<double>::infinity();
  // Acklam's rational approximation.
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                             -2.759285104469687e+02, 1.383577518672690e+02,
                             -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                             -1.556989798598866e+02, 6.680131188771972e+01,
                             -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                             -2.400758277161838e+00, -2.549732539343734e+00,
                             4.374664141464968e+00,  2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                             2.445134137142996e+00, 3.754408661907416e+00};
  const double plow = 0.02425;
  double x;
  if (p < plow) {
    double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else if (p <= 1.0 - plow) {
    double q = p - 0.5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  } else {
    double q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  // Two Halley steps. Work in the tail that keeps relative precision.
  for (int it = 0; it < 2; ++it) {
    // e = Phi(x) - p, evaluated in the tail that keeps precision.
    double e = (x <= 0.0) ? norm_cdf(x) - p : (1.0 - p) - norm_sf(x);
    double u = e * kSqrt2Pi * std::exp(0.5 * x * x);
    x = x - u / (1.0 + 0.5 * x * u);
  }
  return x;
}

double black_price(double F, double K, double w, bool is_call) {
  if (w <= 0.0) return is_call ? std::max(F - K, 0.0) : std::max(K - F, 0.0);
  const double sw = std::sqrt(w);
  const double d1 = (std::log(F / K) + 0.5 * w) / sw;
  const double d2 = d1 - sw;
  if (is_call) return F * norm_cdf(d1) - K * norm_cdf(d2);
  return K * norm_cdf(-d2) - F * norm_cdf(-d1);
}

double black_implied_total_var(double price, double F, double K, bool is_call) {
  const double intrinsic = is_call ? std::max(F - K, 0.0) : std::max(K - F, 0.0);
  const double upper = is_call ? F : K;
  if (!(price > intrinsic) || !(price < upper)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  // Bisection on s = sqrt(w); price is increasing in s.
  double lo = 0.0, hi = 1.0;
  while (black_price(F, K, hi * hi, is_call) < price && hi < 64.0) hi *= 2.0;
  for (int it = 0; it < 200 && hi - lo > 1e-15 * hi; ++it) {
    double mid = 0.5 * (lo + hi);
    if (black_price(F, K, mid * mid, is_call) < price) lo = mid; else hi = mid;
  }
  double s = 0.5 * (lo + hi);
  return s * s;
}

}  // namespace mfm
