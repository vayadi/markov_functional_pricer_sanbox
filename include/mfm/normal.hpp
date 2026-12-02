// Normal distribution utilities and Black (forward) pricing.
#pragma once

#include <cmath>

namespace mfm {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;
constexpr double kSqrt2Pi = 2.50662827463100050242;

inline double norm_pdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }
// Phi(x), accurate in the lower tail.
inline double norm_cdf(double x) { return 0.5 * std::erfc(-x * kInvSqrt2); }
// 1 - Phi(x), accurate in the upper tail.
inline double norm_sf(double x) { return 0.5 * std::erfc(x * kInvSqrt2); }

// Inverse of Phi, full double precision (Acklam + Halley refinement).
double norm_inv(double p);

// Undiscounted Black price on forward F, strike K, total variance w = sigma^2 T.
double black_price(double F, double K, double w, bool is_call);

// Inverts black_price for total variance. Returns NaN if the price is outside
// the no-arbitrage bounds.
double black_implied_total_var(double price, double F, double K, bool is_call);

}  // namespace mfm
