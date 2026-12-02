#include "mfm/gaussian_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mfm/normal.hpp"

namespace mfm {

namespace {
constexpr double kCut = 9.0;  // |a| beyond this: Phi is 0/1 and phi is 0 to double precision

struct Pieces {
  // On segment j (y in [ys[j], ys[j+1]]), with t = y - ys[j]:
  //   g = c0 + c1 t + c2 t^2 + c3 t^3.  Zero-width segments have all c = 0.
  std::vector<double> c0, c1, c2, c3;
  double bL = 0, bR = 0;  // tail slopes
};

Pieces build_pieces(const std::vector<double>& ys, const std::vector<double>& gs,
                    Extrapolation ext, Interpolation interp) {
  const size_t M = ys.size();
  Pieces P;
  P.c0.assign(M - 1, 0.0);
  P.c1.assign(M - 1, 0.0);
  P.c2.assign(M - 1, 0.0);
  P.c3.assign(M - 1, 0.0);
  std::vector<double> h(M - 1), del(M - 1);
  for (size_t j = 0; j + 1 < M; ++j) {
    h[j] = ys[j + 1] - ys[j];
    if (h[j] < 0) throw std::invalid_argument("gaussian_expectation: ys must be non-decreasing");
    del[j] = h[j] > 0 ? (gs[j + 1] - gs[j]) / h[j] : 0.0;
  }
  std::vector<double> slope(M, 0.0);
  if (interp == Interpolation::Cubic) {
    for (size_t j = 0; j < M; ++j) {
      bool hasL = j > 0 && h[j - 1] > 0, hasR = j + 1 < M && h[j] > 0;
      if (hasL && hasR)
        slope[j] = (h[j - 1] * del[j] + h[j] * del[j - 1]) / (h[j - 1] + h[j]);
      else if (hasL) slope[j] = del[j - 1];
      else if (hasR) slope[j] = del[j];
    }
  }
  for (size_t j = 0; j + 1 < M; ++j) {
    if (!(h[j] > 0)) continue;
    P.c0[j] = gs[j];
    if (interp == Interpolation::Linear) {
      P.c1[j] = del[j];
    } else {
      double m0 = slope[j], m1 = slope[j + 1];
      P.c1[j] = m0;
      P.c2[j] = (3 * del[j] - 2 * m0 - m1) / h[j];
      P.c3[j] = (m0 + m1 - 2 * del[j]) / (h[j] * h[j]);
    }
  }
  if (ext == Extrapolation::Linear) {
    // End slopes from the last non-degenerate segments.
    for (size_t j = 0; j + 1 < M; ++j) if (h[j] > 0) { P.bL = del[j]; break; }
    for (size_t j = M - 1; j-- > 0;) if (h[j] > 0) { P.bR = del[j]; break; }
  }
  return P;
}

double eval_at(const std::vector<double>& ys, const std::vector<double>& gs, const Pieces& P,
               double x) {
  const size_t M = ys.size();
  if (x <= ys[0]) return gs[0] + P.bL * (x - ys[0]);
  if (x >= ys[M - 1]) return gs[M - 1] + P.bR * (x - ys[M - 1]);
  size_t j = static_cast<size_t>(std::upper_bound(ys.begin(), ys.end(), x) - ys.begin()) - 1;
  double t = x - ys[j];
  return P.c0[j] + t * (P.c1[j] + t * (P.c2[j] + t * P.c3[j]));
}
}  // namespace

void gaussian_expectation(const std::vector<double>& ys, const std::vector<double>& gs,
                          const std::vector<double>& xs, double s, std::vector<double>& out,
                          Extrapolation ext, Interpolation interp) {
  const size_t M = ys.size();
  if (M == 0 || gs.size() != M) throw std::invalid_argument("gaussian_expectation: size mismatch");
  out.assign(xs.size(), 0.0);
  if (M == 1) {
    std::fill(out.begin(), out.end(), gs[0]);
    return;
  }
  const Pieces P = build_pieces(ys, gs, ext, interp);
  if (!(s > 1e-14)) {
    for (size_t m = 0; m < xs.size(); ++m) out[m] = eval_at(ys, gs, P, xs[m]);
    return;
  }
  const double inv_s = 1.0 / s;

#pragma omp parallel
  {
    // Node quantities at a_j = (ys[j] - x) / s.
    std::vector<double> A(M), Pc(M), Qc(M), ph(M);
#pragma omp for schedule(static)
    for (long mm = 0; mm < static_cast<long>(xs.size()); ++mm) {
      const double x = xs[mm];
      const size_t lo = static_cast<size_t>(
          std::lower_bound(ys.begin(), ys.end(), x - kCut * s) - ys.begin());
      const size_t hi = static_cast<size_t>(
          std::upper_bound(ys.begin(), ys.end(), x + kCut * s) - ys.begin());
      for (size_t j = lo; j < hi; ++j) {
        double a = (ys[j] - x) * inv_s;
        A[j] = a;
        if (a < 0) { Pc[j] = norm_cdf(a); Qc[j] = 1.0 - Pc[j]; }
        else { Qc[j] = norm_sf(a); Pc[j] = 1.0 - Qc[j]; }
        ph[j] = norm_pdf(a);
      }
      // Values outside [lo, hi) are the |a| > kCut limits.
      auto a_ = [&](size_t j) { return j < lo ? -kCut : (j >= hi ? kCut : A[j]); };
      auto P_ = [&](size_t j) { return j < lo ? 0.0 : (j >= hi ? 1.0 : Pc[j]); };
      auto Q_ = [&](size_t j) { return j < lo ? 1.0 : (j >= hi ? 0.0 : Qc[j]); };
      auto p_ = [&](size_t j) { return (j < lo || j >= hi) ? 0.0 : ph[j]; };

      double sum = 0.0;
      if (lo == 0) {  // left tail (-inf, y0): linear
        double c = gs[0] + P.bL * (x - ys[0]);
        sum += c * P_(0) - P.bL * s * p_(0);
      }
      const size_t j0 = lo > 0 ? lo - 1 : 0;
      const size_t j1 = std::min(hi, M - 1);
      for (size_t j = j0; j < j1; ++j) {
        if (!(ys[j + 1] > ys[j])) continue;  // jump node: zero-width segment
        const double a = a_(j), b = a_(j + 1);
        const double pa = p_(j), pb = p_(j + 1);
        const double M0 = a > 0 ? Q_(j) - Q_(j + 1) : P_(j + 1) - P_(j);
        const double M1 = pa - pb;
        const double M2 = M0 + a * pa - b * pb;
        const double M3 = (a * a + 2) * pa - (b * b + 2) * pb;
        const double e = x - ys[j];
        const double c0 = P.c0[j], c1 = P.c1[j], c2 = P.c2[j], c3 = P.c3[j];
        const double q0 = c0 + e * (c1 + e * (c2 + e * c3));
        const double q1 = s * (c1 + e * (2 * c2 + 3 * c3 * e));
        const double q2 = s * s * (c2 + 3 * c3 * e);
        const double q3 = s * s * s * c3;
        sum += q0 * M0 + q1 * M1 + q2 * M2 + q3 * M3;
      }
      if (hi == M) {  // right tail (y_{M-1}, inf): linear
        double c = gs[M - 1] + P.bR * (x - ys[M - 1]);
        sum += c * Q_(M - 1) + P.bR * s * p_(M - 1);
      }
      out[mm] = sum;
    }
  }
}

}  // namespace mfm
