#include "mfm/pricers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mfm {

namespace {
std::vector<double> vanilla(const std::vector<double>& S, double K, bool is_call) {
  std::vector<double> p(S.size());
  for (size_t j = 0; j < S.size(); ++j) p[j] = is_call ? std::max(S[j] - K, 0.0) : std::max(K - S[j], 0.0);
  return p;
}
}  // namespace

double price_european(const MarkovFunctionalModel& model, size_t d, double strike, bool is_call) {
  if (d < 1 || d > model.n_dates()) throw std::out_of_range("price_european: bad date index");
  return model.present_value(d, vanilla(model.asset_grid(d), strike, is_call));
}

BermudanResult price_bermudan(const MarkovFunctionalModel& model, double strike, bool is_call,
                              const std::vector<bool>& exercisable) {
  const size_t n = model.n_dates();
  if (exercisable.size() != n) throw std::invalid_argument("price_bermudan: one flag per date");
  BermudanResult res;
  res.exercise_boundary.assign(n, std::numeric_limits<double>::quiet_NaN());
  std::vector<double> V = vanilla(model.asset_grid(n), strike, is_call);
  res.european = model.present_value(n, V);
  for (size_t d = n; d >= 2; --d) {
    std::vector<double> cont = model.rollback(d, V);
    const size_t dp = d - 1;
    if (exercisable[dp - 1]) {
      std::vector<double> S = model.asset_grid(dp);
      std::vector<double> ex = vanilla(S, strike, is_call);
      // Boundary: asset level where exercise first becomes optimal, found by
      // linear interpolation of (exercise - continuation) on the grid.
      double bnd = std::numeric_limits<double>::quiet_NaN();
      if (is_call) {
        for (size_t j = S.size() - 1; j >= 1; --j) {
          double g1 = ex[j] - cont[j], g0 = ex[j - 1] - cont[j - 1];
          if (g1 >= 0 && g0 < 0 && ex[j] > 0) { bnd = S[j - 1] + (S[j] - S[j - 1]) * (-g0) / (g1 - g0); break; }
        }
      } else {
        for (size_t j = 0; j + 1 < S.size(); ++j) {
          double g0 = ex[j] - cont[j], g1 = ex[j + 1] - cont[j + 1];
          if (g0 >= 0 && g1 < 0 && ex[j] > 0) { bnd = S[j] + (S[j + 1] - S[j]) * g0 / (g0 - g1); break; }
        }
      }
      res.exercise_boundary[dp - 1] = bnd;
      for (size_t j = 0; j < cont.size(); ++j) cont[j] = std::max(cont[j], ex[j]);
    }
    V.swap(cont);
  }
  res.exercise_boundary[n - 1] = strike;
  res.price = model.rollback(1, V)[0];
  return res;
}

namespace {
// Applies a knock-out at one date on the model grid. The knock boundary x* is
// located by log-linear interpolation of S and inserted as a repeated node so
// the jump in value is integrated exactly by the Gaussian kernel.
void apply_knock(const std::vector<double>& x, const std::vector<double>& S,
                 const std::vector<double>& alive, double barrier, bool is_up, double rebate,
                 std::vector<double>& ys, std::vector<double>& gs) {
  const size_t N = x.size();
  ys.clear();
  gs.clear();
  // First index on the "upper" side of the barrier.
  size_t j = 0;
  while (j < N && (is_up ? S[j] < barrier : S[j] <= barrier)) ++j;
  auto dead = [&](size_t i) { return is_up ? i >= j : i < j; };
  if (j == 0 || j == N) {  // barrier off the grid: no jump inside
    ys = x;
    gs.resize(N);
    for (size_t i = 0; i < N; ++i) gs[i] = dead(i) ? rebate : alive[i];
    return;
  }
  const double th = (std::log(barrier) - std::log(S[j - 1])) / (std::log(S[j]) - std::log(S[j - 1]));
  const double xs = x[j - 1] + th * (x[j] - x[j - 1]);
  const double vs = alive[j - 1] + th * (alive[j] - alive[j - 1]);
  for (size_t i = 0; i < j; ++i) { ys.push_back(x[i]); gs.push_back(dead(i) ? rebate : alive[i]); }
  ys.push_back(xs); gs.push_back(is_up ? vs : rebate);
  ys.push_back(xs); gs.push_back(is_up ? rebate : vs);
  for (size_t i = j; i < N; ++i) { ys.push_back(x[i]); gs.push_back(dead(i) ? rebate : alive[i]); }
}
}  // namespace

double price_barrier_knockout(const MarkovFunctionalModel& model, double strike, bool is_call,
                              double barrier, bool is_up, const std::vector<bool>& monitored,
                              double rebate) {
  const size_t n = model.n_dates();
  if (monitored.size() != n) throw std::invalid_argument("price_barrier_knockout: one flag per date");
  if (!(barrier > 0)) throw std::invalid_argument("price_barrier_knockout: barrier must be > 0");
  std::vector<double> ys = model.x_grid(n);
  std::vector<double> gs = vanilla(model.asset_grid(n), strike, is_call);
  if (monitored[n - 1]) {
    std::vector<double> alive = gs;
    apply_knock(model.x_grid(n), model.asset_grid(n), alive, barrier, is_up, rebate, ys, gs);
  }
  for (size_t d = n; d >= 1; --d) {
    std::vector<double> cont =
        model.expectation_on(d, ys, gs, Extrapolation::Linear, Interpolation::Cubic);
    const double df = model.discount(d) / model.discount(d - 1);
    for (double& v : cont) v *= df;
    if (d == 1) return cont[0];
    const size_t dp = d - 1;
    if (monitored[dp - 1]) {
      apply_knock(model.x_grid(dp), model.asset_grid(dp), cont, barrier, is_up, rebate, ys, gs);
    } else {
      ys = model.x_grid(dp);
      gs.swap(cont);
    }
  }
  return 0.0;  // unreachable
}

}  // namespace mfm
