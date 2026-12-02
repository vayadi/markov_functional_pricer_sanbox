// Standalone C++ usage: equity-index-like SVI surface, martingale MF model,
// Bermudan put and a discretely monitored down-and-out put.
#include <cmath>
#include <cstdio>
#include <memory>

#include "mfm/model.hpp"
#include "mfm/normal.hpp"
#include "mfm/pricers.hpp"

using namespace mfm;

int main() {
  const double S0 = 100.0, r = 0.04, q = 0.015;
  // Skewed index-style SVI slices (T, a, b, rho, m, sigma).
  std::vector<SlicePtr> slices;
  const double Ts[] = {0.25, 0.5, 1.0, 2.0, 3.0};
  for (double T : Ts) {
    double atm = 0.04 * T + 0.002 * std::sqrt(T);  // rough term structure
    slices.push_back(std::make_shared<SviSlice>(T, atm * 0.6, 0.10 * std::sqrt(T), -0.7, 0.05,
                                                0.15 * std::sqrt(T)));
  }
  VolSurface surface(slices);

  std::vector<double> times, F, D;
  for (int i = 1; i <= 12; ++i) {  // quarterly to 3y
    double T = 0.25 * i;
    times.push_back(T);
    F.push_back(S0 * std::exp((r - q) * T));
    D.push_back(std::exp(-r * T));
  }
  ModelConfig cfg;
  cfg.mode = CalibrationMode::Bass;
  MarkovFunctionalModel model(surface, S0, times, F, D, cfg);

  std::printf("date     T   iters  ATM vol err   mart.rms\n");
  const auto& rep = model.report();
  for (size_t i = 0; i < times.size(); ++i)
    std::printf("%4zu %5.2f  %5d  %10.2e  %9.2e\n", i + 1, times[i], rep.iterations[i],
                rep.atm_vol_error[i], rep.martingale_rms[i]);

  std::vector<bool> all(times.size(), true);
  BermudanResult b = price_bermudan(model, 100.0, false, all);
  std::printf("\nBermudan put K=100, 3y quarterly: %.4f (European %.4f)\n", b.price, b.european);
  double dao = price_barrier_knockout(model, 100.0, false, 75.0, false, all);
  std::printf("Down-and-out put K=100 B=75 quarterly monitoring: %.4f\n", dao);
  return 0;
}
