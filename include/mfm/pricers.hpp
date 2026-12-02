// Backward-induction pricers on the Markov functional lattice.
// Date indices follow the model: d = 1..n is model date T_{d-1} (0-based).
#pragma once

#include <vector>

#include "mfm/model.hpp"

namespace mfm {

double price_european(const MarkovFunctionalModel& model, size_t d, double strike, bool is_call);

struct BermudanResult {
  double price = 0.0;
  double european = 0.0;               // same payoff, exercise only at the last date
  std::vector<double> exercise_boundary;  // asset level per date, NaN if none
};

// Exercise allowed on dates where exercisable[d-1] is true; the last date is
// always an exercise date (final payoff).
BermudanResult price_bermudan(const MarkovFunctionalModel& model, double strike, bool is_call,
                              const std::vector<bool>& exercisable);

// Discretely monitored knock-out: the option dies on any monitored date where
// the asset is beyond the barrier (S >= B for up, S <= B for down), paying
// `rebate` at that date. Pays the vanilla payoff at the last date if alive.
double price_barrier_knockout(const MarkovFunctionalModel& model, double strike, bool is_call,
                              double barrier, bool is_up, const std::vector<bool>& monitored,
                              double rebate = 0.0);

}  // namespace mfm
