// Conditional expectation under a Gaussian increment:
//   out[m] = E[ g(x_m + s Z) ],  Z ~ N(0, 1),
// where g is given on the non-decreasing grid ys (values gs), interpolated
// piecewise-linearly or by C1 cubic Hermite (three-point slopes), and
// extrapolated linearly (or flat) beyond the grid. Each polynomial piece is
// integrated against the Gaussian density in closed form (truncated normal
// moments up to order 3).
//
// Repeated nodes (ys[j] == ys[j+1]) encode a jump in g at that point and are
// integrated exactly; use Interpolation::Linear for such inputs.
#pragma once

#include <vector>

namespace mfm {

enum class Extrapolation { Linear, Flat };
enum class Interpolation { Linear, Cubic };

void gaussian_expectation(const std::vector<double>& ys, const std::vector<double>& gs,
                          const std::vector<double>& xs, double s, std::vector<double>& out,
                          Extrapolation ext = Extrapolation::Linear,
                          Interpolation interp = Interpolation::Cubic);

}  // namespace mfm
