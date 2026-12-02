#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mfm/gaussian_kernel.hpp"
#include "mfm/model.hpp"
#include "mfm/normal.hpp"
#include "mfm/pricers.hpp"
#include "mfm/vol_surface.hpp"

namespace py = pybind11;
using namespace mfm;

PYBIND11_MODULE(_mfm, m) {
  m.doc() = "Markov functional model (single asset) - C++ core";

  m.def("norm_inv", &norm_inv);
  m.def("black_price", &black_price, py::arg("F"), py::arg("K"), py::arg("w"), py::arg("is_call"));
  m.def("black_implied_total_var", &black_implied_total_var, py::arg("price"), py::arg("F"),
        py::arg("K"), py::arg("is_call"));

  py::enum_<Extrapolation>(m, "Extrapolation")
      .value("Linear", Extrapolation::Linear)
      .value("Flat", Extrapolation::Flat);
  py::enum_<Interpolation>(m, "Interpolation")
      .value("Linear", Interpolation::Linear)
      .value("Cubic", Interpolation::Cubic);
  m.def(
      "gaussian_expectation",
      [](const std::vector<double>& ys, const std::vector<double>& gs,
         const std::vector<double>& xs, double s, Extrapolation ext, Interpolation interp) {
        std::vector<double> out;
        gaussian_expectation(ys, gs, xs, s, out, ext, interp);
        return out;
      },
      py::arg("ys"), py::arg("gs"), py::arg("xs"), py::arg("s"),
      py::arg("ext") = Extrapolation::Linear, py::arg("interp") = Interpolation::Cubic);

  py::class_<SmileSlice, std::shared_ptr<SmileSlice>>(m, "SmileSlice")
      .def_property_readonly("expiry", &SmileSlice::expiry)
      .def("w", &SmileSlice::w)
      .def("dw", &SmileSlice::dw)
      .def("d2w", &SmileSlice::d2w);
  py::class_<SviSlice, SmileSlice, std::shared_ptr<SviSlice>>(m, "SviSlice")
      .def(py::init<double, double, double, double, double, double>(), py::arg("T"), py::arg("a"),
           py::arg("b"), py::arg("rho"), py::arg("m"), py::arg("sigma"))
      .def_readonly("a", &SviSlice::a)
      .def_readonly("b", &SviSlice::b)
      .def_readonly("rho", &SviSlice::rho)
      .def_readonly("m", &SviSlice::m)
      .def_readonly("sigma", &SviSlice::sigma);
  py::class_<SplineSlice, SmileSlice, std::shared_ptr<SplineSlice>>(m, "SplineSlice")
      .def(py::init<double, std::vector<double>, std::vector<double>>(), py::arg("T"),
           py::arg("k"), py::arg("w"));

  py::class_<VolSurface>(m, "VolSurface")
      .def(py::init([](const std::vector<std::shared_ptr<SmileSlice>>& s) {
             return VolSurface(std::vector<SlicePtr>(s.begin(), s.end()));
           }),
           py::arg("slices"))
      .def("total_var", &VolSurface::total_var, py::arg("T"), py::arg("k"))
      .def("dtotal_var_dk", &VolSurface::dtotal_var_dk, py::arg("T"), py::arg("k"))
      .def("implied_vol", &VolSurface::implied_vol, py::arg("T"), py::arg("k"))
      .def("durrleman_g", &VolSurface::durrleman_g, py::arg("T"), py::arg("k"))
      .def("arbitrage_report", &VolSurface::arbitrage_report, py::arg("k_min") = -2.0,
           py::arg("k_max") = 2.0, py::arg("n_k") = 401);

  py::class_<MarginalQuantile>(m, "MarginalQuantile")
      .def(py::init<const VolSurface&, double, int, double>(), py::arg("surface"), py::arg("T"),
           py::arg("n_k") = 4001, py::arg("z_cover") = 9.0)
      .def("k_of_z", &MarginalQuantile::k_of_z)
      .def("z_of_k", &MarginalQuantile::z_of_k)
      .def_property_readonly("n_dropped", &MarginalQuantile::n_dropped);

  py::enum_<CalibrationMode>(m, "CalibrationMode")
      .value("Bass", CalibrationMode::Bass)
      .value("TerminalFunctional", CalibrationMode::TerminalFunctional)
      .value("ExactMarginals", CalibrationMode::ExactMarginals);

  py::class_<ModelConfig>(m, "ModelConfig")
      .def(py::init<>())
      .def_readwrite("n_grid", &ModelConfig::n_grid)
      .def_readwrite("z_max", &ModelConfig::z_max)
      .def_readwrite("mode", &ModelConfig::mode)
      .def_readwrite("mean_reversion", &ModelConfig::mean_reversion)
      .def_readwrite("calib_log_moneyness", &ModelConfig::calib_log_moneyness)
      .def_readwrite("quantile_points", &ModelConfig::quantile_points)
      .def_readwrite("bass_points_per_sd", &ModelConfig::bass_points_per_sd)
      .def_readwrite("bass_max_iter", &ModelConfig::bass_max_iter)
      .def_readwrite("bass_tol", &ModelConfig::bass_tol)
      .def_readwrite("bass_accept", &ModelConfig::bass_accept)
      .def_readwrite("bass_max_grid", &ModelConfig::bass_max_grid);

  py::class_<CalibrationReport>(m, "CalibrationReport")
      .def_readonly("step_std", &CalibrationReport::step_std)
      .def_readonly("atm_vol_error", &CalibrationReport::atm_vol_error)
      .def_readonly("mean_error", &CalibrationReport::mean_error)
      .def_readonly("martingale_rms", &CalibrationReport::martingale_rms)
      .def_readonly("quantile_dropped", &CalibrationReport::quantile_dropped)
      .def_readonly("iterations", &CalibrationReport::iterations)
      .def_readonly("residual", &CalibrationReport::residual)
      .def_readonly("converged", &CalibrationReport::converged);

  py::class_<MarkovFunctionalModel>(m, "MarkovFunctionalModel")
      .def(py::init<const VolSurface&, double, std::vector<double>, std::vector<double>,
                    std::vector<double>, ModelConfig>(),
           py::arg("surface"), py::arg("spot"), py::arg("times"), py::arg("forwards"),
           py::arg("discounts"), py::arg("config") = ModelConfig{},
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("n_dates", &MarkovFunctionalModel::n_dates)
      .def_property_readonly("spot", &MarkovFunctionalModel::spot)
      .def_property_readonly("times", &MarkovFunctionalModel::times)
      .def_property_readonly("forwards", &MarkovFunctionalModel::forwards)
      .def_property_readonly("discounts", &MarkovFunctionalModel::discounts)
      .def_property_readonly("report", &MarkovFunctionalModel::report)
      .def("x_grid", &MarkovFunctionalModel::x_grid, py::arg("d"))
      .def("start_map", &MarkovFunctionalModel::start_map, py::arg("d"))
      .def("step_std", &MarkovFunctionalModel::step_std, py::arg("d"))
      .def("asset_grid", &MarkovFunctionalModel::asset_grid, py::arg("d"))
      .def("discount", &MarkovFunctionalModel::discount, py::arg("d"))
      .def("rollback", &MarkovFunctionalModel::rollback, py::arg("d"), py::arg("values"),
           py::arg("ext") = Extrapolation::Linear, py::arg("interp") = Interpolation::Cubic)
      .def("expectation", &MarkovFunctionalModel::expectation, py::arg("d"), py::arg("values"),
           py::arg("d0"), py::arg("ext") = Extrapolation::Linear,
           py::arg("interp") = Interpolation::Cubic)
      .def("expectation_on", &MarkovFunctionalModel::expectation_on, py::arg("d"), py::arg("ys"),
           py::arg("values"), py::arg("ext") = Extrapolation::Linear,
           py::arg("interp") = Interpolation::Cubic)
      .def("present_value", &MarkovFunctionalModel::present_value, py::arg("d"),
           py::arg("values"), py::arg("ext") = Extrapolation::Linear,
           py::arg("interp") = Interpolation::Cubic);

  py::class_<BermudanResult>(m, "BermudanResult")
      .def_readonly("price", &BermudanResult::price)
      .def_readonly("european", &BermudanResult::european)
      .def_readonly("exercise_boundary", &BermudanResult::exercise_boundary);

  m.def("price_european", &price_european, py::arg("model"), py::arg("d"), py::arg("strike"),
        py::arg("is_call"));
  m.def("price_bermudan", &price_bermudan, py::arg("model"), py::arg("strike"),
        py::arg("is_call"), py::arg("exercisable"));
  m.def("price_barrier_knockout", &price_barrier_knockout, py::arg("model"), py::arg("strike"),
        py::arg("is_call"), py::arg("barrier"), py::arg("is_up"), py::arg("monitored"),
        py::arg("rebate") = 0.0);
}
