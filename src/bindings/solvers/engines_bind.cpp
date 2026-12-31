// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#include "engines_bind.h"
#include "hven_options_bind.h"
#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/solvers/engines.h"
#include "tycho/detail/solvers/nlp_backend.h"

#include <map>
#include <optional>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

using namespace tycho;
using namespace tycho::solvers;

namespace {

template <class Engine> std::string engine_repr(const Engine &self) {
    return fmt::format("{}({} options changed)", Engine::name(), count_changed(self.options()));
}

/// Docstring of `options` on both of hven's engines.
constexpr const char *kOptionsDoc =
    R"doc(View of this engine's options, addressed by hven's names.

Reading returns an EngineOptions view that points into this engine and keeps it alive.
Assigning a dict applies every entry, or none if one of them is refused.

``common.time_limit_seconds`` holds for each stage (presolve, main, polish) and
for each mesh iteration separately, not for the whole solve() call.)doc";

} // namespace

void TychoBind<IpmSolver>::build(nb::module_ &m) {
    auto obj = nb::class_<IpmSolver>(
        m, "IpmSolver",
        "The interior-point engine handle: the options a stage runs under and a live engine "
        "that keeps its matrix analysis from one solve to the next.");
    obj.def(
        "__init__",
        [](IpmSolver *self, nb::object options, std::optional<std::string> preset) {
            hven::IpmOptions opts = IpmSolver::default_options();
            if (preset.has_value()) {
                hven::IpmOptions preset_opts = hven::ipm_preset(*preset);
                preset_opts.common.verbosity = opts.common.verbosity;
                preset_opts.common.threads = opts.common.threads;
                opts = std::move(preset_opts);
            }
            if (!options.is_none()) {
                update_options(opts, options);
            }
            new (self) IpmSolver(std::move(opts));
        },
        nb::arg("options") = nb::none(), nb::arg("preset") = nb::none(),
        R"doc(Construct an IpmSolver.

Parameters
----------
options : dict | None, optional
    Option overrides keyed by hven's names. Enum options take the
    enumerator name as a string.
preset : str | None, optional
    One of "classic", "filter_l1", "soc_recovery_l1", "soc_proximal" and
    "merit_l1". A preset replaces every option except the verbosity
    and the thread count; ``options`` is applied on top of it.
)doc");

    // The view points into this engine, so keep the engine alive while the view lives.
    obj.def_prop_rw(
        "options", [](IpmSolver &self) { return EngineOptionsView{&self.options(), &self}; },
        [](IpmSolver &self, nb::handle values) { update_options(self.options(), values, &self); },
        nb::for_getter(nb::keep_alive<0, 1>()), kOptionsDoc);

    obj.def_prop_ro(
        "name", [](const IpmSolver &) { return std::string(IpmSolver::name()); },
        "Engine class name.");
    obj.def("__repr__", [](const IpmSolver &self) { return engine_repr(self); });
}

void TychoBind<SqpSolver>::build(nb::module_ &m) {
    auto obj = nb::class_<SqpSolver>(m, "SqpSolver",
                                     "The SQP engine handle: owns the options a stage runs under.");
    obj.def(
        "__init__",
        [](SqpSolver *self, nb::object options) {
            hven::SqpOptions opts = SqpSolver::default_options();
            if (!options.is_none()) {
                update_options(opts, options);
            }
            new (self) SqpSolver(opts);
        },
        nb::arg("options") = nb::none(),
        R"doc(Construct an SqpSolver.

Parameters
----------
options : dict | None, optional
    Option overrides keyed by hven's names. Enum options take the
    enumerator name as a string.
)doc");

    // The view points into this engine, so keep the engine alive while the view lives.
    obj.def_prop_rw(
        "options", [](SqpSolver &self) { return EngineOptionsView{&self.options(), &self}; },
        [](SqpSolver &self, nb::handle values) { update_options(self.options(), values, &self); },
        nb::for_getter(nb::keep_alive<0, 1>()), kOptionsDoc);

    obj.def_prop_ro(
        "name", [](const SqpSolver &) { return std::string(SqpSolver::name()); },
        "Engine class name.");
    obj.def("__repr__", [](const SqpSolver &self) { return engine_repr(self); });
}

void TychoBind<IpoptSolver>::build(nb::module_ &m) {
    nb::class_<IpoptSolver>(
        m, "IpoptSolver",
        "Ipopt as a peer engine handle. Constructible only when the backend is compiled in "
        "(ENABLE_IPOPT); otherwise raises RuntimeError.")
        .def(nb::init<>())
        .def_prop_rw(
            "options", [](const IpoptSolver &self) { return self.options(); },
            [](IpoptSolver &self, const std::map<std::string, std::string> &opts) {
                change_idle_engine(&self, [&] { self.options() = opts; });
            },
            "String key/value options forwarded verbatim to Ipopt. Reading this attribute "
            "returns a copy; assign a whole dict to change it.")
        .def("__repr__", [](const IpoptSolver &self) {
            return fmt::format("IpoptSolver({} options changed)", self.options().size());
        });

    m.def("ipopt_available", &ipopt_backend::available,
          "True when this build was configured with ENABLE_IPOPT.");
}
