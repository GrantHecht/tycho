// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#include "solve_types_bind.h"
#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/solvers/solve_types.h"
#include <hven/core/solver_status.h>
#include <hven/model/structure_identity.h>
#include <hven/warmstart/warm_start.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

using namespace tycho;
using namespace tycho::solvers;
using hven::DeclarationKey;
using hven::SolveStatus;
using hven::StopReason;
using hven::WarmExtension;
using hven::WarmStart;

namespace {

// bytes <-> std::vector<std::byte>, used for WarmExtension::payload and for
// WarmStart's own byte-serialized pickling below.
nb::bytes bytes_from_byte_vector(const std::vector<std::byte> &v) {
    return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
}

std::vector<std::byte> byte_vector_from_bytes(const nb::bytes &b) {
    std::vector<std::byte> v(b.size());
    if (!v.empty()) {
        std::memcpy(v.data(), b.data(), b.size());
    }
    return v;
}

} // namespace

void TychoBind<SolveResult>::build(nb::module_ &m) {
    nb::enum_<Mode>(m, "Mode",
                    "Which objective a solve() call pursued: drive to optimality, or only to "
                    "feasibility.")
        .value("Optimal", Mode::Optimal)
        .value("Feasible", Mode::Feasible);

    nb::enum_<SolveStatus>(
        m, "SolveStatus",
        "The verdict on a whole solve. kOptimal and kAcceptable are the two that mean the answer "
        "can be used.")
        .value("kOptimal", SolveStatus::kOptimal, "Converged to the requested tolerances.")
        .value("kAcceptable", SolveStatus::kAcceptable,
               "Met the acceptable tolerance ladder; still a usable answer.")
        .value("kIterationLimit", SolveStatus::kIterationLimit, "Reached the major-iteration cap.")
        .value("kInfeasible", SolveStatus::kInfeasible,
               "Stopped at a point that still violates the constraints.")
        .value("kStalled", SolveStatus::kStalled, "Stopped making progress.")
        .value("kDiverging", SolveStatus::kDiverging, "The iteration diverged.")
        .value("kNumericalError", SolveStatus::kNumericalError,
               "Stopped on a numerical failure or non-finite value.")
        .value("kInterrupted", SolveStatus::kInterrupted,
               "A callback, stop request, or exception ended the solve.")
        .value("kWorkLimit", SolveStatus::kWorkLimit, "Reached a deterministic work ceiling.")
        .value("kTimeLimit", SolveStatus::kTimeLimit, "Reached the wall-clock time limit.");

    nb::enum_<StopReason>(m, "StopReason",
                          "Why a solve ended, beside its status. kNone means the status names the "
                          "cause on its own.")
        .value("kNone", StopReason::kNone, "The status names the cause on its own.")
        .value("kCallbackStop", StopReason::kCallbackStop,
               "The per-iteration callback asked to stop.")
        .value("kStopRequested", StopReason::kStopRequested,
               "The solve's stop token was signalled.")
        .value("kException", StopReason::kException, "An exception escaped the solve.")
        .value("kNonFiniteStart", StopReason::kNonFiniteStart,
               "The start point evaluated to a non-finite value, or the function reported that "
               "it cannot be evaluated at the start point.")
        .value("kNonFiniteIterate", StopReason::kNonFiniteIterate,
               "An iterate evaluated to a non-finite value or threw.")
        .value("kEvaluationFailure", StopReason::kEvaluationFailure,
               "Every trial evaluation of an iteration failed.")
        .value("kStageStalled", StopReason::kStageStalled,
               "A stage of the interior-point iteration stopped making progress.")
        .value("kRestorationLocallyInfeasible", StopReason::kRestorationLocallyInfeasible,
               "Feasibility restoration ended at a point that is still infeasible.")
        .value("kSubproblemFailure", StopReason::kSubproblemFailure,
               "The QP subproblem failed and no retry was left.")
        .value("kRestorationRefused", StopReason::kRestorationRefused,
               "Feasibility restoration was requested but could not be served.")
        .value("kRestorationNonFinite", StopReason::kRestorationNonFinite,
               "Restoration ended at a point where the model is not finite.")
        .value("kRestorationNoClaim", StopReason::kRestorationNoClaim,
               "Restoration converged without a usable claim.")
        .value("kRestorationFailed", StopReason::kRestorationFailed,
               "The restoration sub-solve ended with a numerical error.")
        .value("kSubproblemIterationLimit", StopReason::kSubproblemIterationLimit,
               "The QP subproblem hit its iteration cap and no retry was left.")
        .value("kTrustRegionFloor", StopReason::kTrustRegionFloor,
               "The trust-region radius reached its floor.")
        .value("kRestorationStalled", StopReason::kRestorationStalled,
               "The restoration phase stalled.")
        .value("kRestorationSecondOrderRefuted", StopReason::kRestorationSecondOrderRefuted,
               "Restoration found a lower-violation point but did not escape to it.")
        .value("kCallerStationarityStalled", StopReason::kCallerStationarityStalled,
               "The scaled solve stalled after its caller-unit stationarity guard refused the "
               "point.");

    // -------------------------------------------------------------------
    // DeclarationKey -- the warm-start currency's declaration-identity stamp.
    // -------------------------------------------------------------------
    nb::class_<DeclarationKey>(m, "DeclarationKey",
                               "The declared problem's identity stamp a WarmStart was taken "
                               "under. Engine-independent and treatment-independent by "
                               "construction -- see hven's structure_identity.h for the exact "
                               "coverage.")
        .def(nb::init<>())
        .def_rw("declaration_digest", &DeclarationKey::declaration_digest)
        .def_rw("bound_digest", &DeclarationKey::bound_digest)
        .def("digest", &DeclarationKey::digest,
             "The two conjuncts folded into one value, for diagnostics. Comparing folded "
             "digests is weaker than comparing keys -- prefer ==.")
        .def(
            "__eq__", [](const DeclarationKey &a, const DeclarationKey &b) { return a == b; },
            nb::is_operator())
        .def("__getstate__",
             [](const DeclarationKey &self) {
                 return std::make_tuple(self.declaration_digest, self.bound_digest);
             })
        .def("__setstate__",
             [](DeclarationKey &self, std::tuple<std::uint64_t, std::uint64_t> state) {
                 new (&self) DeclarationKey{std::get<0>(state), std::get<1>(state)};
             });

    // Every field above is writable and == compares values, so a hash would go
    // stale the moment a stored instance is edited; Python's rule for such a
    // type is to be unhashable.
    m.attr("DeclarationKey").attr("__hash__") = nb::none();

    // -------------------------------------------------------------------
    // WarmExtension -- one opaque engine extension (tag + payload bytes).
    // -------------------------------------------------------------------
    nb::class_<WarmExtension>(
        m, "WarmExtension",
        "One opaque engine extension carried by a WarmStart: a tag naming the producer and "
        "meaning, and payload bytes only that producer interprets.")
        .def(
            "__init__",
            [](WarmExtension *self, std::string tag, nb::bytes payload) {
                new (self) WarmExtension{std::move(tag), byte_vector_from_bytes(payload)};
            },
            nb::arg("tag"), nb::arg("payload"))
        .def_rw("tag", &WarmExtension::tag)
        .def_prop_rw(
            "payload",
            [](const WarmExtension &self) { return bytes_from_byte_vector(self.payload); },
            [](WarmExtension &self, nb::bytes payload) {
                self.payload = byte_vector_from_bytes(payload);
            })
        .def(
            "__eq__", [](const WarmExtension &a, const WarmExtension &b) { return a == b; },
            nb::is_operator())
        .def("__getstate__",
             [](const WarmExtension &self) {
                 return std::make_tuple(self.tag, bytes_from_byte_vector(self.payload));
             })
        .def("__setstate__", [](WarmExtension &self, std::tuple<std::string, nb::bytes> state) {
            new (&self)
                WarmExtension{std::get<0>(state), byte_vector_from_bytes(std::get<1>(state))};
        });

    // Every field above is writable and == compares values, so a hash would go
    // stale the moment a stored instance is edited; Python's rule for such a
    // type is to be unhashable.
    m.attr("WarmExtension").attr("__hash__") = nb::none();

    // -------------------------------------------------------------------
    // WarmStart -- the warm-start currency.
    //
    // Pickled via hven's own serialize_warm_start()/deserialize_warm_start()
    // (bit-exact, versioned byte form) rather than a field-by-field tuple:
    // the byte form is the currency's own versioned representation, so it
    // survives a field being added on the solver-library side.
    // -------------------------------------------------------------------
    nb::class_<WarmStart>(
        m, "WarmStart",
        "The warm-start currency: made by a solve and passed back with warm=. x is the point, z "
        "the bound multipliers (lower minus upper); the row multipliers are inside and are read "
        "from the SolveResult that carried it.")
        .def(nb::init<>())
        .def_prop_ro(
            "x", [](const WarmStart &self) { return self.x(); },
            "The primal point, declared width. A fresh copy on every access.")
        .def_prop_ro(
            "z", [](const WarmStart &self) { return self.z(); },
            "The bound multipliers z = zL - zU, declared width. A fresh copy on every access.")
        .def_prop_ro(
            "key", [](const WarmStart &self) { return self.key(); },
            "The DeclarationKey this value was taken under. A fresh copy on every access.")
        .def_prop_ro(
            "extensions", [](const WarmStart &self) { return self.extensions(); },
            "The opaque engine extensions the value carries. A fresh copy on every access.")
        .def("empty", &WarmStart::empty, "True when all four blocks are empty.")
        .def(
            "__eq__", [](const WarmStart &a, const WarmStart &b) { return a == b; },
            nb::is_operator())
        .def("__getstate__",
             [](const WarmStart &self) {
                 return bytes_from_byte_vector(hven::serialize_warm_start(self));
             })
        .def("__setstate__", [](WarmStart &self, const nb::bytes &state) {
            auto bytes = byte_vector_from_bytes(state);
            new (&self) WarmStart(hven::deserialize_warm_start(bytes));
        });

    m.attr("WarmStart").attr("__hash__") = nb::none();

    // -------------------------------------------------------------------
    // StageResult -- one solver stage's outcome.
    // -------------------------------------------------------------------
    nb::class_<StageResult>(
        m, "StageResult",
        "One solver stage's outcome: which stage it was, which engine ran it, and the "
        "numbers that describe how it finished.")
        .def(nb::init<>())
        .def_ro("role", &StageResult::role_, "\"presolve\" | \"main\" | \"polish\".")
        .def_ro("engine_name", &StageResult::engine_name_, "Engine class name, e.g. \"IpmSolver\".")
        .def_ro("mode", &StageResult::mode_,
                "Which objective this stage pursued: a presolve stage always runs "
                "Mode.Feasible, a polish stage always Mode.Optimal, a main stage whichever "
                "mode the call asked for. This is what tells a later solve whether the "
                "stage's multipliers price the objective it is about to minimize.")
        .def_ro("status", &StageResult::status_, "The verdict on this stage.")
        .def_ro("stop_reason", &StageResult::stop_reason_,
                "Which exit produced status; kNone where the status says it all.")
        .def_ro("message", &StageResult::message_,
                "Why the stage stopped, in one line. For people; never parsed.")
        .def_ro("iterations", &StageResult::iterations_)
        .def_ro("objective", &StageResult::objective_, "Caller's scale.")
        .def_ro("kkt_residual", &StageResult::kkt_residual_)
        .def_ro("eq_violation", &StageResult::eq_violation_, "Max-norm.")
        .def_ro("iq_violation", &StageResult::iq_violation_, "Max-norm.")
        .def_ro("wall_time_s", &StageResult::wall_time_s_)
        .def_prop_ro(
            "engine_details", [](const StageResult &self) { return self.engine_details_; },
            "Engine-specific numeric annex, as a plain dict.")
        .def_prop_ro(
            "engine_notes", [](const StageResult &self) { return self.engine_notes_; },
            "Engine-specific string annex, as a plain dict.")
        .def("__getstate__",
             [](const StageResult &self) {
                 return std::make_tuple(self.role_, self.engine_name_, self.mode_, self.status_,
                                        self.stop_reason_, self.message_, self.iterations_,
                                        self.objective_, self.kkt_residual_, self.eq_violation_,
                                        self.iq_violation_, self.wall_time_s_, self.engine_details_,
                                        self.engine_notes_);
             })
        .def("__setstate__",
             [](StageResult &self,
                std::tuple<std::string, std::string, Mode, SolveStatus, StopReason, std::string,
                           int, double, double, double, double, double,
                           std::map<std::string, double>, std::map<std::string, std::string>>
                    state) {
                 new (&self) StageResult{};
                 self.role_ = std::get<0>(state);
                 self.engine_name_ = std::get<1>(state);
                 self.mode_ = std::get<2>(state);
                 self.status_ = std::get<3>(state);
                 self.stop_reason_ = std::get<4>(state);
                 self.message_ = std::get<5>(state);
                 self.iterations_ = std::get<6>(state);
                 self.objective_ = std::get<7>(state);
                 self.kkt_residual_ = std::get<8>(state);
                 self.eq_violation_ = std::get<9>(state);
                 self.iq_violation_ = std::get<10>(state);
                 self.wall_time_s_ = std::get<11>(state);
                 self.engine_details_ = std::get<12>(state);
                 self.engine_notes_ = std::get<13>(state);
             });

    // -------------------------------------------------------------------
    // PhaseResult -- one OCP phase's slice of a solve.
    // -------------------------------------------------------------------
    nb::class_<PhaseResult>(
        m, "PhaseResult",
        "One OCP phase's slice of a solve, keyed the same way as the OCP itself (index == 0 "
        "for a single Phase, no OCP). Every field is a snapshot taken at solve time.")
        .def(nb::init<>())
        .def_ro("index", &PhaseResult::index_)
        .def_ro("var_start", &PhaseResult::var_start_)
        .def_ro("var_count", &PhaseResult::var_count_)
        .def_ro("eq_start", &PhaseResult::eq_start_)
        .def_ro("eq_count", &PhaseResult::eq_count_)
        .def_ro("iq_start", &PhaseResult::iq_start_)
        .def_ro("iq_count", &PhaseResult::iq_count_)
        .def_prop_ro("eq_lmults", [](const PhaseResult &self) { return self.eq_lmults_; })
        .def_prop_ro("iq_lmults", [](const PhaseResult &self) { return self.iq_lmults_; })
        .def_prop_ro(
            "bound_lmults", [](const PhaseResult &self) { return self.bound_lmults_; },
            "Declared-space signed z = zL - zU slice.")
        .def("__getstate__",
             [](const PhaseResult &self) {
                 return std::make_tuple(self.index_, self.var_start_, self.var_count_,
                                        self.eq_start_, self.eq_count_, self.iq_start_,
                                        self.iq_count_, self.eq_lmults_, self.iq_lmults_,
                                        self.bound_lmults_);
             })
        .def("__setstate__",
             [](PhaseResult &self, std::tuple<int, int, int, int, int, int, int, Eigen::VectorXd,
                                              Eigen::VectorXd, Eigen::VectorXd>
                                       state) {
                 new (&self) PhaseResult{};
                 self.index_ = std::get<0>(state);
                 self.var_start_ = std::get<1>(state);
                 self.var_count_ = std::get<2>(state);
                 self.eq_start_ = std::get<3>(state);
                 self.eq_count_ = std::get<4>(state);
                 self.iq_start_ = std::get<5>(state);
                 self.iq_count_ = std::get<6>(state);
                 self.eq_lmults_ = std::get<7>(state);
                 self.iq_lmults_ = std::get<8>(state);
                 self.bound_lmults_ = std::get<9>(state);
             });

    // -------------------------------------------------------------------
    // SolveResult -- what a solve() call hands back.
    // -------------------------------------------------------------------
    nb::class_<SolveResult>(
        m, "SolveResult",
        "What a solve() call hands back: the deciding status, every stage that ran, every OCP "
        "phase's slice (empty for a bare VF problem), and the declared-space warm-start "
        "currency and multipliers taken from the final deciding stage.")
        .def(nb::init<>())
        .def_ro("status", &SolveResult::status_, "The deciding verdict, from the last stage.")
        .def_prop_ro("stop_reason", &SolveResult::stop_reason,
                     "The last stage's stop reason: which exit produced status.")
        .def_prop_ro(
            "message", [](const SolveResult &self) { return self.message(); },
            "The last stage's message, for people to read.")
        .def_prop_ro(
            "stages", [](const SolveResult &self) { return self.stages_; },
            "Run order: presolve?, main, polish?. A fresh copy on every access.")
        .def_prop_ro(
            "phases", [](const SolveResult &self) { return self.phases_; },
            "Index-keyed like the OCP; empty for a bare VF problem. A fresh copy on every "
            "access.")
        .def_prop_ro(
            "warm", [](const SolveResult &self) { return self.warm_; },
            "Declared-space payload from the final deciding stage. A fresh copy on every "
            "access.")
        .def_prop_ro(
            "eq_lmults", [](const SolveResult &self) { return self.eq_lmults_; },
            "Deciding stage's equality-row multipliers, declared space. Empty when it reported "
            "none. After mode=\"feasible\" they are not the problem's prices. A fresh copy on "
            "every access.")
        .def_prop_ro(
            "iq_lmults", [](const SolveResult &self) { return self.iq_lmults_; },
            "Deciding stage's inequality-row multipliers, declared space. Empty when it "
            "reported none. After mode=\"feasible\" they are not the problem's prices. A fresh "
            "copy on every access.")
        .def_prop_ro(
            "bound_lmults", [](const SolveResult &self) { return self.bound_lmults_; },
            "Deciding stage's bound multipliers z = zL - zU, declared space. Empty when it "
            "reported none. After mode=\"feasible\" they are not the problem's prices. A fresh "
            "copy on every access.")
        .def_prop_ro(
            "structure_key", [](const SolveResult &self) { return self.structure_key_; },
            "The declaration-identity stamp warm was taken under.")
        .def("converged", &SolveResult::converged,
             "True for kOptimal or kAcceptable -- kAcceptable is convergence to the acceptable "
             "tolerance ladder, still a caller-usable answer.")
        .def("__bool__", &SolveResult::converged)
        .def("objective", &SolveResult::objective)
        .def("iterations", &SolveResult::iterations)
        .def("__getstate__",
             [](const SolveResult &self) {
                 return std::make_tuple(self.status_, self.stages_, self.phases_, self.warm_,
                                        self.eq_lmults_, self.iq_lmults_, self.bound_lmults_,
                                        self.structure_key_);
             })
        .def("__setstate__",
             [](SolveResult &self, std::tuple<SolveStatus, std::vector<StageResult>,
                                              std::vector<PhaseResult>, WarmStart, Eigen::VectorXd,
                                              Eigen::VectorXd, Eigen::VectorXd, DeclarationKey>
                                       state) {
                 new (&self) SolveResult{};
                 self.status_ = std::get<0>(state);
                 self.stages_ = std::get<1>(state);
                 self.phases_ = std::get<2>(state);
                 self.warm_ = std::get<3>(state);
                 self.eq_lmults_ = std::get<4>(state);
                 self.iq_lmults_ = std::get<5>(state);
                 self.bound_lmults_ = std::get<6>(state);
                 self.structure_key_ = std::get<7>(state);
             });
}
