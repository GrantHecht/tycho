// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// Engine handle layer implementation: IpoptSolver's availability guard,
// engine_name/clone_prototype, and run_engine_stage, which runs one solver
// stage on a transcribed problem with the engine EngineRef names and fills the
// pipeline's StageOutput. Both hven engines report through the shared
// SolveResult; engine-specific counters and phase data ride the annex.

#include "tycho/detail/solvers/engines.h"

#include "tycho/detail/solvers/nlp_backend.h"
#include "tycho/detail/solvers_vf/transcribed_problem.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <fmt/format.h>

#include <hven/core/errors.h>
#include <hven/experimental/options.h>
#include <hven/ipm/ipm_options.h>
#include <hven/ipm/ipm_phase_report.h>
#include <hven/ipm/ipm_solver.h>
#include <hven/ipm/ipm_solver_types.h>
#include <hven/solver/solve_result.h>
#include <hven/sqp/sqp_solver.h>
#include <hven/sqp/sqp_solver_types.h>
#include <hven/warmstart/warm_start.h>

namespace tycho::solvers {

namespace {

void check_start_size(const TranscribedProblem &problem, const Eigen::VectorXd &x0) {
    if (x0.size() != problem.num_variables()) {
        throw std::invalid_argument(
            fmt::format("run_engine_stage: starting point has {0} entries, expected {1}", x0.size(),
                        problem.num_variables()));
    }
}

/// True when the result's multipliers belong to the problem that was solved. A
/// solve that ends in restoration returns the multipliers of the restoration
/// problem, which minimizes the constraint violation; the interior-point engine
/// then reports no row values either. A numerical failure returns multipliers
/// cleared to zero, except where the engine kept an accepted iterate's.
bool multipliers_are_prices(const hven::SolveResult &result, bool rows_measured) {
    if (stage_succeeded(result.status)) {
        return true;
    }
    if (!rows_measured || result.status == hven::SolveStatus::kInfeasible) {
        return false;
    }
    if (result.status == hven::SolveStatus::kNumericalError &&
        (result.lambda.array() == 0.0).all() && (result.z.array() == 0.0).all()) {
        return false;
    }
    switch (result.stop_reason) {
    case hven::StopReason::kRestorationNonFinite:
    case hven::StopReason::kRestorationNoClaim:
    case hven::StopReason::kRestorationFailed:
    case hven::StopReason::kRestorationStalled:
    case hven::StopReason::kRestorationSecondOrderRefuted:
    case hven::StopReason::kEvaluationFailure:
        return false;
    default:
        return true;
    }
}

/// True when an SQP solve stopped at a limit inside its restoration phase: the
/// restoration then ended with the same status as the whole solve.
bool stopped_in_restoration(const hven::SqpResult &result) {
    switch (result.status) {
    case hven::SolveStatus::kIterationLimit:
    case hven::SolveStatus::kWorkLimit:
    case hven::SolveStatus::kTimeLimit:
        return result.counters.diagnostics.restoration_sub_status ==
               hven::to_restoration_sub_status(result.status);
    default:
        return false;
    }
}

void drop_multipliers(StageOutput &out) {
    out.eq_lmults_.resize(0);
    out.iq_lmults_.resize(0);
    out.bound_lmults_.resize(0);
    out.warm_ = hven::WarmStart{};
    out.report_.engine_notes_["multipliers"] =
        "not reported, and no warm start: the solve ended while reducing the constraint "
        "violation, or its last point could not be measured, so the engine's multipliers "
        "are not prices of this problem's constraints.";
}

void fill_from_result(StageOutput &out, const hven::SolveResult &result,
                      const TranscribedProblem &problem) {
    const Eigen::Index me = problem.num_equality_rows();
    const Eigen::Index mi = problem.num_inequality_rows();

    out.primal_ = result.x;

    const bool g_filled = result.g.size() == me + mi;
    if (multipliers_are_prices(result, g_filled)) {
        out.bound_lmults_ = result.z;
        out.warm_ = result.warm_start;
        if (result.lambda.size() == me + mi) {
            out.eq_lmults_ = result.lambda.head(me);
            out.iq_lmults_ = result.lambda.tail(mi);
        }
    } else {
        drop_multipliers(out);
    }

    if (g_filled) {
        out.eq_cons_ = result.g.head(me);
        out.iq_cons_ = result.g.tail(mi);
    }

    StageResult &report = out.report_;
    report.status_ = result.status;
    report.stop_reason_ = result.stop_reason;
    report.message_ = result.message;
    report.iterations_ = static_cast<int>(result.iterations);
    report.objective_ = result.f;
    report.wall_time_s_ = result.wall_seconds;
    report.kkt_residual_ = result.stationarity;
    report.engine_details_["feasibility"] = result.feasibility;
    report.engine_details_["complementarity"] = result.complementarity;

    if (result.evaluation_errors.count != 0) {
        report.engine_details_["evaluation_errors"] =
            static_cast<double>(result.evaluation_errors.count);
        report.engine_notes_["last_evaluation_error"] = result.evaluation_errors.last_message;
    }

    if (!g_filled) {
        report.engine_notes_["residuals"] =
            "the engine measured no constraint values at the returned point; "
            "eq_violation_ and iq_violation_ are NaN.";
        return;
    }
    if (me == 0) {
        report.eq_violation_ = 0.0;
    } else if (!out.eq_cons_.allFinite()) {
        report.eq_violation_ = std::numeric_limits<double>::quiet_NaN();
    } else {
        report.eq_violation_ = out.eq_cons_.cwiseAbs().maxCoeff();
    }
    if (mi == 0) {
        report.iq_violation_ = 0.0;
    } else if (!out.iq_cons_.allFinite()) {
        report.iq_violation_ = std::numeric_limits<double>::quiet_NaN();
    } else {
        report.iq_violation_ = std::max(0.0, out.iq_cons_.maxCoeff());
    }
}

void fill_failed_start(StageOutput &out, const Eigen::VectorXd &x0, const std::string &what) {
    // hven reports a non-finite start point as a status but lets EvaluationError
    // leave solve(); a stage reports both the same way.
    StageResult &report = out.report_;
    report.status_ = hven::SolveStatus::kNumericalError;
    report.stop_reason_ = hven::StopReason::kNonFiniteStart;
    report.message_ = what;
    report.objective_ = std::numeric_limits<double>::quiet_NaN();
    report.engine_notes_["multipliers"] =
        "no multipliers and no warm start: the start point could not be evaluated.";
    out.primal_ = x0;
}

// A trajectory problem can lower its objective without end by violating its constraints and
// running far away; this tight limit prevents that. A value the user set wins, and the classic
// merit search does not know the option.
constexpr double kIpmViolationLimitFactor = 1.1;

void set_default_ipm_violation_limit(hven::IpmOptions &options) {
    if (options.experimental.is_set<hven::experimental::IpmViolationLimitFactor>() ||
        options.advanced.acceptance_mode == hven::IpmAcceptanceMode::kClassicMerit) {
        return;
    }
    options.experimental.set<hven::experimental::IpmViolationLimitFactor>(
        kIpmViolationLimitFactor);
}

void run_ipm_stage(StageOutput &out, IpmSolver &engine, Mode mode, TranscribedProblem &problem,
                   const Eigen::VectorXd &x0, const hven::WarmStart &warm) {
    check_start_size(problem, x0);

    hven::IpmOptions options = engine.options();
    set_default_ipm_violation_limit(options);
    options.phases = {mode == Mode::Optimal ? hven::IpmPhase::kOptimize : hven::IpmPhase::kSolve};
    engine.engine().set_options(options);

    hven::IpmResult result;
    try {
        result = engine.engine().solve(problem.pieces(), x0, warm);
    } catch (const hven::EvaluationError &error) {
        fill_failed_start(out, x0, error.what());
        return;
    }

    fill_from_result(out, result, problem);

    StageResult &report = out.report_;
    report.engine_details_["preprocessing_seconds"] = result.timing.preprocessing_seconds;
    report.engine_details_["evaluation_seconds"] = result.timing.evaluation_seconds;
    report.engine_details_["kkt_seconds"] = result.timing.kkt_seconds;
    report.engine_details_["factorizations"] = static_cast<double>(result.counters.factorizations);
    report.engine_details_["symbolic_analyses"] =
        static_cast<double>(result.counters.symbolic_analyses);
    report.engine_details_["restoration_entries"] =
        static_cast<double>(result.counters.restoration_entries);
    report.engine_details_["restoration_iters"] =
        static_cast<double>(result.counters.restoration_iters);
    report.engine_details_["soc_steps"] = static_cast<double>(result.counters.soc_steps);
    report.engine_details_["watchdog_activations"] =
        static_cast<double>(result.counters.watchdog_activations);
    report.engine_details_["inertia_corrections"] =
        static_cast<double>(result.counters.inertia_corrections);
    report.engine_details_["factor_memory"] = static_cast<double>(result.factor_memory);
    report.engine_details_["factor_flops"] = static_cast<double>(result.factor_flops);

    if (const hven::IpmPhaseReport *phase = hven::last_ran_phase(result)) {
        if (phase->funnel_width.has_value()) {
            report.engine_details_["funnel_width"] = *phase->funnel_width;
        }
        if (phase->filter_size.has_value()) {
            report.engine_details_["filter_size"] = static_cast<double>(*phase->filter_size);
        }
        if (phase->filter_resets.has_value()) {
            report.engine_details_["filter_resets"] = static_cast<double>(*phase->filter_resets);
        }
        if (phase->monotone_switches.has_value()) {
            report.engine_details_["monotone_switches"] =
                static_cast<double>(*phase->monotone_switches);
        }
        if (phase->monotone_iterations.has_value()) {
            report.engine_details_["monotone_iterations"] =
                static_cast<double>(*phase->monotone_iterations);
        }
        if (phase->proximal_regularization_primal.has_value()) {
            report.engine_details_["proximal_regularization_primal"] =
                *phase->proximal_regularization_primal;
        }
        if (phase->proximal_regularization_dual.has_value()) {
            report.engine_details_["proximal_regularization_dual"] =
                *phase->proximal_regularization_dual;
        }
    }
}

void run_sqp_stage(StageOutput &out, SqpSolver &engine, Mode mode, TranscribedProblem &problem,
                   const Eigen::VectorXd &x0, const hven::WarmStart &warm) {
    if (mode == Mode::Feasible) {
        throw std::invalid_argument(
            "the SQP engine has no feasibility-only mode; use the interior-point engine for "
            "mode=Feasible");
    }
    check_start_size(problem, x0);

    hven::SqpSolver driver(engine.options());
    hven::SqpResult result;
    try {
        result = driver.solve(problem.as_nlp(), x0, warm);
    } catch (const hven::EvaluationError &error) {
        fill_failed_start(out, x0, error.what());
        return;
    }

    fill_from_result(out, result, problem);
    if (stopped_in_restoration(result)) {
        drop_multipliers(out);
    }

    StageResult &report = out.report_;
    report.engine_details_["qp_minor_iters"] = static_cast<double>(result.counters.qp_minor_iters);
    report.engine_details_["factorizations"] = static_cast<double>(result.counters.factorizations);
    report.engine_details_["steps_accepted"] = static_cast<double>(result.counters.steps_accepted);
    report.engine_details_["rejected_steps"] = static_cast<double>(result.counters.rejected_steps);
    report.engine_details_["soc_steps"] = static_cast<double>(result.counters.soc_steps);
    report.engine_details_["restoration_entries"] =
        static_cast<double>(result.counters.restoration_entries);
    report.engine_details_["restoration_iters"] =
        static_cast<double>(result.counters.restoration_iters);
    if (result.infeasibility_certified) {
        report.engine_details_["infeasibility_certified"] = 1.0;
    }
}

void run_ipopt_stage(StageOutput &out, IpoptSolver &engine, Mode mode, TranscribedProblem &problem,
                     const Eigen::VectorXd &x0, const hven::WarmStart &warm) {
    if (mode == Mode::Feasible) {
        throw std::invalid_argument(
            "the Ipopt backend has no feasibility-only mode; use the interior-point engine "
            "for mode=Feasible");
    }
    check_start_size(problem, x0);

    Eigen::VectorXd start = x0;
    if (warm.x().size() == x0.size()) {
        start = warm.x();
    }

    IpoptSolveOutput result = ipopt_backend::solve(problem.make_nlp(), problem.num_equality_rows(),
                                                   start, engine.options(), hven::IpmOptions{});

    out.primal_ = result.variables_;

    const IpoptRunInfo &info = result.info_;
    StageResult &report = out.report_;
    report.status_ = result.status_;
    report.stop_reason_ = hven::StopReason::kNone;
    report.message_ = info.status_;
    report.iterations_ = info.iterations_;
    report.objective_ = info.objective_;
    report.wall_time_s_ = info.wall_time_s_;
    report.kkt_residual_ = std::numeric_limits<double>::quiet_NaN();
    report.eq_violation_ = std::numeric_limits<double>::quiet_NaN();
    report.iq_violation_ = std::numeric_limits<double>::quiet_NaN();
    report.engine_details_["constraint_violation"] = info.constraint_violation_;
    report.engine_notes_["status"] = info.status_;
    report.engine_notes_["normalized"] = info.normalized_;
    report.engine_notes_["residuals"] =
        "Ipopt reports one combined constraint_violation (engine_details_) and no "
        "stationarity measurement at all, so kkt_residual_/eq_violation_/iq_violation_ are "
        "set to NaN (unmeasured) rather than left at their 0.0 default; eq_cons_/iq_cons_ and "
        "bound multipliers are also unavailable and left empty.";
    report.engine_notes_["tolerance_baseline"] =
        "Ipopt's matched-tolerance baseline (tol, constr_viol_tol, acceptable_tol, "
        "acceptable_constr_viol_tol, max_iter) is read from a default-constructed "
        "hven::IpmOptions, since IpoptSolver carries no tolerance settings of its own; "
        "override via engine.options().";

    if (info.evaluation_errors_ != 0) {
        report.engine_details_["evaluation_errors"] = static_cast<double>(info.evaluation_errors_);
        report.engine_notes_["last_evaluation_error"] = info.last_evaluation_error_;
    }

    if (!info.multipliers_are_prices_) {
        drop_multipliers(out);
        return;
    }
    out.eq_lmults_ = result.eq_lmults_;
    out.iq_lmults_ = result.iq_lmults_;

    const Eigen::Index n = problem.num_variables();
    const Eigen::Index me = problem.num_equality_rows();
    const Eigen::Index mi = problem.num_inequality_rows();
    if (result.variables_.size() == n && result.eq_lmults_.size() == me &&
        result.iq_lmults_.size() == mi && result.variables_.allFinite() &&
        result.eq_lmults_.allFinite() && result.iq_lmults_.allFinite()) {
        Eigen::VectorXd lambda(me + mi);
        lambda.head(me) = result.eq_lmults_;
        lambda.tail(mi) = result.iq_lmults_;
        out.warm_ =
            hven::WarmStart::seed(problem.as_nlp(), out.primal_, lambda, Eigen::VectorXd::Zero(n));
        report.engine_notes_["warm_export"] =
            "warm export seeded at declared width; bound multipliers are zeros, not measured "
            "values.";
    } else {
        out.warm_ = hven::WarmStart{};
        report.engine_notes_["warm_export"] =
            "warm export left empty: the returned primal or multiplier blocks are missing, "
            "mis-sized, or not finite.";
    }
}

} // namespace

IpoptSolver::IpoptSolver() {
    if (!ipopt_backend::available()) {
        throw std::runtime_error(
            "IpoptSolver: this build was not configured with Ipopt support; configure with "
            "-DENABLE_IPOPT=ON (requires an installed Ipopt discoverable via pkg-config) to "
            "construct this engine handle");
    }
}

const char *engine_name(EngineRef e) {
    return std::visit([](auto *engine) { return std::decay_t<decltype(*engine)>::name(); }, e);
}

StageOutput run_engine_stage(EngineRef engine, Mode mode, TranscribedProblem &problem,
                             const Eigen::VectorXd &x0, const hven::WarmStart *warm) {
    StageOutput out;
    out.report_.mode_ = mode;
    out.report_.engine_name_ = engine_name(engine);

    const hven::WarmStart empty_warm;
    const hven::WarmStart &warm_ref = warm != nullptr ? *warm : empty_warm;

    std::visit(
        [&](auto *e) {
            using EngineType = std::decay_t<decltype(*e)>;
            if constexpr (std::is_same_v<EngineType, IpmSolver>) {
                run_ipm_stage(out, *e, mode, problem, x0, warm_ref);
            } else if constexpr (std::is_same_v<EngineType, SqpSolver>) {
                run_sqp_stage(out, *e, mode, problem, x0, warm_ref);
            } else {
                static_assert(std::is_same_v<EngineType, IpoptSolver>);
                run_ipopt_stage(out, *e, mode, problem, x0, warm_ref);
            }
        },
        engine);
    return out;
}

IpmSolver clone_prototype(const IpmSolver &e) { return IpmSolver(e.options()); }

SqpSolver clone_prototype(const SqpSolver &e) { return SqpSolver(e.options()); }

IpoptSolver clone_prototype(const IpoptSolver &e) {
    IpoptSolver clone;
    clone.options() = e.options();
    return clone;
}

} // namespace tycho::solvers
