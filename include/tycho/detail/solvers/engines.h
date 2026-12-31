// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// The engine handle layer: thin tycho-side handles for the three solve
// engines a `solve()` call can dispatch to -- IpmSolver, SqpSolver and
// IpoptSolver -- the non-owning `EngineRef` the pipeline dispatches on, and
// `run_engine_stage` -- the one seam that runs a single solver stage against a
// transcribed problem, whichever engine it names, and reports back in the
// pipeline's own internal currency (`StageOutput`).
//
// All three engines are handles that tycho owns: IpmSolver owns the options a
// stage runs under and a live hven::IpmSolver, SqpSolver owns its options, and
// IpoptSolver owns its string/string option map.

#pragma once

#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <variant>

#include <Eigen/Core>

#include <hven/ipm/ipm_options.h>
#include <hven/ipm/ipm_solver.h>
#include <hven/sqp/sqp_options.h>
#include <hven/warmstart/warm_start.h>

#include "tycho/detail/solvers/solve_types.h"
#include "tycho/detail/utils/get_core_count.h"

// Deliberately NOT including nlp_backend.h: nlp_backend.h needs
// EngineRef/StageOutput from THIS header, so the dependency runs
// nlp_backend.h -> engines.h. Translation units that need both include
// nlp_backend.h directly.

namespace tycho::solvers {

class TranscribedProblem;

/// The interior-point engine handle: the options a stage runs under, and a
/// live hven::IpmSolver that keeps its matrix analysis from one solve to the
/// next. Movable, not copyable.
class IpmSolver {
  public:
    IpmSolver() : IpmSolver(default_options()) {}
    explicit IpmSolver(hven::IpmOptions options) : options_(std::move(options)) {}
    /// `phases` is set by the stage's Mode, so a value written there has no effect.
    hven::IpmOptions &options() { return options_; }
    const hven::IpmOptions &options() const { return options_; }
    /// The live engine. run_engine_stage() hands it the options before every solve.
    /// At the start of an interior-point solve Tycho gives hven the value 1.1 for
    /// experimental.ipm.violation_limit_factor where it is unset and the search
    /// is not the classic one.
    hven::IpmSolver &engine() { return engine_; }
    static const char *name() { return "IpmSolver"; }
    /// hven's defaults, except that the thread count is at most the machine's core
    /// count and every iteration is printed.
    static hven::IpmOptions default_options();

  private:
    hven::IpmOptions options_;
    hven::IpmSolver engine_;
};

inline hven::IpmOptions IpmSolver::default_options() {
    hven::IpmOptions options;
    options.common.threads = std::min(options.common.threads, utils::get_core_count());
    options.common.verbosity = hven::Verbosity::kIterations;
    return options;
}

/// Thin tycho-side handle owning SQP options.
class SqpSolver {
  public:
    SqpSolver() : SqpSolver(default_options()) {}
    explicit SqpSolver(const hven::SqpOptions &opts) : options_(opts) {}
    hven::SqpOptions &options() { return options_; }
    const hven::SqpOptions &options() const { return options_; }
    static const char *name() { return "SqpSolver"; }
    /// hven's defaults, except that every iteration is printed.
    static hven::SqpOptions default_options();

  private:
    hven::SqpOptions options_{};
};

inline hven::SqpOptions SqpSolver::default_options() {
    hven::SqpOptions options;
    options.common.verbosity = hven::Verbosity::kIterations;
    return options;
}

/// Ipopt as a peer engine handle. Constructible only when the backend is
/// compiled in.
class IpoptSolver {
  public:
    /// @throws std::runtime_error naming ENABLE_IPOPT when
    ///         ipopt_backend::available() is false.
    IpoptSolver();
    std::map<std::string, std::string> &options() { return options_; }
    const std::map<std::string, std::string> &options() const { return options_; }
    static const char *name() { return "Ipopt"; }

  private:
    std::map<std::string, std::string> options_;
};

/// Non-owning engine reference the pipeline dispatches on.
using EngineRef = std::variant<IpmSolver *, SqpSolver *, IpoptSolver *>;

/// @brief The engine's display name -- "IpmSolver" / "SqpSolver" / "Ipopt" --
///        read from the static name() of the class.
const char *engine_name(EngineRef e);

/// @brief Runs `change` on the engine object at `engine`, unless a solve is running on it. No
///        solve can start on any engine before `change` returns, so keep it short.
/// @param[in] engine  Address of the engine object; null when no engine is involved.
/// @param[in] change  What to do, such as assigning the engine's options.
/// @throws std::invalid_argument when a solve is running on that engine.
void change_idle_engine(const void *engine, const std::function<void()> &change);

/// What one stage hands back to the pipeline (internal currency).
struct StageOutput {
    Eigen::VectorXd primal_;                               ///< caller's full space
    Eigen::VectorXd eq_lmults_, iq_lmults_, bound_lmults_; ///< declared space
    Eigen::VectorXd eq_cons_, iq_cons_; ///< residuals (adaptive mesh consumes these)
    StageResult report_;                ///< engine_name, status, iterations, objective,
                                        ///< kkt/eq/iq residuals, wall_time, annex
    hven::WarmStart warm_;              ///< engine export after the stage
};

/// @internal
/// @brief Whether a stage output carries multipliers for the declared row counts.
/// @endinternal
inline bool stage_has_multipliers(const StageOutput &out, int eq_rows, int iq_rows) {
    return out.eq_lmults_.size() >= eq_rows && out.iq_lmults_.size() >= iq_rows;
}

/// @internal
/// @brief Whether a stage output carries constraint values for the declared row counts.
/// @endinternal
inline bool stage_has_residuals(const StageOutput &out, int eq_rows, int iq_rows) {
    return (out.eq_cons_.size() > 0 || out.iq_cons_.size() > 0) &&
           out.eq_cons_.size() >= eq_rows && out.iq_cons_.size() >= iq_rows;
}

/// Run one stage. `mode` maps: Optimal -> the engine's optimality run; Feasible
/// -> the feasibility run.
///
/// `warm` may be null; an engine whose model cannot evaluate the start point
/// ends the stage kNumericalError with stop reason kNonFiniteStart; every other
/// exception reaches the caller unchanged.
///
/// SQP + Feasible refuses: the SQP engine has no feasibility-only mode; the
/// refusal is checked first, before `problem` or `x0` is touched.
///
/// @throws std::invalid_argument if `engine` holds a SqpSolver and `mode ==
///         Mode::Feasible`, naming exactly why (see engines.cpp); whatever
///         the bound engine itself throws for a malformed problem, a stamp/size
///         mismatch on `warm`, or an unavailable Ipopt build.
StageOutput run_engine_stage(EngineRef engine, Mode mode, TranscribedProblem &problem,
                             const Eigen::VectorXd &x0, const hven::WarmStart *warm);

/// @brief Prototype clone for jets: a new handle with the same options and a
///        cold engine.
IpmSolver clone_prototype(const IpmSolver &e);
SqpSolver clone_prototype(const SqpSolver &e);
IpoptSolver clone_prototype(const IpoptSolver &e);

} // namespace tycho::solvers
