// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// The tycho-side problem base every optimization problem type derives from,
// plus the Ipopt backend entry points the engine seam (engines.h/engines.cpp)
// dispatches a Mode::Optimal stage to when the caller's engine is an
// IpoptSolver.
//
// Backend selection is simply which engine (IpmSolver, SqpSolver, or
// IpoptSolver) the caller passes to solve() (BackendProblemBase::solve(EngineRef,
// SolveOptions), declared below; the engine-level dispatch itself lives in
// engines.h/engines.cpp). This header carries only what every problem type
// needs regardless of backend: the transcribed problem handle, the partitioned-
// evaluation settings, and the solve()/last_result() surface.
//
// This header deliberately contains no Ipopt includes and no Ipopt types
// beyond the plain-data IpoptRunInfo/IpoptSolveOutput below, so it is safe to
// include in every build regardless of how the project was configured. The
// Ipopt dependency itself is confined to the translation unit that implements
// ipopt_backend::solve.
//
// BackendProblemBase owns the transcribed problem handle and the partitioned-
// evaluation settings directly.

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Core>

#include <fmt/format.h>

#include <hven/core/solver_status.h>
#include <hven/ipm/ipm_options.h>
#include <hven/model/nlp.h>
#include <hven/warmstart/warm_start.h>

#include "tycho/detail/solvers/engines.h"
#include "tycho/detail/utils/thread_pool.h"

namespace hven {
struct AssemblyDeclaration;
}

namespace tycho::solvers {

/// The transcribed problem: the declaration a transcription laid and the
/// problem built from it. Named here so a problem can hold one without every
/// consumer of this header seeing its definition.
class TranscribedProblem;

/// @brief What one adaptive-mesh loop reports: the deciding stage's status,
///        and whether the loop ended because a mesh update or the
///        re-transcription after it threw while the last main stage had no
///        solution.
struct AmrLoopOutcome {
    hven::SolveStatus status_ = hven::SolveStatus::kNumericalError;
    bool mesh_failed_after_unsolved_stage_ = false;
};

/// Outcome of one Ipopt run on a transcribed NLP. Sentinel values (-1 /
/// empty / ran_ == false) mean the run never completed (an early abort or an
/// exception before finalize_solution).
struct IpoptRunInfo {
    bool ran_ = false;
    std::string status_ = "";     ///< Raw Ipopt ApplicationReturnStatus name, with a note
                                  ///< appended when Ipopt delivered no solution.
    std::string normalized_ = ""; ///< converged/acceptable/infeasible/failed/diverged.
    hven::SolveStatus solve_status_ = hven::SolveStatus::kNumericalError;
    int iterations_ = -1;
    double objective_ = 0.0;
    double constraint_violation_ = -1.0;
    double wall_time_s_ = -1.0;
    /// False when Ipopt returned the multipliers of its restoration problem, or
    /// none. A run stopped at a limit inside restoration cannot be told apart
    /// from an ordinary one and reads true.
    bool multipliers_are_prices_ = false;
    int evaluation_errors_ = 0; ///< Trial points where the model could not be evaluated.
    std::string last_evaluation_error_ = ""; ///< Message of the last of them.
};

/// Everything one ipopt_backend::solve() call reports: the primal/dual point
/// Ipopt returned, and the diagnostics of that run.
struct IpoptSolveOutput {
    Eigen::VectorXd variables_;
    Eigen::VectorXd eq_lmults_;
    Eigen::VectorXd iq_lmults_;
    hven::SolveStatus status_ = hven::SolveStatus::kNumericalError;
    IpoptRunInfo info_;
};

/// @brief Options for the engine-driven staged solve(): which mode the
///        main stage runs, whether a feasibility presolve stage precedes it
///        and on which engine, whether an optimality polish stage follows it
///        and on which engine, and the warm-start currency (if any) that
///        seeds the first stage that runs.
struct SolveOptions {
    Mode mode = Mode::Optimal;
    bool presolve = false; ///< true: run a Feasible stage first with the main engine.
    EngineRef *presolve_engine =
        nullptr;                 ///< overrides the presolve stage's engine (implies presolve).
    EngineRef *polish = nullptr; ///< second engine after the main stage.
    const hven::WarmStart *warm = nullptr; ///< seeds the first stage.

    /// @brief Bookkeeping for `warm_duals_from_feasible_stage()` below: the
    ///        payload `set_warm()` found to have come from a feasibility-only
    ///        stage, or null when the last `set_warm()` call found otherwise
    ///        (or none has run).
    ///
    /// Maintained by `set_warm()` and `rebind_warm_to_copy()`; setting it by
    /// hand is asserting something about a payload's origin that nothing
    /// checked. It is a pointer rather than a bool so the assertion can be
    /// compared against `warm` -- see warm_duals_from_feasible_stage(). It
    /// stays a public member (with the trailing underscore that marks it as
    /// bookkeeping) only so that SolveOptions remains an aggregate, which the
    /// `solve(engine, {.presolve = true})` call style throughout the tests and
    /// examples relies on.
    const hven::WarmStart *feasible_stage_payload_ = nullptr;

    /// @brief Seeds from a finished solve: takes that result's payload AND
    ///        the mode its deciding stage ran (the stage `warm_` was taken
    ///        from), so the primal-only rule below applies without the caller
    ///        having to state it.
    ///
    /// Holds a pointer into `r`, which must outlive the solve() call this
    /// options value is passed to.
    void set_warm(const SolveResult &r) {
        this->warm = &r.warm_;
        this->feasible_stage_payload_ =
            (!r.stages_.empty() && r.stages_.back().mode_ == Mode::Feasible) ? &r.warm_ : nullptr;
    }

    /// @brief Whether `warm`'s multipliers are known to have been produced by
    ///        a feasibility-only stage.
    ///
    /// Those multipliers are duals of the feasibility measure that stage
    /// minimized, not of the problem's objective, so an optimality stage is
    /// seeded with the payload's PRIMAL alone and derives its own prices.
    ///
    /// The answer is tied to the payload it was learned about, not carried
    /// loose beside it: `set_warm()` records WHICH payload came from a
    /// feasibility stage, and this reports true only while `warm` still names
    /// that same payload. Assigning `warm` directly afterwards -- with a bare
    /// `WarmStart`, or with another result's payload -- therefore reads as
    /// what it is, a payload stating nothing about the stage that produced it,
    /// rather than inheriting the previous answer.
    bool warm_duals_from_feasible_stage() const {
        return this->warm != nullptr && this->warm == this->feasible_stage_payload_;
    }

    /// @brief Points `warm` at `payload` -- a COPY of the payload `warm`
    ///        already names -- carrying whatever `set_warm()` recorded about
    ///        it across to the copy.
    ///
    /// set_jet_job() needs this: it copies the caller's payload into storage
    /// the problem owns and re-points `warm` at that copy, and the copy has to
    /// stay the same kind of payload the original was. A plain
    /// `opts.warm = &copy` would look exactly like a caller substituting an
    /// unrelated payload, and a jet job staged from a feasibility solve's
    /// result would then seed its stages with those multipliers after all.
    void rebind_warm_to_copy(const hven::WarmStart *payload) {
        if (this->warm != nullptr && this->warm == this->feasible_stage_payload_) {
            this->feasible_stage_payload_ = payload;
        }
        this->warm = payload;
    }
};

/// @brief Refuses, by name, an engine asked to run the presolve stage that
///        has no feasibility-only mode of its own.
///
/// A presolve stage always runs `Mode::Feasible`, and only the interior-point
/// engine implements that mode -- `SqpSolver` and `IpoptSolver` each refuse it
/// from inside `run_engine_stage`. Checking it here instead means the
/// combination is refused as part of the refusal matrix, before the engine or
/// the NLP is touched, rather than from the middle of a call that has already
/// transcribed and latched.
///
/// @throws std::invalid_argument naming both halves: that `presolve=` runs a
///         feasibility stage, and which engine cannot run one.
inline void refuse_presolve_engine_without_feasible_mode(EngineRef presolve_engine) {
    if (std::holds_alternative<IpmSolver *>(presolve_engine)) {
        return;
    }
    throw std::invalid_argument(
        fmt::format("presolve= runs a feasibility stage, and the {0} engine has no "
                    "feasibility-only mode; run the presolve stage on the interior-point "
                    "engine instead",
                    engine_name(presolve_engine)));
}

/// @internal
/// @brief Explanation for a multiplier reader refused because the last solve
///        reported no multipliers.
/// @endinternal
inline std::string no_multipliers_note() {
    return "last solve reported no multipliers; "
           "result.stages[-1].engine_notes[\"multipliers\"] says why";
}

/// @internal
/// @brief Throw unless stored multipliers belong to the present layout and
///        were loaded.
/// @param post_opt_info_valid  Whether stored constraint/multiplier rows match the layout.
/// @param multipliers_loaded   Whether the last solve reported multipliers.
/// @param unavailable_message  Error text when post-optimization info is unavailable.
/// @param missing_prefix       Beginning of the error text when only multipliers are missing.
/// @endinternal
inline void require_post_opt_multipliers(bool post_opt_info_valid, bool multipliers_loaded,
                                         const char *unavailable_message,
                                         const char *missing_prefix) {
    if (!post_opt_info_valid) {
        throw std::invalid_argument(unavailable_message);
    }
    if (!multipliers_loaded) {
        throw std::invalid_argument(std::string(missing_prefix) + no_multipliers_note());
    }
}

/// Every tycho optimization problem — OptimizationProblem, ODEPhaseBase and
/// OptimalControlProblemBase alike — derives from this rather than from the
/// solver library's OptimizationProblemBase directly, so that backend
/// selection is available wherever a problem is. It is the class the Python
/// binding exposes under the name "OptimizationProblemBase"; the distinct C++
/// name keeps the two apart at every unqualified use site.
struct BackendProblemBase {

    /// @brief Number of evaluation partitions the NLP is split over.
    int num_partitions_ = 1;

    /// @brief The transcribed problem, replaced by every transcription, null
    ///        until the first one runs.
    std::shared_ptr<TranscribedProblem> problem_;

    virtual ~BackendProblemBase() = default;

    /// @brief Constructs the problem and applies the default partitioning.
    BackendProblemBase() { this->init_partitions(); }

    // -------------------------------------------------------------------
    // The engine-driven staged solve(). Implemented once, in
    // solve_pipeline.cpp, dispatching through the protected hooks below;
    // each concrete problem type (OptimizationProblem, ODEPhaseBase,
    // OptimalControlProblemBase) supplies its own override set. A derived
    // class that declares its own `solve()` hides this overload of that
    // name unless it re-exposes it with `using BackendProblemBase::solve;`
    // -- none of the three currently declares a 0-arg `solve()` of its own,
    // so none needs to.
    // -------------------------------------------------------------------

    /// @brief Runs a staged solve against `engine`: an optional Feasible
    ///        presolve stage, the main stage (`opts.mode`), and an optional
    ///        Optimal polish stage, in that order. Every stage that runs
    ///        appends its StageResult to the returned SolveResult in run
    ///        order and runs to completion regardless of an earlier stage's
    ///        status -- a non-convergent stage is a value in that stage's
    ///        report, not a thrown exception. The exceptions: a stage that
    ///        ends kInterrupted ends the solve and no later stage starts; and
    ///        a polish stage is skipped when a mesh update or the
    ///        re-transcription after it failed while the last main stage had
    ///        no solution, with the last stage's engine_notes_["polish"]
    ///        saying so.
    ///
    /// Refused before any stage runs (`std::invalid_argument`, in this
    /// order): `opts.polish` paired with `opts.mode == Mode::Feasible`;
    /// `opts.presolve`/`opts.presolve_engine` paired with
    /// `opts.mode == Mode::Feasible`; a presolve stage asked of an engine
    /// with no feasibility-only mode (SqpSolver/IpoptSolver, whether named by
    /// `opts.presolve_engine` or inherited from `engine` by
    /// `opts.presolve == true`); an adaptive mesh with IpoptSolver as the
    /// main engine, which reports no constraint residuals to estimate the
    /// mesh error from; `engine`, `opts.presolve_engine` (if set) or
    /// `opts.polish` (if set) already inside another solve() call (a
    /// per-engine concurrency latch -- engines serve solves sequentially,
    /// never concurrently), or this problem (or any phase an
    /// OptimalControlProblem holds) already inside another solve() call (the
    /// same latch, with its own refusal: a phase cannot be solved alone while
    /// a problem holding it is being solved). A `opts.presolve_engine` with
    /// `opts.presolve == false` is not a refusal: it implies
    /// `presolve = true`.
    ///
    /// `opts.warm`, when set, seeds the primal/dual state of whichever stage
    /// runs FIRST (presolve if requested, else main). A payload that is
    /// EMPTY, or that carries a non-finite value in any block, is not a
    /// refusal: that stage simply runs cold, and the reason is recorded in
    /// the first stage's `engine_notes_["warm_payload"]`. This is what makes
    /// the documented retry idiom -- solve, and on a non-convergent result
    /// solve again with `warm=` that result -- work in the case it exists
    /// for: a diverged stage's export is exactly the payload most likely to
    /// be non-finite. A payload that is usable but was taken under a
    /// DIFFERENT declaration is still refused, naming both keys' digests.
    /// A payload whose multipliers came from a feasibility-only stage
    /// (`set_warm()` records that from a finished solve; a payload assigned
    /// straight to `opts.warm` states nothing about where it came from and is
    /// taken as given) seeds an optimality stage with its PRIMAL alone --
    /// feasibility duals price a different objective -- and that too is
    /// recorded in the same annex note.
    ///
    /// A stage after the first is seeded by its immediate predecessor's own
    /// `StageOutput::warm_` export WHEN BOTH RAN THE SAME MODE: the main
    /// stage's export seeds a `Mode::Optimal` polish stage that follows it,
    /// multipliers included. A `Mode::Feasible` presolve stage hands the
    /// optimality main stage its PRIMAL only -- through the problem itself,
    /// since `accept_stage()` has already written that point back before the
    /// main stage reads `initial_primal()` -- and does not seed its
    /// multipliers, which are duals of the feasibility measure it minimized
    /// rather than of the objective the main stage minimizes. Seeding them
    /// costs the main stage iterations. None of this depends on `opts.warm`,
    /// which only ever seeds the first stage. A predecessor's export seeds
    ///        the next stage under the same two conditions as a caller's payload:
    ///        non-empty, and finite throughout. It also runs cold when the two
    ///        engines read the problem's bounds differently because their
    ///        `common.infinite_bound` options differ. A polish stage whose
    ///        main stage's export is unusable -- its main stage diverged, exported nothing,
    ///        or produced a payload the engine cannot take -- runs cold from
    ///        the point that stage left on the problem, and records why in its
    ///        own `engine_notes_["warm_handoff"]`.
    ///
    /// `prepare_solve()` (transcribe-if-needed) runs before the stamp check,
    /// so the check compares against the transcription this call will
    /// actually solve.
    ///
    /// @throws std::invalid_argument per the refusal matrix above, or
    ///         whatever `run_engine_stage` itself throws for a malformed
    ///         problem or an engine-specific mode refusal (e.g. SQP/Ipopt +
    ///         Mode::Feasible).
    SolveResult solve(EngineRef engine, const SolveOptions &opts = SolveOptions{});

    /// @brief Convenience overloads: the same call, taking a concrete engine
    ///        by lvalue reference instead of an already-formed EngineRef, so
    ///        a caller can write `problem.solve(ipm, opts)` directly. Each
    ///        forwards to the EngineRef overload above via `&e`; EngineRef
    ///        itself is unchanged (still a non-owning pointer variant) --
    ///        these exist purely so the caller does not have to spell that
    ///        `&` out at every call site.
    SolveResult solve(IpmSolver &e, const SolveOptions &opts = SolveOptions{}) {
        return this->solve(EngineRef{&e}, opts);
    }
    SolveResult solve(SqpSolver &e, const SolveOptions &opts = SolveOptions{}) {
        return this->solve(EngineRef{&e}, opts);
    }
    SolveResult solve(IpoptSolver &e, const SolveOptions &opts = SolveOptions{}) {
        return this->solve(EngineRef{&e}, opts);
    }

    /// @brief The most recently completed solve()'s result: a reference to
    ///        the snapshot this problem cached when that call returned.
    ///        Nothing in the problem writes into that cached value
    ///        afterwards, so reading it twice -- or after the problem has
    ///        since been re-transcribed, or re-solved differently -- still
    ///        reports the solve it was taken from, until the next solve()
    ///        replaces it wholesale.
    /// @throws std::logic_error if no solve() has completed on this
    ///         instance yet.
    const SolveResult &last_result() const;

  protected:
    /// @brief Transcribes the problem if needed, so that problem_ (and any
    ///        per-type solver state) is current for the solve() call about to
    ///        run. One override per concrete problem type.
    virtual void prepare_solve() = 0;

    /// @brief The full decision-variable vector solve() seeds the first
    ///        stage's starting point with -- the active trajectory/static
    ///        parameters flattened (Phase/OCP) or the active variables
    ///        vector (a bare VF problem), read AFTER prepare_solve() has run.
    virtual Eigen::VectorXd initial_primal() const = 0;

    /// @brief Converts a solver-scale objective value to the caller's scale
    ///        for the stage that ended at @p x, a point in solver variables.
    ///        The default returns @p solver_value unchanged. When rescaling
    ///        fails because evaluation threw, @p error_note receives the
    ///        exception's message.
    virtual double objective_in_caller_scale(double solver_value, const Eigen::VectorXd &x,
                                             std::string *error_note = nullptr) const {
        (void)x;
        (void)error_note;
        return solver_value;
    }

    /// @brief Runs one stage and converts its reported objective to the
    ///        caller's scale before the report is stored or copied.
    StageOutput run_stage(EngineRef engine, Mode mode, const Eigen::VectorXd &x0,
                          const hven::WarmStart *warm);

    /// @brief Converts a solver-scale objective to the caller's scale from the
    ///        per-piece scales of the solved transcription. Non-finite values
    ///        stay as they are; no objectives leave the value unchanged; a
    ///        wrong-sized point gives NaN; an evaluation that throws gives NaN
    ///        and, when @p error_note is non-null, records the exception's text.
    static double rescale_objective(double solver_value, const Eigen::VectorXd &x,
                                    const hven::AssemblyDeclaration &declaration,
                                    const std::vector<double> &piece_scales,
                                    std::string *error_note = nullptr);

    /// @brief Writes one finished stage's primal/dual output back onto the
    ///        problem (and its post-optimality constraint info, when the
    ///        engine reported residuals), so the next stage's
    ///        initial_primal() reflects it.
    virtual void accept_stage(const StageOutput &out) = 0;

    /// @brief Slices `r.phases_` from the just-finished solve; `r` already
    ///        carries `r.stages_`/`r.status_`/`r.warm_`/`r.structure_key_`.
    ///        Base: no-op, `r.phases_` stays empty -- a bare VF problem
    ///        (OptimizationProblem) has no phases and keeps this no-op;
    ///        ODEPhaseBase and OptimalControlProblemBase each override it
    ///        with their own real per-phase slicing.
    virtual void fill_phase_results(SolveResult &r) const { (void)r; }

    /// @brief Whether this problem type runs an adaptive-mesh loop inside
    ///        the main stage. Base: false (a bare VF problem never does).
    virtual bool adaptive_mesh_enabled() const { return false; }

    /// @brief The object identities the concurrency latch keys on for this
    ///        problem: the problem itself, plus any phase objects a problem
    ///        type owns. Base: only this object; OptimalControlProblemBase
    ///        adds each of its phases, so a phase cannot be solved alone while
    ///        a problem holding it is being solved, and vice versa.
    virtual std::vector<const void *> solve_identities() const { return {this}; }

    /// @brief Runs the main stage as an adaptive-mesh loop: `active_
    ///        solve_options_->presolve` (if set) runs a Feasible stage
    ///        before mesh iteration 0 only, unless the override's own
    ///        `solve_only_first_`-shaped knob says to repeat it every
    ///        iteration; every iteration's optimality run (`mode`) is one
    ///        `run_engine_stage` call. The override appends one StageResult
    ///        per internal engine call to `r.stages_`, in run order, and
    ///        sets `r.warm_` to the LAST main-mode stage's export (the seed
    ///        solve() hands a polish stage). Only called when
    ///        `adaptive_mesh_enabled()` is true; Phase and OCP each reshape
    ///        their own mesh loop by calling run_amr_loop() below with their
    ///        mesh-specific callbacks. The base body is unreachable through
    ///        solve() (it never calls this when `adaptive_mesh_enabled()` is
    ///        false) and throws if reached some other way.
    virtual AmrLoopOutcome run_adaptive_mesh(EngineRef engine, Mode mode, SolveResult &r);

    /// @brief The mesh-representation-specific callbacks run_amr_loop()
    ///        needs from a concrete adaptive-mesh problem type. Everything
    ///        that is NOT mesh-representation-specific -- stage bookkeeping,
    ///        the re-transcription gate, warm seeding, the banner/timer --
    ///        lives once in run_amr_loop()
    ///        itself, so the two overrides (Phase, OCP) cannot drift apart
    ///        on those parts.
    struct AmrLoopHooks {
        std::function<void()> init_mesh;               ///< init_mesh_refinement() / init_meshs().
        std::function<bool(int iter)> mesh_converged;  ///< check_mesh()-shaped test for `iter`.
        std::function<void()> update_mesh;             ///< update_mesh() / update_meshs(...).
        std::function<void(int iter)> print_iteration; ///< per-iteration mesh-state print.
        const char *converged_message = "";            ///< e.g. "Mesh Converged".
        const char *not_converged_message = "";        ///< e.g. "Mesh Not Converged".
    };

    /// @brief Shared adaptive-mesh loop body: presolve (optional, before
    ///        mesh iteration 0, repeated every iteration when
    ///        `solve_only_first` is false) then one main-mode
    ///        `run_engine_stage` call per mesh iteration, re-transcribing
    ///        (`prepare_solve()`) before every stage -- a mesh iteration
    ///        invalidates the prior transcription (`reset_transcription()`).
    ///        `hooks` supplies the mesh-representation-specific
    ///        pieces; `mesh_abort_status`/`max_mesh_iters`/`solve_only_first`/
    ///        `print_mesh_info` are the calling type's own settings, read by
    ///        the override and passed through unchanged. The loop stops when
    ///        hven::severity(status) >= hven::severity(mesh_abort_status), when
    ///        a main stage ends kTimeLimit (whatever mesh_abort_status is), or
    ///        when any stage ends kInterrupted. After a solved main stage
    ///        (kOptimal or kAcceptable), only an hven::EvaluationError from
    ///        `hooks.mesh_converged` is caught; after any other status, a
    ///        std::logic_error or std::runtime_error from
    ///        `hooks.mesh_converged`, `hooks.update_mesh`, or the
    ///        re-transcription that follows a mesh update is caught
    ///        (std::exception is not, so nanobind's python_error and
    ///        std::bad_alloc propagate). A caught error ends the loop instead
    ///        of the solve: the last main stage keeps its status, records
    ///        `engine_notes_["mesh_check"]` with the error's text, and prints
    ///        "Mesh Check Failed: Aborting" when `print_mesh_info` is set.
    ///        print_iteration is not called for the iteration that failed;
    ///        other exceptions propagate, and init_mesh is not wrapped.
    /// @return `status_` is always `r.stages_.back().status_` on return;
    ///         `mesh_failed_after_unsolved_stage_` is true when the loop ended
    ///         at a caught error from `hooks.update_mesh` or the
    ///         re-transcription that follows a mesh update, while the last
    ///         main stage had no solution.
    AmrLoopOutcome run_amr_loop(EngineRef engine, Mode mode, SolveResult &r,
                                hven::SolveStatus mesh_abort_status, int max_mesh_iters,
                                bool solve_only_first, bool print_mesh_info,
                                const AmrLoopHooks &hooks);

    /// @brief The options of the solve() call presently dispatching on this
    ///        instance, or null outside of one. Set for the duration of the
    ///        run_adaptive_mesh() call above so an override can read
    ///        presolve/presolve_engine/warm without widening that method's
    ///        own fixed signature; never persists past the solve() call that
    ///        set it.
    const SolveOptions *active_solve_options_ = nullptr;

  private:
    /// @brief solve() body: checks the refusal matrix, latches the engines,
    ///        and runs the stages. When @p latch_problem is true it also
    ///        latches the problem identities (the public solve() path);
    ///        jet_run() passes false because it already holds that latch
    ///        around jet_initialize()/jet_release().
    SolveResult solve_impl(EngineRef engine, const SolveOptions &opts_in, bool latch_problem);

    /// @brief Value cache backing last_result(); unset until the first
    ///        solve() call completes.
    std::optional<SolveResult> last_result_cache_;

    /// @brief Non-owning prototype engine staged by set_jet_job(); unset
    ///        (nullopt) until that call runs. jet_run() clones this on every
    ///        call rather than dispatching through it directly -- see
    ///        set_jet_job()'s doc comment for the lifetime contract this
    ///        implies.
    std::optional<EngineRef> jet_prototype_;

    /// @brief Solve options set_jet_job() stages for jet_run() to pass the
    ///        per-call clone; copied by value from the caller's argument.
    ///        `jet_solve_options_->presolve_engine`/`->polish`, when set,
    ///        point into jet_presolve_engine_storage_/jet_polish_engine_storage_
    ///        below rather than into whatever storage the caller's own
    ///        SolveOptions argument used -- see set_jet_job()'s doc comment.
    std::optional<SolveOptions> jet_solve_options_;

    /// @brief Owns the EngineRef VALUE (a small pointer variant, not the
    ///        engine it names) that jet_solve_options_->presolve_engine
    ///        points at, when set_jet_job() was called with a presolve
    ///        engine. SolveOptions::presolve_engine is a raw, non-owning
    ///        EngineRef* -- fine for solve(), where the caller's own local
    ///        naturally outlives one synchronous call, but a staged
    ///        set_jet_job() call can run much later (inside a Jet::map on a
    ///        pool worker thread), so set_jet_job() copies the pointee HERE
    ///        instead of trusting a caller-side temporary to still be alive
    ///        then. The referenced engine ITSELF is still the caller's
    ///        responsibility to keep alive -- this only owns the pointer
    ///        variant, not the object it points to.
    std::optional<EngineRef> jet_presolve_engine_storage_;

    /// @brief Same as jet_presolve_engine_storage_ above, for
    ///        jet_solve_options_->polish.
    std::optional<EngineRef> jet_polish_engine_storage_;

    /// @brief Owns the WarmStart VALUE (a value-semantic struct, unlike
    ///        the two above) that jet_solve_options_->warm points at, when
    ///        set_jet_job() was called with warm= set. Same rationale as
    ///        jet_presolve_engine_storage_/jet_polish_engine_storage_: a
    ///        staged call can run long after whatever the caller's own
    ///        SolveOptions.warm pointed at (e.g. a stack-local SolveResult)
    ///        has gone out of scope, so the payload is copied here instead
    ///        of trusted to still be alive later.
    std::optional<hven::WarmStart> jet_warm_storage_;

  public:
    /// Compute default partition count from the global thread budget.
    /// Over-partitions by 4x so the work-stealing pool can smooth out
    /// unequal partition costs.
    ///
    /// @return 1 on a single-thread budget, else 4x the thread count.
    static int default_num_partitions() {
        int nt = tycho::utils::get_num_threads();
        if (nt <= 1)
            return 1;
        return nt * 4;
    }

    /// Applies the default partitioning: num_partitions_ from
    /// default_num_partitions(). The engine's backend thread count is a
    /// per-engine setting: its option common.threads.
    virtual void init_partitions() { this->num_partitions_ = default_num_partitions(); }

    /// @brief Sets the number of evaluation partitions the problem is split over.
    /// @param num_partitions Partition count; must be positive.
    ///
    /// Partition count and backend thread count are independent settings: the
    /// latter is the engine's option common.threads.
    ///
    /// @throws std::invalid_argument if `num_partitions < 1`.
    virtual void set_num_partitions(int num_partitions) {
        if (num_partitions < 1) {
            throw std::invalid_argument("Number of partitions must be positive");
        }
        this->num_partitions_ = num_partitions;
    }

    /// Prepares the problem for inline (non-partitioned) evaluation inside
    /// a batched (Jet) solve; must leave num_partitions_ == 1.
    virtual void jet_initialize() = 0;

    /// @brief Releases whatever jet_initialize() acquired.
    virtual void jet_release() = 0;

    /// @brief Stages a batched (Jet) solve on this problem: jet_run() clones
    ///        `prototype` -- and, if staged, `opts.presolve_engine`/
    ///        `opts.polish` too -- once per jet_run() call (hven::worker_options
    ///        for IpmSolver/SqpSolver, clone_prototype() for IpoptSolver), and
    ///        calls this->solve() on the clones with `opts`.
    ///        `prototype` (and any staged auxiliary engine) is never run
    ///        itself, only copied from. This is what lets one prototype (and
    ///        one presolve/polish engine) be shared as the job description
    ///        across every problem in a Jet::map batch: each pool-worker's
    ///        jet_run() call gets its own independent set of clones, so none
    ///        of them ever contends on the shared engines' own per-engine
    ///        concurrency latch (solve()'s "this engine instance is already
    ///        inside a solve" guard), and every shared engine is left
    ///        exactly as cold as it started once the whole batch finishes.
    ///        A problem instance is latched by jet_run() from before its
    ///        jet_initialize() until after its jet_release(), so it must
    ///        appear in only one job of a batch at a time.
    ///
    ///        Refusal-matrix predicates that do not depend on engine/NLP
    ///        state (`polish=` with `mode=Feasible`, `presolve=`/
    ///        `presolve_engine=` with `mode=Feasible`, and a presolve stage
    ///        asked of an engine with no feasibility-only mode) are checked
    ///        here too, eagerly -- the same checks solve() runs, but surfaced
    ///        at the call that staged the bad combination rather than from
    ///        inside a Jet::map pool worker.
    ///
    ///        jet_run()'s clones are NOT byte-identical to what solve() would
    ///        hand the same engine object: an interior-point or SQP clone
    ///        runs with one backend thread and prints nothing
    ///        (hven::worker_options).
    ///
    /// @param prototype Non-owning reference. The CALLER must keep the
    ///        referenced engine alive for as long as jet_run() can still be
    ///        called on this problem -- i.e. for the duration of any
    ///        Jet::map call this problem participates in -- the same
    ///        lifetime contract solve()'s own EngineRef parameter already
    ///        carries, just held open longer because this stages the call
    ///        rather than running it immediately. clear_jet_job() is the
    ///        supported way to end that requirement early.
    /// @param opts Copied by value onto this problem. When `opts.presolve_engine`,
    ///        `opts.polish`, or `opts.warm` are set, the VALUE each points at
    ///        is also copied -- into jet_presolve_engine_storage_/
    ///        jet_polish_engine_storage_/jet_warm_storage_, which this
    ///        problem instance owns -- so the caller's own SolveOptions
    ///        argument (and whatever temporary held those pointees) may go
    ///        out of scope immediately after this call returns. The
    ///        referenced ENGINE objects named by `presolve_engine`/`polish`
    ///        are a different matter (an engine is not copyable/clonable in
    ///        place): those are only cloned later, inside jet_run(), so the
    ///        CALLER must still keep them alive for as long as jet_run() can
    ///        run -- exactly the same contract `prototype` carries above.
    ///        `opts.warm`'s pointee (WarmStart) IS a value type, so it is
    ///        fully copied here and carries no such requirement.
    /// @throws std::invalid_argument per the refusal-matrix predicates above.
    void set_jet_job(EngineRef prototype, SolveOptions opts) {
        if (opts.polish != nullptr && opts.mode == Mode::Feasible) {
            throw std::invalid_argument(
                "polish= is an optimality refinement; it cannot follow mode=Feasible");
        }
        if ((opts.presolve || opts.presolve_engine != nullptr) && opts.mode == Mode::Feasible) {
            throw std::invalid_argument(
                "presolve= runs a feasibility stage; mode=Feasible already is one");
        }
        if (opts.presolve_engine != nullptr) {
            // Not a refusal: an explicit override engine implies presolve --
            // mirrors solve()'s own normalization.
            opts.presolve = true;
        }
        if (opts.presolve) {
            refuse_presolve_engine_without_feasible_mode(
                opts.presolve_engine != nullptr ? *opts.presolve_engine : prototype);
        }

        this->jet_prototype_ = prototype;

        if (opts.presolve_engine != nullptr) {
            this->jet_presolve_engine_storage_ = *opts.presolve_engine;
            opts.presolve_engine = &*this->jet_presolve_engine_storage_;
        } else {
            this->jet_presolve_engine_storage_.reset();
        }

        if (opts.polish != nullptr) {
            this->jet_polish_engine_storage_ = *opts.polish;
            opts.polish = &*this->jet_polish_engine_storage_;
        } else {
            this->jet_polish_engine_storage_.reset();
        }

        if (opts.warm != nullptr) {
            this->jet_warm_storage_ = *opts.warm;
            // Not a plain assignment to opts.warm: the copy has to keep
            // whatever set_warm() recorded about the original -- see
            // SolveOptions::rebind_warm_to_copy().
            opts.rebind_warm_to_copy(&*this->jet_warm_storage_);
        } else {
            this->jet_warm_storage_.reset();
        }

        this->jet_solve_options_ = std::move(opts);
    }

    /// @brief Convenience overloads: the same call, taking a concrete engine
    ///        by lvalue reference instead of an already-formed EngineRef --
    ///        mirrors solve()'s own convenience overloads above.
    void set_jet_job(IpmSolver &e, SolveOptions opts) {
        this->set_jet_job(EngineRef{&e}, std::move(opts));
    }
    void set_jet_job(SqpSolver &e, SolveOptions opts) {
        this->set_jet_job(EngineRef{&e}, std::move(opts));
    }
    void set_jet_job(IpoptSolver &e, SolveOptions opts) {
        this->set_jet_job(EngineRef{&e}, std::move(opts));
    }

    /// @brief Un-stages whatever set_jet_job() staged: detaches the
    ///        prototype and clears every piece of owned storage (the
    ///        auxiliary-engine references, the warm-start payload, and the
    ///        options themselves). This is the supported way to let a
    ///        staged engine go out of scope -- without calling this first,
    ///        the problem retains a non-owning pointer to it indefinitely,
    ///        and any later jet_run() (or Jet::map call that includes this
    ///        problem) dereferences whatever is left there.
    ///
    ///        jet_release() deliberately does NOT do this: it runs at the
    ///        end of every jet_run() call, successful or not, and a batch
    ///        must stay re-runnable afterward -- clearing the staged job on
    ///        every call would defeat the point of staging it once for many
    ///        jet_run() calls.
    void clear_jet_job() {
        this->jet_prototype_.reset();
        this->jet_solve_options_.reset();
        this->jet_presolve_engine_storage_.reset();
        this->jet_polish_engine_storage_.reset();
        this->jet_warm_storage_.reset();
    }

    /// @brief Runs the job set_jet_job() staged: take the problem latch,
    ///        jet_initialize(), clone the staged prototype engine (and, if
    ///        staged, the presolve/polish auxiliary engines), solve with the
    ///        clones and staged options, jet_release(), and return the
    ///        deciding stage's status. last_result() reflects this call
    ///        afterward, same as any other solve() call. Called by Jet::map
    ///        on pool worker threads (see the concurrency note on
    ///        set_jet_job() above for why that is safe against shared
    ///        engines). The problem (and its phases) is latched from before
    ///        jet_initialize() until after jet_release(), so two jet_run()
    ///        calls on the same instance cannot overlap and a refused call
    ///        leaves the problem untouched (no initialize or release).
    ///
    /// jet_release() still runs when the inner solve throws, so a failed
    /// jet_run() leaves the problem in the same released state a successful
    /// one would.
    ///
    /// @throws std::logic_error if set_jet_job() was never called on this
    ///         instance (or clear_jet_job() ran since). Otherwise, whatever
    ///         this->solve() itself throws for a malformed problem or an
    ///         engine-specific mode refusal.
    hven::SolveStatus jet_run();
};

namespace ipopt_backend {

/// True when this build was configured with Ipopt support linked in.
bool available();

/// Run Ipopt on `nlp` from starting point `x0`. `ipopt_options` are string
/// key/value options forwarded verbatim to Ipopt (e.g.
/// {"linear_solver", "pardisomkl"}), applied after the matched-tolerance
/// baseline so they win. `tolerance_baseline` supplies that baseline (tol,
/// constr_viol_tol, acceptable_tol, acceptable_constr_viol_tol, max_iter),
/// because an IpoptSolver engine carries no tolerance settings of its own;
/// run_engine_stage() passes hven's default options.
///
/// `equality_rows` is where the row multipliers are split into equality and
/// inequality multipliers.
///
/// A real implementation is linked only in builds configured with Ipopt
/// support; the stub throws std::runtime_error.
///
/// @throws std::runtime_error if `nlp` is null, or (stub build) unconditionally.
IpoptSolveOutput solve(const std::shared_ptr<hven::Nlp> &nlp, int equality_rows,
                       const Eigen::VectorXd &x0,
                       const std::map<std::string, std::string> &ipopt_options,
                       const hven::IpmOptions &tolerance_baseline);

} // namespace ipopt_backend

} // namespace tycho::solvers
