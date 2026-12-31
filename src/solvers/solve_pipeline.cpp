// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// The staged solve() pipeline on BackendProblemBase: the refusal matrix,
// the concurrency latch on engines and problems, the warm-start stamp
// pre-check, and the presolve/main/polish stage sequence -- coded once here,
// for every concrete
// problem type (OptimizationProblem, ODEPhaseBase, OptimalControlProblemBase),
// which supply only the hooks declared in nlp_backend.h.
//
// STAGE SEQUENCE. presolve (Mode::Feasible, on presolve_engine if given, else
// the main engine) -> main (opts.mode; an adaptive-mesh problem runs its own
// mesh loop here, via run_adaptive_mesh) -> polish (Mode::Optimal, on
// opts.polish, warm-seeded from the main stage's own export). Every stage
// that runs appends its StageResult, in run order, and runs to completion
// regardless of an earlier stage's status: a non-convergent stage is a value
// that stage's report, never a thrown exception.
//
// WARM SEEDING chains a stage to its predecessor, but only where the
// multipliers mean the same thing on both sides. The caller's opts.warm, when
// set, seeds only whichever stage runs FIRST (presolve if requested, else
// main) -- a one-shot value, exactly as run_engine_stage already documents.
// After that, a stage is seeded by its immediate
// predecessor's own StageOutput::warm_ export WHEN BOTH RAN THE SAME MODE:
// the main stage's export seeds a polish stage that follows it, multipliers
// and all, which is the whole point of the polish stage.
//
// A Mode::Feasible presolve stage is the exception, and the reason the rule
// is stated in terms of modes at all. Its multipliers are duals of the
// feasibility measure IT minimized, not of the objective the main stage
// minimizes, and seeding an optimality stage with them measurably costs that
// stage iterations. So the presolve hands the main stage its PRIMAL only --
// which needs no payload: accept_stage() has already written the presolve's
// point onto the problem, so initial_primal() for the main stage IS the
// presolve's solution, and the engine derives its own multipliers from
// there, exactly as it does on a cold optimality run. The same holds inside
// the adaptive-mesh loop, where a presolve stage precedes mesh iteration 0's
// main stage (and, when solve_only_first is false, every iteration's). The
// adaptive-mesh loop still records SolveResult::warm_ from whichever
// main-mode stage ran LAST, since that is the one a polish stage after the
// loop should seed from.
//
// The CALLER's own opts.warm is screened in this order: a payload that is
// empty costs the seeding and nothing more -- the first stage runs cold and
// records why in its engine_notes_["warm_payload"] -- rather than raising; a
// payload whose declaration key differs from the current transcription's
// refuses, naming both digests; a non-finite payload costs the seeding and
// nothing more, with the same note. This is what keeps the
// documented retry idiom (solve; on a non-convergent result, solve again with
// warm= that result) working in the case it exists for: a stage that failed
// often exports nothing. And it is held to the mode rule too: a payload a
// caller took from a solve whose deciding stage ran Mode::Feasible
// (SolveOptions::set_warm() records that; a bare hven::WarmStart carries no
// such record and is taken as given) seeds an optimality first stage with its
// primal alone, and says so in the same note.
//
// ENGINE HAND-OFF. Each engine solves its own hven::Problem, built from the
// one declaration the TranscribedProblem keeps, so no engine sees another's
// layout and any stage can follow any other.
//
// Main -> polish is the one hand-off that passes a payload from stage to
// stage (the presolve seam passes only a point, through the problem), and
// that payload is screened before it seeds anything: it must be non-empty AND
// finite in every block (warm_or_null() below). The main stage exports nothing
// when its multipliers are not prices of the problem's constraints (engines.cpp
// drops them). Then the polish stage runs unseeded, from the point the main
// stage left on the problem, and its annex says so -- instead of the run
// failing on a block-size mismatch or a downstream non-finite-value check.

#include "tycho/detail/solvers/nlp_backend.h"
#include "tycho/detail/solvers_vf/transcribed_problem.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/color.h>
#include <fmt/format.h>

#include "tycho/detail/utils/timer.h"
#include <hven/core/errors.h>
#include <hven/core/types.h>
#include <hven/ipm/ipm_options.h>
#include <hven/model/assembly_declaration.h>
#include <hven/model/structure_identity.h>
#include <hven/sqp/sqp_options.h>

namespace tycho::solvers {

namespace {

/// @brief The address a concurrency latch keys on for whichever concrete
///        engine type an EngineRef holds -- type-erased, so two EngineRef
///        values naming the SAME underlying engine object key identically
///        regardless of which alternative the variant happens to hold at
///        each call site.
const void *engine_identity(EngineRef e) {
    return std::visit([](auto *p) -> const void * { return p; }, e);
}

/// @brief Process-wide set of engine and problem identities presently inside
///        a solve() call. One table keyed by the address serves every engine
///        class and every problem type.
std::mutex &solve_latch_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_set<const void *> &identities_in_solve() {
    static std::unordered_set<const void *> s;
    return s;
}

constexpr const char *kEngineInSolve =
    "this engine instance is already inside a solve; engines serve solves sequentially";
constexpr const char *kProblemInSolve =
    "this phase or problem is already being solved, in another thread or from a callback of "
    "its own solve; use a copy for each thread";

/// @brief RAII latch on one identity: acquired in the constructor, released
///        in the destructor, refusing a re-entrant acquire with `refusal`.
class SolveLatch {
  public:
    SolveLatch(const void *key, const char *refusal) : key_(key) {
        std::lock_guard<std::mutex> lock(solve_latch_mutex());
        if (!identities_in_solve().insert(key_).second) {
            throw std::invalid_argument(refusal);
        }
    }
    SolveLatch(const SolveLatch &) = delete;
    SolveLatch &operator=(const SolveLatch &) = delete;
    SolveLatch(SolveLatch &&other) noexcept : key_(other.key_) { other.key_ = nullptr; }
    SolveLatch &operator=(SolveLatch &&) = delete;
    ~SolveLatch() {
        if (key_ == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(solve_latch_mutex());
        identities_in_solve().erase(key_);
    }

  private:
    const void *key_;
};

/// @brief Latches every DISTINCT identity in `keys` for the call's duration,
///        refusing the first one already inside another solve() with
///        `refusal`.
std::vector<SolveLatch> latch_identities(std::vector<const void *> keys, const char *refusal) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    std::vector<SolveLatch> latches;
    latches.reserve(keys.size());
    for (const void *k : keys) {
        latches.emplace_back(k, refusal);
    }
    return latches;
}

/// @brief Latches every DISTINCT engine identity this solve() call names --
///        `engine` itself, plus `opts.presolve_engine`/`opts.polish` when set
///        and not already latched -- for the call's duration. Using the same
///        engine object in two roles within ONE call (e.g. polish == the
///        main engine) latches it once, not twice: that is sequential reuse
///        within one call, not concurrency across two.
std::vector<SolveLatch> latch_solve_engines(EngineRef engine, const SolveOptions &opts) {
    std::vector<const void *> keys;
    keys.push_back(engine_identity(engine));
    if (opts.presolve_engine != nullptr) {
        keys.push_back(engine_identity(*opts.presolve_engine));
    }
    if (opts.polish != nullptr) {
        keys.push_back(engine_identity(*opts.polish));
    }
    return latch_identities(std::move(keys), kEngineInSolve);
}

/// @brief Latches every DISTINCT problem and phase identity this solve() call
///        names -- the problem itself, plus every phase an
///        OptimalControlProblem holds -- for the call's duration.
std::vector<SolveLatch> latch_solve_problems(std::vector<const void *> keys) {
    return latch_identities(std::move(keys), kProblemInSolve);
}

/// @brief Appends one stage's report to `r.stages_`, tagging it with `role`.
void append_stage(SolveResult &r, const StageOutput &out, const char *role) {
    StageResult report = out.report_;
    report.role_ = role;
    r.stages_.push_back(std::move(report));
}

/// @brief Makes `out` the deciding stage: records its warm-start export and
///        declared-space multipliers on `r`.
void take_deciding_stage(SolveResult &r, const StageOutput &out) {
    r.warm_ = out.warm_;
    r.eq_lmults_ = out.eq_lmults_;
    r.iq_lmults_ = out.iq_lmults_;
    r.bound_lmults_ = out.bound_lmults_;
}

/// @brief True when the stage was stopped from outside. Whoever stopped it does
///        not want another stage to start, so the solve ends there.
bool interrupted(const StageResult &stage) {
    return stage.status_ == hven::SolveStatus::kInterrupted;
}

/// @brief The bound magnitude from which `engine` reads a bound as infinite.
double infinite_bound_of(EngineRef engine) {
    return std::visit(
        [](const auto *e) {
            using T = std::decay_t<decltype(*e)>;
            if constexpr (std::is_same_v<T, IpoptSolver>) {
                return hven::CommonOptions{}.infinite_bound;
            } else {
                return e->options().common.infinite_bound;
            }
        },
        engine);
}

/// @brief The declaration key a warm start must carry for `engine` to take it
///        on this declared problem. The engines read a bound at or beyond their
///        infinite-bound option as infinite before they take the key, so
///        hven::declaration_key() of the declaration itself can differ.
hven::DeclarationKey engine_key(EngineRef engine, const hven::AssemblyDeclaration &declared) {
    const double threshold = infinite_bound_of(engine);
    const auto read_bound = [threshold](double bound) {
        return std::abs(bound) >= threshold ? std::copysign(hven::kInfinity, bound) : bound;
    };
    hven::AssemblyDeclaration shape;
    shape.primal_vars = declared.primal_vars;
    shape.equality_rows = declared.equality_rows;
    shape.inequality_rows = declared.inequality_rows;
    shape.variable_bounds = declared.variable_bounds;
    for (hven::VariableBound &bound : shape.variable_bounds) {
        bound.lower = read_bound(bound.lower);
        bound.upper = read_bound(bound.upper);
    }
    return hven::declaration_key(shape);
}

/// @brief The two shapes a warm payload can carry that make it unusable as a
///        seed. Stated once here because two callers need them: warm_or_null()
///        turns them into "run this stage unseeded", and
///        warm_unusable_reason() turns them into the sentence the degraded
///        stage's annex carries. The reasons they are not refusals are on
///        those two functions.
bool warm_is_empty(const hven::WarmStart &w) { return w.empty(); }
/// The row multipliers can only be read through the problem they belong to, but
/// a payload with a NaN in any block does not compare equal to itself. An
/// infinite row multiplier beside a finite point and finite bound multipliers
/// passes, and the receiving engine refuses it by name.
bool warm_has_non_finite(const hven::WarmStart &w) {
    return !(w.x().allFinite() && w.z().allFinite() && w == w);
}

/// @brief `w` as a warm-start pointer to seed the next stage with, or null
///        when `w` is empty or carries a non-finite value in any block. The
///        stage then runs unseeded, from the primal the problem already holds.
///
///        An empty payload means the stage that produced `w` exported nothing.
///        A payload with a NaN or an infinity is, for example, one a caller
///        built. Handing either to an engine would throw
///        `std::invalid_argument` out of the engine's own checks, although a
///        stage that did not converge is a value here and never an exception.
///
///        The caller-supplied `opts.warm` is held to the SAME two conditions,
///        through warm_unusable_reason() below: the payload a caller is most
///        likely to hand back is the one a non-convergent solve just returned
///        (the documented retry idiom), which is often empty. Refusing it
///        there would make the retry raise in the one case it exists for.
const hven::WarmStart *warm_or_null(const hven::WarmStart &w) {
    return (warm_is_empty(w) || warm_has_non_finite(w)) ? nullptr : &w;
}

/// @brief Empty when `w` can seed a stage; otherwise a sentence naming why it
///        cannot, for the annex note the degraded stage carries.
///
/// The two unusable shapes are the two warm_or_null() above screens every
/// payload for -- an empty payload (the stage it came from exported nothing)
/// and a non-finite one. Neither is a caller error, so neither refuses; each
/// simply costs the seeding.
///
/// @param subject names the payload the sentence is about, since both places
///        a payload is screened write one of these notes: the caller's own
///        `opts.warm` on the first stage, and the main stage's export on a
///        polish stage that follows it.
std::string warm_unusable_reason(const hven::WarmStart &w, const char *subject) {
    if (warm_is_empty(w)) {
        return fmt::format("{0} was empty (the stage it came from exported no warm start), so "
                           "this stage ran cold, from the problem's own current point.",
                           subject);
    }
    if (warm_has_non_finite(w)) {
        return fmt::format("{0} carried a non-finite value, so this stage ran cold, from "
                           "the problem's own current point.",
                           subject);
    }
    return {};
}

/// @brief What warm_unusable_reason() calls the two payloads it is asked
///        about, so the sentence names the one the reader has to look at.
const char *kCallerPayload = "the warm= payload";
const char *kPredecessorExport = "the preceding stage's own export";

/// @brief The mode the FIRST stage of a solve() call runs: a presolve stage,
///        when one was asked for, always runs Mode::Feasible; otherwise the
///        main stage runs first, in the mode the call asked for. Read by both
///        solve() and run_amr_loop(), which each seed that first stage
///        themselves.
Mode first_stage_mode(const SolveOptions &opts) {
    return opts.presolve ? Mode::Feasible : opts.mode;
}

/// @brief Whether a usable caller payload's MULTIPLIERS may seed the first
///        stage. They may not when they were produced by a feasibility-only
///        stage and the stage about to run pursues optimality: those prices
///        belong to the feasibility measure, not to the objective. The
///        payload's primal still seeds that stage (solve() passes it as the
///        starting point); only the duals are dropped.
bool caller_warm_duals_travel(const SolveOptions &opts) {
    return !(opts.warm_duals_from_feasible_stage() && first_stage_mode(opts) == Mode::Optimal);
}

/// @brief Refuses, naming both sizes, a caller payload whose primal cannot BE
///        this stage's starting point because it does not have the problem's
///        own number of variables.
///
/// Unreachable through the declared path: the declaration key is compared
/// first, and the primal variable count is one of the dimensions that key is
/// taken over -- a payload of a different width keys differently and is
/// refused there, naming both digests. It is written as a refusal anyway
/// rather than as a silent skip because the alternative is worse than either:
/// skipping the seed leaves the stage's annex saying the payload's primal was
/// the starting point when it was not.
void refuse_payload_size_mismatch(Eigen::Index payload_size, Eigen::Index problem_size) {
    if (payload_size != problem_size) {
        throw std::invalid_argument(fmt::format(
            "solve: the warm-start payload's primal holds {0} entries but this problem's "
            "current point holds {1}; a payload seeding a stage's starting point must be "
            "stated over the same declared variables",
            payload_size, problem_size));
    }
}

/// @brief The sentence the first stage's annex carries when a usable caller
///        payload seeded that stage's PRIMAL but not its multipliers -- the
///        payload came from a feasibility-only stage, whose prices belong to
///        a different objective (top-of-file WARM SEEDING note).
const char *kWarmPrimalOnlyNote =
    "the warm= payload came from a feasibility solve, so this optimality stage took its primal "
    "as the starting point and derived its own multipliers: a feasibility stage's multipliers "
    "price the feasibility measure it minimized, not this stage's objective.";

/// @brief Owns one per-jet-call engine clone and exposes an EngineRef into
///        it. jet_run() constructs one of these for the prototype and, if
///        staged, one each for opts.presolve_engine/opts.polish -- so every
///        engine a batched call names gets its own independent clone rather
///        than sharing one across pool workers.
///
///        An IpmSolver or SqpSolver clone runs with one backend thread,
///        because the jobs already run in parallel, and prints nothing,
///        because the lines of parallel jobs would mix; to see a problem's
///        iterations, solve it alone. An IpoptSolver clone copies its option
///        map as it is.
class ClonedEngine {
  public:
    explicit ClonedEngine(EngineRef source) : storage_(clone_storage(source)) {}

    /// @return An EngineRef into this clone. Valid for as long as this
    ///         ClonedEngine instance is alive.
    EngineRef ref() {
        return std::visit([](auto &v) -> EngineRef { return EngineRef{&v}; }, this->storage_);
    }

  private:
    static std::variant<IpmSolver, SqpSolver, IpoptSolver> clone_storage(EngineRef source) {
        return std::visit(
            [](auto *p) -> std::variant<IpmSolver, SqpSolver, IpoptSolver> {
                using T = std::decay_t<decltype(*p)>;
                if constexpr (std::is_same_v<T, IpmSolver>) {
                    return IpmSolver{hven::worker_options(p->options())};
                } else if constexpr (std::is_same_v<T, SqpSolver>) {
                    return SqpSolver{hven::worker_options(p->options())};
                } else {
                    return clone_prototype(*p);
                }
            },
            source);
    }

    std::variant<IpmSolver, SqpSolver, IpoptSolver> storage_;
};

} // namespace

void change_idle_engine(const void *engine, const std::function<void()> &change) {
    std::lock_guard<std::mutex> lock(solve_latch_mutex());
    if (identities_in_solve().contains(engine)) {
        throw std::invalid_argument(kEngineInSolve);
    }
    change();
}

StageOutput BackendProblemBase::run_stage(EngineRef engine, Mode mode, const Eigen::VectorXd &x0,
                                          const hven::WarmStart *warm) {
    StageOutput out = run_engine_stage(engine, mode, *this->problem_, x0, warm);
    std::string rescale_note;
    out.report_.objective_ =
        this->objective_in_caller_scale(out.report_.objective_, out.primal_, &rescale_note);
    if (!rescale_note.empty()) {
        out.report_.engine_notes_["objective_rescale"] = rescale_note;
    }
    return out;
}

double BackendProblemBase::rescale_objective(double solver_value, const Eigen::VectorXd &x,
                                             const hven::AssemblyDeclaration &declaration,
                                             const std::vector<double> &piece_scales,
                                             std::string *error_note) {
    if (!std::isfinite(solver_value) || piece_scales.empty()) {
        return solver_value;
    }
    if (x.size() != declaration.primal_vars ||
        piece_scales.size() != declaration.objectives.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double first = piece_scales.front();
    bool all_equal = true;
    for (double scale : piece_scales) {
        if (std::abs(scale - first) > 1e-12 * std::max(std::abs(first), std::abs(scale))) {
            all_equal = false;
            break;
        }
    }
    if (all_equal) {
        return solver_value / first;
    }
    double total = 0.0;
    try {
        for (std::size_t i = 0; i < piece_scales.size(); ++i) {
            double value = 0.0;
            declaration.objectives[i].objective(1.0, x, value);
            total += value / piece_scales[i];
        }
    } catch (const std::exception &error) {
        if (error_note != nullptr) {
            const char *what = error.what();
            *error_note = (what != nullptr && what[0] != '\0')
                              ? what
                              : "exception while rescaling the objective";
        }
        return std::numeric_limits<double>::quiet_NaN();
    } catch (...) {
        if (error_note != nullptr) {
            *error_note = "unknown exception while rescaling the objective";
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    return total;
}

SolveResult BackendProblemBase::solve(EngineRef engine, const SolveOptions &opts_in) {
    return this->solve_impl(engine, opts_in, /*latch_problem=*/true);
}

SolveResult BackendProblemBase::solve_impl(EngineRef engine, const SolveOptions &opts_in,
                                           bool latch_problem) {
    SolveOptions opts = opts_in;

    // --- Refusal matrix, checked before touching the engine or the NLP ---
    if (opts.polish != nullptr && opts.mode == Mode::Feasible) {
        throw std::invalid_argument(
            "polish= is an optimality refinement; it cannot follow mode=Feasible");
    }
    if ((opts.presolve || opts.presolve_engine != nullptr) && opts.mode == Mode::Feasible) {
        throw std::invalid_argument(
            "presolve= runs a feasibility stage; mode=Feasible already is one");
    }
    if (opts.presolve_engine != nullptr) {
        // Not a refusal: an explicit override engine implies presolve.
        opts.presolve = true;
    }
    if (opts.presolve) {
        // A presolve stage runs Mode::Feasible, which only the interior-point
        // engine implements. Refused here rather than from inside the stage,
        // so the combination never gets as far as the latch or a
        // transcription.
        refuse_presolve_engine_without_feasible_mode(
            opts.presolve_engine != nullptr ? *opts.presolve_engine : engine);
    }
    if (this->adaptive_mesh_enabled() && std::holds_alternative<IpoptSolver *>(engine)) {
        throw std::invalid_argument(fmt::format(
            "adaptive mesh refinement requires an engine that reports constraint residuals; "
            "{0} does not report them",
            engine_name(engine)));
    }

    // Throws std::invalid_argument, naming the reason, if any named engine is
    // already inside another solve() call. The problem's own latch is held by
    // solve() and, for the inner solve, by jet_run() around its
    // initialize/release bracket.
    std::vector<SolveLatch> latches = latch_solve_engines(engine, opts);
    std::vector<SolveLatch> problem_latches =
        latch_problem ? latch_solve_problems(this->solve_identities()) : std::vector<SolveLatch>();

    // --- Transcription / wiring ---
    this->prepare_solve();

    // --- Warm-start pre-check ---
    // The checks run in this order: empty (costs the seeding and nothing
    // else -- the first stage runs cold and says so in its annex); a key
    // that differs from the current declaration's (refuses, naming both
    // digests); non-finite anywhere (costs the seeding and says so in its
    // annex); then the mode rule (a payload from a feasibility stage seeds
    // this optimality stage's primal only, and says that in the same annex
    // note). Empty comes first so a default-constructed payload (a
    // default stamp, which would otherwise read as "taken from a different
    // declared problem" -- true of the bytes, wrong about the cause) is
    // diagnosed as empty instead.
    //
    // The stamp check duplicates the engine's own check at solve entry (which
    // runs regardless); it exists here only so the refusal surfaces before any
    // stage work does.
    SolveResult result;
    const hven::WarmStart *first_stage_warm = nullptr;
    // Non-empty only on the primal-only path below: the caller's payload
    // seeds the first stage's starting point directly, since the problem's
    // own current point is not that payload's (a caller may hand back a
    // result taken on another instance of the same declared problem).
    Eigen::VectorXd first_stage_primal;
    std::string warm_annex_note;
    if (opts.warm != nullptr) {
        const EngineRef first_stage_engine =
            opts.presolve && opts.presolve_engine != nullptr ? *opts.presolve_engine : engine;
        warm_annex_note = warm_unusable_reason(*opts.warm, kCallerPayload);
        if (!warm_is_empty(*opts.warm)) {
            const hven::DeclarationKey current_key =
                engine_key(first_stage_engine, this->problem_->declaration());
            if (!(current_key == opts.warm->key())) {
                throw std::invalid_argument(fmt::format(
                    "solve: the warm-start payload's declaration key (digest={0}) does not match "
                    "the current transcription's declaration key (digest={1}); the payload was "
                    "taken from a different declared problem",
                    opts.warm->key().digest(), current_key.digest()));
            }
        }
        if (!warm_annex_note.empty()) {
            // The first stage runs cold and the note says why.
        } else if (caller_warm_duals_travel(opts)) {
            first_stage_warm = opts.warm;
        } else {
            // The duals are dropped, the primal is not: it is handed to the
            // stage as its starting point, in place of the problem's own
            // current point.
            refuse_payload_size_mismatch(opts.warm->x().size(), this->initial_primal().size());
            first_stage_primal = opts.warm->x();
            warm_annex_note = kWarmPrimalOnlyNote;
        }
    }

    bool mesh_failed_without_solution = false;
    if (this->adaptive_mesh_enabled()) {
        this->active_solve_options_ = &opts;
        AmrLoopOutcome amr_outcome;
        try {
            amr_outcome = this->run_adaptive_mesh(engine, opts.mode, result);
        } catch (...) {
            this->active_solve_options_ = nullptr;
            throw;
        }
        this->active_solve_options_ = nullptr;
        // run_adaptive_mesh is documented as returning the deciding stage's
        // status -- the one it just appended to result.stages_. Cross-check
        // that agreement rather than silently trusting one of the two: a
        // future override that lets them drift apart should fail loudly,
        // not silently pick whichever this call happened to read.
        if (result.stages_.empty() || amr_outcome.status_ != result.stages_.back().status_) {
            throw std::logic_error(
                "run_adaptive_mesh: returned status disagrees with the last appended stage's "
                "status_ (or appended no stage at all) -- these must stay in agreement");
        }
        mesh_failed_without_solution = amr_outcome.mesh_failed_after_unsolved_stage_;
    } else {
        if (opts.presolve) {
            EngineRef presolve_engine =
                opts.presolve_engine != nullptr ? *opts.presolve_engine : engine;
            StageOutput out = this->run_stage(presolve_engine, Mode::Feasible,
                                              this->initial_primal(), first_stage_warm);
            this->accept_stage(out);
            append_stage(result, out, "presolve");
            // The main stage that follows is seeded by this stage's PRIMAL
            // and nothing else -- carried by the accept_stage() above, which
            // is what initial_primal() below reads. The presolve's own
            // multipliers do not travel across the mode change (top-of-file
            // WARM SEEDING note), so its export is not staged onto the main
            // stage's engine at all.
            first_stage_warm = nullptr;
            take_deciding_stage(result, out);
        }

        if (result.stages_.empty() || !interrupted(result.stages_.back())) {
            this->prepare_solve();
            StageOutput main_out = this->run_stage(
                engine, opts.mode,
                first_stage_primal.size() != 0 ? first_stage_primal : this->initial_primal(),
                first_stage_warm);
            this->accept_stage(main_out);
            append_stage(result, main_out, "main");
            take_deciding_stage(result, main_out);
        }
    }

    if (opts.polish != nullptr && !interrupted(result.stages_.back())) {
        if (mesh_failed_without_solution) {
            // The mesh update or the re-transcription after it failed while the
            // last stage had no solution, so the polish stage is left out.
            result.stages_.back().engine_notes_["polish"] =
                "the polish stage did not run, because the mesh update or re-transcription "
                "after a stage without a solution failed.";
        } else {
            this->prepare_solve();
            // The one stage-to-stage hand-off that passes a payload: the main
            // stage's export seeds the polish stage, multipliers and all. When
            // that export is unusable (the main stage diverged, or captured
            // nothing), the polish stage runs cold from the point the main stage
            // left on the problem -- and says so in its own annex, under a key
            // that names the hand-off rather than the caller's payload. No engine
            // writes this key: an engine's own warm-start note is "warm_export".
            std::string handoff_note = warm_unusable_reason(result.warm_, kPredecessorExport);
            if (handoff_note.empty() &&
                !(result.warm_.key() == engine_key(*opts.polish, this->problem_->declaration()))) {
                handoff_note = "the payload's declaration key differs from the current "
                               "transcription's (the engines read this problem's bounds "
                               "differently because their common.infinite_bound options differ), "
                               "so this stage ran cold, from the problem's own current point.";
            }
            StageOutput polish_out =
                this->run_stage(*opts.polish, Mode::Optimal, this->initial_primal(),
                                handoff_note.empty() ? &result.warm_ : nullptr);
            this->accept_stage(polish_out);
            append_stage(result, polish_out, "polish");
            if (!handoff_note.empty()) {
                result.stages_.back().engine_notes_["warm_handoff"] = handoff_note;
            }
            take_deciding_stage(result, polish_out);
        }
    }

    if (result.stages_.empty()) {
        // Unreachable through the paths above (the main stage always runs
        // and always appends), but the failure mode if it somehow happened
        // -- SolveResult::final_stage()/status_ read out of an empty stage
        // list -- is worse than a clear refusal here.
        throw std::logic_error("solve: no stage ran (internal pipeline error)");
    }
    if (!warm_annex_note.empty()) {
        // The first stage is the one opts.warm would have seeded, whichever
        // role it took (presolve, main, or -- under adaptive mesh -- mesh
        // iteration 0's own first stage). The key names the caller's payload
        // specifically, and is one no engine writes: an engine's own
        // warm-start note is "warm_export", so this cannot overwrite one.
        result.stages_.front().engine_notes_["warm_payload"] = warm_annex_note;
    }
    result.status_ = result.stages_.back().status_;
    result.structure_key_ = warm_is_empty(result.warm_)
                                ? engine_key(engine, this->problem_->declaration())
                                : result.warm_.key();
    this->fill_phase_results(result);

    this->last_result_cache_ = result;
    return result;
}

const SolveResult &BackendProblemBase::last_result() const {
    if (!this->last_result_cache_.has_value()) {
        throw std::logic_error("last_result: no solve() has completed on this instance yet");
    }
    return *this->last_result_cache_;
}

hven::SolveStatus BackendProblemBase::jet_run() {
    if (!this->jet_prototype_.has_value()) {
        throw std::logic_error(
            "jet_run(): no jet job staged on this problem; call set_jet_job(prototype, opts) "
            "before Jet::map runs it");
    }

    std::vector<SolveLatch> problem_latches = latch_solve_problems(this->solve_identities());

    this->jet_initialize();

    SolveResult result;
    try {
        // Clone every engine this call names -- the prototype, and (if
        // staged) the presolve/polish auxiliary engines -- into per-call
        // instances, so N pool workers sharing one prototype/presolve/polish
        // engine across a Jet::map batch never contend on any of their
        // concurrency latches. See ClonedEngine for how each clone is
        // configured. The option copies hold the engine latch mutex, the same
        // mutex change_idle_engine() takes, so an option change cannot land
        // half-copied; it is released before any clone runs.
        SolveOptions opts = *this->jet_solve_options_;

        std::optional<ClonedEngine> main_clone;
        std::optional<ClonedEngine> presolve_clone;
        std::optional<ClonedEngine> polish_clone;
        EngineRef presolve_ref{};
        EngineRef polish_ref{};
        {
            std::lock_guard<std::mutex> lock(solve_latch_mutex());
            main_clone.emplace(*this->jet_prototype_);
            if (opts.presolve_engine != nullptr) {
                presolve_clone.emplace(*opts.presolve_engine);
                presolve_ref = presolve_clone->ref();
                opts.presolve_engine = &presolve_ref;
            }
            if (opts.polish != nullptr) {
                polish_clone.emplace(*opts.polish);
                polish_ref = polish_clone->ref();
                opts.polish = &polish_ref;
            }
        }

        result = this->solve_impl(main_clone->ref(), opts, /*latch_problem=*/false);
    } catch (...) {
        this->jet_release();
        throw;
    }

    this->jet_release();
    return result.status_;
}

AmrLoopOutcome BackendProblemBase::run_adaptive_mesh(EngineRef, Mode, SolveResult &) {
    throw std::logic_error(
        "run_adaptive_mesh: unreachable on a problem type with adaptive_mesh_enabled() == "
        "false");
}

AmrLoopOutcome BackendProblemBase::run_amr_loop(EngineRef engine, Mode mode, SolveResult &r,
                                                hven::SolveStatus mesh_abort_status,
                                                int max_mesh_iters, bool solve_only_first,
                                                bool print_mesh_info, const AmrLoopHooks &hooks) {
    const SolveOptions *opts = this->active_solve_options_;
    const bool do_presolve = opts != nullptr && opts->presolve;
    EngineRef presolve_engine =
        (opts != nullptr && opts->presolve_engine != nullptr) ? *opts->presolve_engine : engine;
    // The payload has already passed solve()'s key check when the loop
    // starts. Unusable (empty, or non-finite anywhere) drops it; usable but
    // carrying a feasibility stage's multipliers into an optimality first
    // stage keeps only its primal, handed to that stage as its starting point
    // below.
    const hven::WarmStart *first_stage_warm = nullptr;
    if (opts != nullptr && opts->warm != nullptr) {
        first_stage_warm = warm_or_null(*opts->warm);
    }
    Eigen::VectorXd first_stage_primal;
    if (first_stage_warm != nullptr && !caller_warm_duals_travel(*opts)) {
        refuse_payload_size_mismatch(first_stage_warm->x().size(), this->initial_primal().size());
        first_stage_primal = first_stage_warm->x();
        first_stage_warm = nullptr;
    }

    // Every engine call re-transcribes first: a mesh update
    // (update_mesh()/update_meshs()) invalidates the current transcription,
    // and prepare_solve() lays it out again for the stage about to run.
    // `seed`, when non-empty, replaces the problem's own current point as
    // this stage's starting point -- the primal-only path above, used by the
    // first stage and no other.
    auto run_one = [&](EngineRef eng, Mode m, const char *role, const hven::WarmStart *warm,
                       const Eigen::VectorXd &seed = Eigen::VectorXd()) -> StageOutput {
        this->prepare_solve();
        StageOutput out =
            this->run_stage(eng, m, seed.size() != 0 ? seed : this->initial_primal(), warm);
        this->accept_stage(out);
        append_stage(r, out, role);
        return out;
    };

    // A main stage stops the loop when its status is kTimeLimit, when its
    // status is at least as severe as mesh_abort_status, or when it was
    // interrupted.
    auto stop_mesh = [mesh_abort_status](const StageOutput &out) {
        return out.report_.status_ == hven::SolveStatus::kTimeLimit ||
               hven::severity(out.report_.status_) >= hven::severity(mesh_abort_status) ||
               interrupted(out.report_);
    };

    if (print_mesh_info) {
        fmt::print(fmt::fg(fmt::color::white), "{0:=^{1}}\n", "", 65);
        fmt::print(fmt::fg(fmt::color::dim_gray), "Beginning");
        fmt::print(": ");
        fmt::print(fmt::fg(fmt::color::royal_blue), "Adaptive Mesh Refinement");
        fmt::print("\n");
    }

    tycho::utils::Timer amr_timer;
    amr_timer.start();

    if (do_presolve) {
        // The presolve stage's output is never read for mesh error estimation
        // (the main stage always runs after it and owns the post-opt info), so
        // this stage's residuals are not inspected. (Which engines may run a
        // presolve stage at all is a separate question, settled by solve()'s
        // refusal matrix: the stage runs Mode::Feasible, so the engine must
        // implement it.)
        const StageOutput presolve_out =
            run_one(presolve_engine, Mode::Feasible, "presolve", first_stage_warm);
        if (interrupted(presolve_out.report_)) {
            take_deciding_stage(r, presolve_out);
            AmrLoopOutcome outcome;
            outcome.status_ = presolve_out.report_.status_;
            return outcome;
        }
        // Mesh iteration 0's main stage inherits the presolve's point through
        // run_one's own accept_stage(), and nothing else: a feasibility
        // stage's multipliers do not seed an optimality stage (top-of-file
        // WARM SEEDING note).
        first_stage_warm = nullptr;
    }

    StageOutput main_out = run_one(engine, mode, "main", first_stage_warm, first_stage_primal);
    hven::SolveStatus status = main_out.report_.status_;
    take_deciding_stage(r, main_out);
    // A failed mesh check changes neither the mesh nor the transcription, so
    // it does not skip the polish stage; only a failed mesh update or
    // re-transcription after a stage without a solution does.
    bool mesh_failed_after_unsolved_stage = false;

    if (stop_mesh(main_out)) {
        if (print_mesh_info) {
            fmt::print(fmt::fg(fmt::color::red), "Mesh Iteration 0 Failed to Solve: Aborting\n");
        }
    } else {
        hooks.init_mesh();
        for (int i = 0; i < max_mesh_iters; i++) {
            const bool stage_solved = status == hven::SolveStatus::kOptimal ||
                                      status == hven::SolveStatus::kAcceptable;
            auto note_mesh_failure = [&](const std::exception &error) {
                r.stages_.back().engine_notes_["mesh_check"] =
                    (stage_solved ? "the mesh check could not integrate the trajectory, so "
                                    "refinement stopped: "
                                  : "the stage ended without a solution, so its trajectory could "
                                    "not be used for the mesh: ") +
                    std::string(error.what());
                if (print_mesh_info) {
                    fmt::print(fmt::fg(fmt::color::red), "Mesh Check Failed: Aborting\n");
                }
            };
            // std::exception is not caught: nanobind's python_error and
            // std::bad_alloc derive from it directly and must propagate.
            auto handle_mesh_error = [&](const std::exception &error) {
                if (stage_solved) {
                    throw;
                }
                note_mesh_failure(error);
            };
            bool converged = false;
            bool mesh_failed = false;
            try {
                converged = hooks.mesh_converged(i);
            } catch (const hven::EvaluationError &error) {
                note_mesh_failure(error);
                mesh_failed = true;
            } catch (const std::logic_error &error) {
                handle_mesh_error(error);
                mesh_failed = true;
            } catch (const std::runtime_error &error) {
                handle_mesh_error(error);
                mesh_failed = true;
            }
            if (mesh_failed) {
                break;
            }
            if (converged) {
                if (print_mesh_info) {
                    hooks.print_iteration(i);
                    fmt::print(fmt::fg(fmt::color::lime_green), "{}\n", hooks.converged_message);
                }
                break;
            } else if (i == max_mesh_iters - 1) {
                if (print_mesh_info) {
                    hooks.print_iteration(i);
                    fmt::print(fmt::fg(fmt::color::red), "{}\n", hooks.not_converged_message);
                }
                break;
            } else {
                try {
                    hooks.update_mesh();
                    this->prepare_solve();
                } catch (const std::logic_error &error) {
                    if (!stage_solved) {
                        mesh_failed_after_unsolved_stage = true;
                    }
                    handle_mesh_error(error);
                    break;
                } catch (const std::runtime_error &error) {
                    if (!stage_solved) {
                        mesh_failed_after_unsolved_stage = true;
                    }
                    handle_mesh_error(error);
                    break;
                }
                if (print_mesh_info) {
                    hooks.print_iteration(i);
                }
            }

            // When false, the presolve stage repeats on every mesh iteration
            // rather than running only before iteration 0. Each repeat hands
            // THIS iteration's main stage its point, through the same
            // write-back the pre-loop presolve uses, and none of its
            // multipliers.
            if (do_presolve && !solve_only_first) {
                const StageOutput presolve_out =
                    run_one(presolve_engine, Mode::Feasible, "presolve", nullptr);
                if (interrupted(presolve_out.report_)) {
                    take_deciding_stage(r, presolve_out);
                    status = presolve_out.report_.status_;
                    break;
                }
            }

            main_out = run_one(engine, mode, "main", nullptr);
            status = main_out.report_.status_;
            take_deciding_stage(r, main_out);

            if (stop_mesh(main_out)) {
                if (print_mesh_info) {
                    fmt::print(fmt::fg(fmt::color::red),
                               "Mesh Iteration {0:} Failed to Solve: Aborting\n", i + 1);
                }
                break;
            }
        }
    }

    if (print_mesh_info) {
        amr_timer.stop();
        double tseconds = double(amr_timer.count<std::chrono::microseconds>()) / 1000000;
        fmt::print("Total Time:");
        if (tseconds > 0.5) {
            fmt::print(fmt::fg(fmt::color::cyan), "{0:>10.4f} s\n", tseconds);
        } else {
            fmt::print(fmt::fg(fmt::color::cyan), "{0:>10.2f} ms\n", tseconds * 1000);
        }

        fmt::print(fmt::fg(fmt::color::dim_gray), "Finished ");
        fmt::print(": ");
        fmt::print(fmt::fg(fmt::color::royal_blue), "Adaptive Mesh Refinement");
        fmt::print("\n");
        fmt::print(fmt::fg(fmt::color::white), "{0:=^{1}}\n", "", 65);
    }

    AmrLoopOutcome outcome;
    outcome.status_ = status;
    outcome.mesh_failed_after_unsolved_stage_ = mesh_failed_after_unsolved_stage;
    return outcome;
}

} // namespace tycho::solvers
