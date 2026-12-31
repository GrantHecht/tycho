///////////////////////////////////////////////////////////////////////////////
// The engine handle layer: EngineRef naming, the SqpSolver/Ipopt
// feasibility-mode refusals, IpoptSolver's absent-build refusal,
// clone_prototype's options-only clone contract, an SQP solve following an
// IPM solve that keeps a fixed variable as an internal row, and two end-to-end
// SQP convergence probes (equality-only, and an active inequality).
///////////////////////////////////////////////////////////////////////////////

#include "tycho/detail/solvers/engines.h"
#include "tycho/detail/solvers_vf/optimization_problem.h"

#include <hven/core/errors.h>
#include <hven/solver/solve_result.h>
#include <hven/warmstart/ipm_polish_extension.h>
#include <hven/warmstart/warm_start.h>

// solver_test_utils.h supplies quiet_ipm(), and along with oc_test_utils.h
// supplies make_brach_phase() for the AMR-through-solve() case below -- it
// needs a real Phase with a real mesh, which a bare VF problem cannot stand in
// for.
#include "solver_test_utils.h"

#include <tycho/vector_functions.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <Eigen/Core>

namespace {

using tycho::solvers::EngineRef;
using tycho::solvers::IpmSolver;
using tycho::solvers::IpoptSolver;
using tycho::solvers::Mode;
using tycho::solvers::OptimizationProblem;
using tycho::solvers::PhaseResult;
using tycho::solvers::SolveOptions;
using tycho::solvers::SolveResult;
using tycho::solvers::SqpSolver;
using tycho::solvers::StageOutput;
using TychoTest::quiet_ipm;

// A well-conditioned equality NLP: min x^2 s.t. x - 1 = 0, optimum x = 1. The
// smallest problem that can be transcribed and solved by a real engine.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_tiny_nlp() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.0));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_objective(GenericFunction<-1, 1>(x * x), (Eigen::VectorXi(1) << 0).finished());
    }
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_equal_con(GenericFunction<-1, -1>(x - 1.0), (Eigen::VectorXi(1) << 0).finished());
    }
    return prob;
}

// A single-variable equality NLP -- exp(x) - 5 = 0, solution x = ln 5 --
// started wherever the caller asks. Two starts are used below, and the
// difference between them is the whole point: from a sane start the problem
// solves, while from x = 1000 the model cannot be evaluated at all (exp
// overflows), so a cold solve ends kNumericalError. Every start declares the
// SAME problem (one variable, one equality row, no bounds), so a payload taken
// on one instance keys identically on another -- which is what lets a test seed
// one instance from another's result.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_exp_nlp(double x_start) {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, x_start));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_equal_con(GenericFunction<-1, -1>(x.exp() - 5.0),
                            (Eigen::VectorXi(1) << 0).finished());
    }
    return prob;
}

// A single-variable equality NLP whose model cannot be evaluated at its start
// point: exp(x) - 5 = 0, started at x = 1000. exp(1000) overflows to +inf in
// double precision, so a solve ends kNumericalError with stop reason
// kNonFiniteStart, with its multipliers dropped and an empty warm-start export.
// Used by the failing-hand-off cases below.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_diverging_nlp() {
    return solve_pipeline_build_exp_nlp(1000.0);
}

// An active-inequality NLP: min x^2 s.t. 2 - x <= 0 (i.e. x >= 2), optimum
// x = 2, objective 4, lambda_i = 4 (grad f + Ji^T lambda_i - z = 0 at a free
// variable: 2x + (-1)*lambda_i = 0 => lambda_i = 2x = 4). Exercises the
// inequality side of the SQP adapter an equality-only probe leaves cold:
// jac_i_, lambda_i, and the cI(x) <= 0 sense.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_inequality_nlp() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.0));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_objective(GenericFunction<-1, 1>(x * x), (Eigen::VectorXi(1) << 0).finished());
    }
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_inequal_con(GenericFunction<-1, -1>(2.0 - x),
                              (Eigen::VectorXi(1) << 0).finished());
    }
    return prob;
}

// Records the first accepted stage's point so a cold polish can start from the
// same point the seeded polish's main stage handed over.
struct SolvePipelineCapturingProblem : OptimizationProblem {
    Eigen::VectorXd first_stage_primal_;

    void accept_stage(const StageOutput &out) override {
        if (first_stage_primal_.size() == 0) {
            first_stage_primal_ = out.primal_;
        }
        OptimizationProblem::accept_stage(out);
    }
};

// The active-inequality NLP above, with its first accepted point recorded.
std::unique_ptr<SolvePipelineCapturingProblem> solve_pipeline_build_capturing_inequality_nlp() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<SolvePipelineCapturingProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.0));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_objective(GenericFunction<-1, 1>(x * x), (Eigen::VectorXi(1) << 0).finished());
    }
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_inequal_con(GenericFunction<-1, -1>(2.0 - x),
                              (Eigen::VectorXi(1) << 0).finished());
    }
    return prob;
}

// A one-sided-bounded NLP: min x^2 s.t. x >= 2 as a genuine variable bound
// (not a fixed lower==upper pin), optimum x = 2, objective 4, bound
// multiplier z = 2x = 4 (stationarity at a free variable's lower bound:
// grad f - z = 0). A one-sided bound with lower < upper is never eliminated by
// the default MakeParameter fixed-variable treatment, so it stays a genuine
// bounded variable with a real bound multiplier. Used by
// CoreOnlyWarmCrossesEngines below, whose source solve carries an active bound
// and a polish extension.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_bounded_nlp() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.0));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_objective(GenericFunction<-1, 1>(x * x), (Eigen::VectorXi(1) << 0).finished());
    }
    prob->add_variable_bound(0, 2.0, std::numeric_limits<double>::infinity());
    return prob;
}

// min (x0 - 2)^2 + (x1 - 3)^2 with x0 PINNED at 1.0 by a fixed
// (lower == upper) native variable bound; optimum x0 = 1, x1 = 3,
// objective 1.
//
// The pin is the point: under the interior-point engine's DEFAULT
// fixed-variable treatment (MakeParameter), a solve eliminates x0 from its own
// reduced program, and a later solve on another engine must still reach the
// declared optimum.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_fixed_variable_nlp() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(2, 0.0));
    {
        auto args = Arguments<2>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob->add_objective(
            GenericFunction<-1, 1>((x0 - 2.0) * (x0 - 2.0) + (x1 - 3.0) * (x1 - 3.0)),
            (Eigen::VectorXi(2) << 0, 1).finished());
    }
    prob->add_variable_bound(0, 1.0, 1.0);
    return prob;
}

// min x^2 with x fixed at 3.0. Solved by the IPM engine with
// fixed_variable_treatment = kMakeConstraint, which keeps x free and adds one
// internal fixing row ("x - 3 = 0"). An SQP solve of the same problem follows,
// reading its own view of the declaration.
std::unique_ptr<OptimizationProblem> solve_pipeline_build_make_constraint_nlp() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.0));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_objective(GenericFunction<-1, 1>(x * x), (Eigen::VectorXi(1) << 0).finished());
    }
    prob->add_variable_bound(0, 3.0, 3.0);
    return prob;
}

// A test-local Phase subclass reaching the protected post-solve multiplier
// state directly (active_eq_lmults_/active_iq_lmults_ are protected on
// ODEPhaseBase), mirroring oc_test_utils.h's BrachSwitchTestPhase pattern.
// Tests use it: PhaseResultIsSnapshotNotView clobbers the state to prove
// fill_phase_results() copied its slices out rather than aliasing back into
// this phase's own mutable state, and the accept_stage cases read the sizes
// back to prove a stage that reported no multipliers left none behind.
struct SolvePipelineProbePhase : ODEPhase<TychoTest::LinearODE> {
    using ODEPhase<TychoTest::LinearODE>::ODEPhase;
    void clobber_eq_lmults_for_test() {
        this->active_eq_lmults_ =
            Eigen::VectorXd::Constant(this->active_eq_lmults_.size(), 12345.0);
    }
    int eq_lmults_size_for_test() const { return int(this->active_eq_lmults_.size()); }
    int iq_lmults_size_for_test() const { return int(this->active_iq_lmults_.size()); }
    bool multipliers_loaded_for_test() const { return this->multipliers_loaded_; }

    // The three solve() hooks the stage sequence runs through, re-exposed so
    // a test can drive one stage by hand and look at what the write-back left
    // behind -- the same shape SolvePipelineHookOcp uses for the OCP type.
    using ODEPhaseBase::accept_stage;
    using ODEPhaseBase::initial_primal;
    using ODEPhaseBase::prepare_solve;
};

// An OptimalControlProblemBase with the solve() hooks re-exposed, so a test
// can hand accept_stage() a StageOutput it built itself -- the deterministic
// stand-in for an engine exit that reports no multipliers at all.
struct SolvePipelineHookOcp : OptimalControlProblemBase {
    using OptimalControlProblemBase::accept_stage;
    using OptimalControlProblemBase::initial_primal;
};

// Builds a SolvePipelineProbePhase with the exact same linear-dynamics
// setup as TychoTest::make_linear_phase() (x0=0, v0=1, t in [0, 1], 2
// defects) -- duplicated rather than reused because make_linear_phase()
// returns the plain ODEPhase<LinearODE> type, not this test-local subclass.
std::shared_ptr<SolvePipelineProbePhase> solve_pipeline_make_probe_phase() {
    constexpr double x0 = 0.0, v0 = 1.0, t0 = 0.0, tf = 1.0;
    constexpr int n_pts = 5;

    std::vector<Eigen::VectorXd> traj;
    traj.reserve(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        double s = static_cast<double>(i) / (n_pts - 1);
        double t = t0 + (tf - t0) * s;
        Eigen::VectorXd pt(3);
        pt[0] = x0 + v0 * (t - t0);
        pt[1] = v0;
        pt[2] = t;
        traj.push_back(pt);
    }

    TychoTest::LinearODE ode;
    auto phase = std::make_shared<SolvePipelineProbePhase>(ode, TranscriptionModes::LGL3, traj,
                                                           /*nsegs=*/2);

    Eigen::VectorXi front_idx = Eigen::VectorXi::LinSpaced(3, 0, 2);
    Eigen::VectorXd front_val(3);
    front_val << x0, v0, t0;
    phase->add_boundary_value(PhaseRegionFlags::Front, front_idx, front_val, ScaleModes::AUTO);

    Eigen::VectorXi back_idx(1);
    back_idx << 2;
    Eigen::VectorXd back_val(1);
    back_val << tf;
    phase->add_boundary_value(PhaseRegionFlags::Back, back_idx, back_val, ScaleModes::AUTO);

    return phase;
}

// Adds one path inequality to a probe phase so the inequality readers have a
// constraint to address.
void solve_pipeline_add_probe_inequality(const std::shared_ptr<SolvePipelineProbePhase> &phase) {
    Eigen::VectorXi idx(1);
    idx << 0;
    auto args = tycho::vf::Arguments<1>();
    auto x = args.coeff<0>();
    phase->add_inequal_con(PhaseRegionFlags::Path,
                           tycho::vf::GenericFunction<-1, -1>(x - 100.0), idx, ScaleModes::AUTO);
}

// Asserts that a multiplier reader refuses with the no-multipliers error and
// names both the last solve and the engine note that explains it.
template <typename Call>
void solve_pipeline_expect_no_multipliers_refusal(Call &&call, const std::string &begin) {
    try {
        call();
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        const std::string what = e.what();
        EXPECT_EQ(what.rfind(begin, 0), 0u) << what;
        EXPECT_NE(what.find("last solve reported no multipliers"), std::string::npos) << what;
        EXPECT_NE(what.find("result.stages[-1].engine_notes[\"multipliers\"]"),
                  std::string::npos)
            << what;
    }
}

// A shared flag the iteration callback arms once the main solve converges, so
// the dynamics evaluate normally during the solve and fail only in the mesh
// check that follows it.
struct SolvePipelineMeshCheckFlag {
    // 0: evaluate; 1: hven::EvaluationError; 2: std::invalid_argument.
    std::atomic<int> throw_mode{0};
    std::atomic<int> converged_iterations{0};
    // When true, accepting a stage arms throw_mode with accept_throw_mode.
    std::atomic<bool> arm_on_accept{false};
    std::atomic<int> accept_throw_mode{0};
    // 0: update normally; 1: hven::EvaluationError; 2: std::runtime_error.
    std::atomic<int> update_throw_mode{0};
    std::atomic<bool> rough_after_update{false};
    // When true, the update arms the re-transcription prepare_solve() runs
    // next to throw std::invalid_argument.
    std::atomic<bool> arm_retranscription_throw{false};
    std::atomic<bool> retranscription_throw_armed{false};
    // When true, update_mesh() sets throw_in_constraint.
    std::atomic<bool> arm_constraint_throw{false};
    std::atomic<bool> throw_in_constraint{false};
};

// An error type derived directly from std::exception, outside the hierarchy
// the mesh loop catches, so it leaves solve().
struct SolvePipelineMeshCheckUncaughtError : std::exception {
    const char *what() const noexcept override { return "mesh check uncaught error"; }
};

struct SolvePipelineMeshCheckODE
    : tycho::oc::StaticODE<SolvePipelineMeshCheckODE, 2, 0, 0,
                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                           tycho::vf::DenseDerivativeMode::FDiffFwd> {
    std::shared_ptr<SolvePipelineMeshCheckFlag> flag_;

    // The phase's transcription functions construct their ODE member first and
    // assign the caller's afterwards.
    SolvePipelineMeshCheckODE()
        : SolvePipelineMeshCheckODE(std::make_shared<SolvePipelineMeshCheckFlag>()) {}

    explicit SolvePipelineMeshCheckODE(std::shared_ptr<SolvePipelineMeshCheckFlag> flag)
        : flag_(flag) {
        this->set_ode_size(2, 0, 0);
    }

    template <class InType, class OutType>
    inline void compute_impl(tycho::vf::CVecRef<InType> x,
                             tycho::vf::CVecRef<OutType> fx_) const {
        const int mode = flag_->throw_mode.load();
        if (mode == 1) {
            throw hven::EvaluationError("mesh check dynamics unavailable");
        }
        if (mode == 2) {
            throw std::invalid_argument("mesh check dynamics invalid argument");
        }
        if (mode == 3) {
            throw SolvePipelineMeshCheckUncaughtError();
        }
        auto &fx = fx_.const_cast_derived();
        fx[0] = x[1];
        fx[1] = typename InType::Scalar(0.0);
    }
};

// A brachistochrone phase with automatic scaling, adaptive mesh refinement and
// a static-parameter constraint, so a shrink of the static parameters makes the
// next transcription fail in check_functions().
std::shared_ptr<ODEPhase<TychoTest::BrachODE>> solve_pipeline_make_static_param_brach_phase() {
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_adaptive_mesh(true);
    phase->set_mesh_tol(1e-7);
    phase->set_max_mesh_iters(2);
    phase->set_auto_scaling(true);

    Eigen::VectorXd params(2);
    params << 0.0, 2.0;
    phase->set_static_params(params);
    phase->add_boundary_value(PhaseRegionFlags::StaticParams, 0, 0.0, ScaleModes::AUTO);
    phase->add_upper_var_bound(PhaseRegionFlags::StaticParams, 1, 2.0);

    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto args = Arguments<2>();
    auto theta = args.coeff<0>();
    auto param = args.coeff<1>();
    Eigen::VectorXi xtu_idx(1);
    xtu_idx << 4;
    Eigen::VectorXi sp_idx(1);
    sp_idx << 1;
    phase->add_inequal_con(PhaseRegionFlags::Front, GenericFunction<-1, -1>(theta - param),
                           xtu_idx, Eigen::VectorXi(), sp_idx, ScaleModes::AUTO);
    return phase;
}

struct SolvePipelineMeshCheckPhase : ODEPhase<SolvePipelineMeshCheckODE> {
    using ODEPhase<SolvePipelineMeshCheckODE>::ODEPhase;

    std::shared_ptr<SolvePipelineMeshCheckFlag> arming_flag_;

    void accept_stage(const StageOutput &out) override {
        ODEPhase<SolvePipelineMeshCheckODE>::accept_stage(out);
        if (arming_flag_ && arming_flag_->arm_on_accept.load()) {
            arming_flag_->throw_mode.store(arming_flag_->accept_throw_mode.load());
        }
    }

    bool check_mesh() override {
        try {
            return ODEPhase<SolvePipelineMeshCheckODE>::check_mesh();
        } catch (...) {
            if (arming_flag_) {
                arming_flag_->throw_mode.store(0);
            }
            throw;
        }
    }

    void prepare_solve() override {
        if (arming_flag_ && arming_flag_->retranscription_throw_armed.exchange(false)) {
            throw std::invalid_argument("re-transcription after mesh update failed");
        }
        ODEPhase<SolvePipelineMeshCheckODE>::prepare_solve();
    }

    void update_mesh() override {
        if (arming_flag_) {
            const int mode = arming_flag_->update_throw_mode.load();
            if (mode == 1) {
                throw hven::EvaluationError("mesh update dynamics unavailable");
            }
            if (mode == 2) {
                throw std::runtime_error("mesh update failed");
            }
        }
        ODEPhase<SolvePipelineMeshCheckODE>::update_mesh();
        if (arming_flag_ && arming_flag_->arm_retranscription_throw.load()) {
            arming_flag_->retranscription_throw_armed.store(true);
        }
        if (arming_flag_ && arming_flag_->arm_constraint_throw.load()) {
            arming_flag_->throw_in_constraint.store(true);
        }
        if (arming_flag_ && arming_flag_->rough_after_update.load()) {
            for (auto &pt : this->active_traj_) {
                const double t = pt[2];
                pt[0] = t * t;
                pt[1] = 1.0;
            }
            this->reset_transcription();
            this->invalidate_post_opt_info();
        }
    }
};

std::shared_ptr<SolvePipelineMeshCheckPhase>
solve_pipeline_make_mesh_check_phase(std::shared_ptr<SolvePipelineMeshCheckFlag> flag,
                                     bool rough_start = false) {
    constexpr double x0 = 0.0, v0 = 1.0, t0 = 0.0, tf = 1.0;
    constexpr int n_pts = 5;

    std::vector<Eigen::VectorXd> traj;
    traj.reserve(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        double s = static_cast<double>(i) / (n_pts - 1);
        double t = t0 + (tf - t0) * s;
        Eigen::VectorXd pt(3);
        pt[0] = rough_start ? t * t : x0 + v0 * (t - t0);
        pt[1] = v0;
        pt[2] = t;
        traj.push_back(pt);
    }

    SolvePipelineMeshCheckODE ode(flag);
    auto phase = std::make_shared<SolvePipelineMeshCheckPhase>(
        ode, TranscriptionModes::LGL3, traj, 2);
    phase->arming_flag_ = flag;

    Eigen::VectorXi front_idx = Eigen::VectorXi::LinSpaced(3, 0, 2);
    Eigen::VectorXd front_val(3);
    front_val << x0, v0, t0;
    phase->add_boundary_value(PhaseRegionFlags::Front, front_idx, front_val, ScaleModes::AUTO);

    Eigen::VectorXi back_idx(1);
    back_idx << 2;
    Eigen::VectorXd back_val(1);
    back_val << tf;
    phase->add_boundary_value(PhaseRegionFlags::Back, back_idx, back_val, ScaleModes::AUTO);
    phase->add_delta_time_objective(1.0, ScaleModes::AUTO);

    phase->print_mesh_info_ = false;
    phase->set_adaptive_mesh(true);
    phase->set_mesh_error_estimator(MeshErrorEstimators::INTEGRATOR);
    phase->set_mesh_tol(1e-3);
    phase->set_max_mesh_iters(2);
    return phase;
}

void solve_pipeline_arm_mesh_check_throw(IpmSolver &ipm,
                                         const std::shared_ptr<SolvePipelineMeshCheckFlag> &flag,
                                         int mode) {
    ipm.engine().set_iteration_callback(
        [flag, mode](const hven::IterationEvent &event) {
            if (event.stationarity <= 1e-6 && event.feasibility <= 1e-6 &&
                event.complementarity <= 1e-6) {
                flag->converged_iterations.fetch_add(1);
                flag->throw_mode.store(mode);
            }
            return hven::CallbackAction::kContinue;
        });
}

void solve_pipeline_load_rough_brach_guess(
    const std::shared_ptr<tycho::oc::ODEPhaseBase> &phase) {
    constexpr int n_pts = 50;
    constexpr int n_defects = 8;
    std::vector<Eigen::VectorXd> traj;
    traj.reserve(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        double s = static_cast<double>(i) / (n_pts - 1);
        Eigen::VectorXd pt(5);
        pt << 0.0, 10.0, 0.0, s, 0.0;
        traj.push_back(pt);
    }
    phase->set_traj(traj, n_defects);
}

} // namespace

TEST(SolvePipeline, EngineRefNamesAllThree) {
    IpmSolver ipm;
    SqpSolver sqp;
    // name() is static on both handle classes and never dereferences the
    // pointer, so a null IpoptSolver* names the engine correctly even in a
    // build without Ipopt support (where a live instance cannot exist).
    IpoptSolver *no_ipopt_instance = nullptr;

    EngineRef ipm_ref = &ipm;
    EngineRef sqp_ref = &sqp;
    EngineRef ipopt_ref = no_ipopt_instance;

    EXPECT_STREQ(tycho::solvers::engine_name(ipm_ref), "IpmSolver");
    EXPECT_STREQ(tycho::solvers::engine_name(sqp_ref), "SqpSolver");
    EXPECT_STREQ(tycho::solvers::engine_name(ipopt_ref), "Ipopt");
}

TEST(SolvePipeline, IpoptHandleRefusesWhenAbsent) {
    if (tycho::solvers::ipopt_backend::available()) {
        GTEST_SKIP() << "built with Ipopt support";
    }
    EXPECT_THROW(IpoptSolver(), std::runtime_error);
}

TEST(SolvePipeline, SqpFeasibleRefusesByName) {
    SqpSolver sqp;
    EngineRef ref = &sqp;
    // The refusal is checked before the problem or its starting point is
    // touched, so an empty x0 is fine here.
    auto prob = solve_pipeline_build_tiny_nlp();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);
    Eigen::VectorXd no_x0;

    try {
        tycho::solvers::run_engine_stage(ref, Mode::Feasible, *prob->problem_, no_x0, nullptr);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        EXPECT_STREQ(e.what(),
                     "the SQP engine has no feasibility-only mode; use the interior-point "
                     "engine for mode=Feasible");
    }
}

TEST(SolvePipeline, PrototypeCloneCopiesOptionsNotState) {
    IpmSolver original;
    original.options().common.max_iterations = 777;
    std::atomic<int> prototype_callbacks{0};
    original.engine().set_iteration_callback(
        [&prototype_callbacks](const hven::IterationEvent &) {
            prototype_callbacks.fetch_add(1);
            return hven::CallbackAction::kContinue;
        });

    IpmSolver clone = tycho::solvers::clone_prototype(original);
    EXPECT_EQ(clone.options().common.max_iterations, 777);
    auto prob = solve_pipeline_build_tiny_nlp();
    quiet_ipm(clone);
    clone.options().common.threads = 1;
    SolveResult result = prob->solve(&clone);
    ASSERT_GT(result.iterations(), 0);
    EXPECT_EQ(prototype_callbacks.load(), 0);
}

TEST(SolvePipeline, IpoptFeasibleRefusesByName) {
    if (!tycho::solvers::ipopt_backend::available()) {
        GTEST_SKIP() << "not built with Ipopt support";
    }
    IpoptSolver ipopt;
    EngineRef ref = &ipopt;
    // Same shape as SqpFeasibleRefusesByName: the refusal is checked before the
    // problem or its starting point is touched.
    auto prob = solve_pipeline_build_tiny_nlp();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);
    Eigen::VectorXd no_x0;

    try {
        tycho::solvers::run_engine_stage(ref, Mode::Feasible, *prob->problem_, no_x0, nullptr);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        EXPECT_STREQ(e.what(),
                     "the Ipopt backend has no feasibility-only mode; use the interior-point "
                     "engine for mode=Feasible");
    }
}

TEST(SolvePipeline, AnSqpSolveFollowsAMakeConstraintSolve) {
    auto prob = solve_pipeline_build_make_constraint_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().fixed_variable_treatment = hven::IpmFixedVariableTreatment::kMakeConstraint;
    prob->solve(&ipm);
    ASSERT_TRUE(prob->problem_);

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef ref = &sqp;
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 3.0);
    const StageOutput out =
        tycho::solvers::run_engine_stage(ref, Mode::Optimal, *prob->problem_, x0, nullptr);

    EXPECT_EQ(out.report_.status_, hven::SolveStatus::kOptimal);
    ASSERT_EQ(out.primal_.size(), 1);
    EXPECT_NEAR(out.primal_[0], 3.0, 1e-6);
    EXPECT_NEAR(out.report_.objective_, 9.0, 1e-6);
}

TEST(SolvePipeline, SqpOptimalEqualityConverges) {
    auto prob = solve_pipeline_build_tiny_nlp();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef ref = &sqp;
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 0.0);

    const StageOutput out =
        tycho::solvers::run_engine_stage(ref, Mode::Optimal, *prob->problem_, x0, nullptr);

    EXPECT_EQ(out.report_.status_, hven::SolveStatus::kOptimal);
    ASSERT_EQ(out.primal_.size(), 1);
    EXPECT_NEAR(out.primal_[0], 1.0, 1e-6);
    EXPECT_NEAR(out.report_.objective_, 1.0, 1e-6);
    // Stationarity at x=1: grad f + Je^T lambda_e - z = 0, z = 0 (no active
    // bound) => 2*1 + 1*lambda_e = 0 => lambda_e = -2.
    ASSERT_EQ(out.eq_lmults_.size(), 1);
    EXPECT_NEAR(out.eq_lmults_[0], -2.0, 1e-4);
    EXPECT_EQ(out.report_.engine_name_, "SqpSolver");
}

TEST(SolvePipeline, SqpOptimalActiveInequalityConverges) {
    auto prob = solve_pipeline_build_inequality_nlp();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef ref = &sqp;
    // Deliberately infeasible start (2 - 0 = 2 > 0): exercises the solver's
    // own path to the boundary, not just a feasible-start confirmation.
    const Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, 0.0);

    const StageOutput out =
        tycho::solvers::run_engine_stage(ref, Mode::Optimal, *prob->problem_, x0, nullptr);

    EXPECT_EQ(out.report_.status_, hven::SolveStatus::kOptimal);
    ASSERT_EQ(out.primal_.size(), 1);
    EXPECT_NEAR(out.primal_[0], 2.0, 1e-4);
    EXPECT_NEAR(out.report_.objective_, 4.0, 1e-3);
    // Stationarity at x=2: grad f + Ji^T lambda_i - z = 0, z = 0 (no variable
    // bound) => 2*2 + (-1)*lambda_i = 0 => lambda_i = 4, and lambda_i >= 0
    // (feasible sign) confirms the active side.
    ASSERT_EQ(out.iq_lmults_.size(), 1);
    EXPECT_NEAR(out.iq_lmults_[0], 4.0, 1e-3);
    EXPECT_GE(out.iq_lmults_[0], 0.0);
}

///////////////////////////////////////////////////////////////////////////////
// The staged solve() pipeline on BackendProblemBase: the refusal matrix,
// presolve/main/polish stage sequencing, the warm-start stamp pre-check, the
// per-engine concurrency latch, and last_result() caching. Exercised against
// the VF problem (OptimizationProblem); Phase/OCP hooks are covered later in
// this file.
///////////////////////////////////////////////////////////////////////////////

TEST(SolvePipeline, RefusalMatrixNamesBothParts) {
    auto prob = solve_pipeline_build_tiny_nlp();
    IpmSolver main_engine;
    quiet_ipm(main_engine);
    main_engine.options().common.threads = 1;
    IpmSolver polish_engine;
    quiet_ipm(polish_engine);
    polish_engine.options().common.threads = 1;
    EngineRef main_ref = &main_engine;
    EngineRef polish_ref = &polish_engine;

    // Row 1: polish= paired with mode=Feasible.
    {
        SolveOptions opts;
        opts.mode = Mode::Feasible;
        opts.polish = &polish_ref;
        try {
            prob->solve(main_ref, opts);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_STREQ(e.what(),
                         "polish= is an optimality refinement; it cannot follow mode=Feasible");
        }
    }
    // Row 2a: presolve=true paired with mode=Feasible.
    {
        SolveOptions opts;
        opts.mode = Mode::Feasible;
        opts.presolve = true;
        try {
            prob->solve(main_ref, opts);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_STREQ(e.what(),
                         "presolve= runs a feasibility stage; mode=Feasible already is one");
        }
    }
    // Row 2b: presolve_engine= (without presolve=true) paired with
    // mode=Feasible -- the same refusal, not the "implies presolve" path.
    {
        SolveOptions opts;
        opts.mode = Mode::Feasible;
        opts.presolve_engine = &polish_ref;
        try {
            prob->solve(main_ref, opts);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_STREQ(e.what(),
                         "presolve= runs a feasibility stage; mode=Feasible already is one");
        }
    }
}

TEST(SolvePipeline, StagesRunInOrderAndAllReport) {
    auto prob = solve_pipeline_build_tiny_nlp();
    IpmSolver main_engine;
    quiet_ipm(main_engine);
    main_engine.options().common.threads = 1;
    IpmSolver polish_engine;
    quiet_ipm(polish_engine);
    polish_engine.options().common.threads = 1;
    EngineRef main_ref = &main_engine;
    EngineRef polish_ref = &polish_engine;

    SolveOptions opts;
    opts.mode = Mode::Optimal;
    opts.presolve = true;
    opts.polish = &polish_ref;

    SolveResult result = prob->solve(main_ref, opts);

    ASSERT_EQ(result.stages_.size(), 3u);
    EXPECT_EQ(result.stages_[0].role_, "presolve");
    EXPECT_EQ(result.stages_[1].role_, "main");
    EXPECT_EQ(result.stages_[2].role_, "polish");
    EXPECT_TRUE(result.converged());
    EXPECT_NEAR(prob->active_variables_[0], 1.0, 1e-6);
}

// A main stage that cannot evaluate its start point must not crash the hand-off
// to a polish stage. The stage reports kNumericalError with stop reason
// kNonFiniteStart, its multipliers and warm-start export are dropped, and it
// carries the note saying so. The polish stage then runs cold from the point
// the problem holds and records in its own annex that the predecessor's export
// was empty.
TEST(SolvePipeline, DivergingMainStageDoesNotThrowOnPolishHandoff) {
    // The failing main stage really does drop its multipliers and export, and
    // says why, so the polish stage's cold-run note below is about something
    // that existed to hand over.
    {
        auto guard_prob = solve_pipeline_build_diverging_nlp();
        IpmSolver guard_ipm;
        quiet_ipm(guard_ipm);
        guard_ipm.options().common.threads = 1;
        SolveResult guard = guard_prob->solve(guard_ipm);
        ASSERT_EQ(guard.stages_.back().status_, hven::SolveStatus::kNumericalError);
        ASSERT_EQ(guard.stages_.back().stop_reason_, hven::StopReason::kNonFiniteStart);
        ASSERT_TRUE(guard.warm_.empty());
        ASSERT_EQ(guard.eq_lmults_.size(), 0);
        ASSERT_EQ(guard.iq_lmults_.size(), 0);
        ASSERT_EQ(guard.bound_lmults_.size(), 0);
        EXPECT_NE(guard.stages_.back().engine_notes_.find("multipliers"),
                  guard.stages_.back().engine_notes_.end());
    }

    auto prob = solve_pipeline_build_diverging_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    IpmSolver polish_ipm;
    quiet_ipm(polish_ipm);
    polish_ipm.options().common.threads = 1;
    EngineRef ref = &ipm;
    EngineRef polish_ref = &polish_ipm;

    SolveOptions opts;
    opts.mode = Mode::Optimal;
    opts.polish = &polish_ref;

    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(ref, opts));

    ASSERT_EQ(result.stages_.size(), 2u);
    EXPECT_EQ(result.stages_[0].role_, "main");
    EXPECT_EQ(result.stages_[0].status_, hven::SolveStatus::kNumericalError);
    EXPECT_EQ(result.stages_[0].stop_reason_, hven::StopReason::kNonFiniteStart);
    EXPECT_NE(result.stages_[0].engine_notes_.find("multipliers"),
              result.stages_[0].engine_notes_.end());
    EXPECT_EQ(result.stages_[1].role_, "polish");
    EXPECT_FALSE(result.converged());

    const auto &notes = result.stages_[1].engine_notes_;
    const auto note = notes.find("warm_handoff");
    ASSERT_NE(note, notes.end());
    EXPECT_NE(note->second.find("empty"), std::string::npos);
    EXPECT_EQ(note->second.find("non-finite"), std::string::npos);
}

// The presolve hand-off's own half of the same contract: a presolve stage that
// ends kNumericalError is a value in that stage's report, and the main stage
// after it still runs.
TEST(SolvePipeline, DivergingPresolveDoesNotThrowOnMainStageHandoff) {
    auto prob = solve_pipeline_build_diverging_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;

    SolveOptions opts;
    opts.mode = Mode::Optimal;
    opts.presolve = true;

    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(ref, opts));

    ASSERT_EQ(result.stages_.size(), 2u);
    EXPECT_EQ(result.stages_[0].role_, "presolve");
    EXPECT_EQ(result.stages_[0].status_, hven::SolveStatus::kNumericalError);
    EXPECT_EQ(result.stages_[1].role_, "main");
    EXPECT_FALSE(result.converged());
}

TEST(SolvePipeline, NonConvergenceIsAValueNotAThrow) {
    // The active-inequality fixture: an interior-point method needs several
    // barrier-continuation iterations to drive complementarity down even on
    // a tiny problem, so capping at one iteration reliably leaves it short.
    auto prob = solve_pipeline_build_inequality_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;
    EngineRef ref = &ipm;

    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(ref));
    EXPECT_EQ(result.status_, hven::SolveStatus::kIterationLimit);
    ASSERT_FALSE(result.stages_.empty());
    EXPECT_FALSE(result.converged());
}

TEST(SolvePipeline, WarmStampMismatchRefusesNamingBothKeys) {
    // prob A: one variable, one equality row.
    auto prob_a = solve_pipeline_build_tiny_nlp();
    IpmSolver engine_a;
    quiet_ipm(engine_a);
    engine_a.options().common.threads = 1;
    EngineRef ref_a = &engine_a;
    SolveResult result_a = prob_a->solve(ref_a);
    ASSERT_TRUE(result_a.converged());

    // prob B: one variable, one INEQUALITY row -- a differently-shaped
    // declaration, so its DeclarationKey differs from prob A's.
    auto prob_b = solve_pipeline_build_inequality_nlp();
    IpmSolver engine_b;
    quiet_ipm(engine_b);
    engine_b.options().common.threads = 1;
    EngineRef ref_b = &engine_b;

    SolveOptions opts;
    opts.warm = &result_a.warm_;

    try {
        prob_b->solve(ref_b, opts);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("does not match"), std::string::npos);
        // Names both keys: two distinct "digest=" occurrences.
        const std::size_t first = what.find("digest=");
        ASSERT_NE(first, std::string::npos);
        const std::size_t second = what.find("digest=", first + 1);
        EXPECT_NE(second, std::string::npos);
    }
}

TEST(SolvePipeline, WarmSeededSolveMatchesStagedEngineRun) {
    // Source run: an ordinary solve, whose exported warm currency seeds the
    // comparison below.
    auto prob_source = solve_pipeline_build_tiny_nlp();
    IpmSolver source_engine;
    quiet_ipm(source_engine);
    source_engine.options().common.threads = 1;
    EngineRef source_ref = &source_engine;
    SolveResult source_result = prob_source->solve(source_ref);
    ASSERT_TRUE(source_result.converged());

    // Pipeline path: a fresh problem/engine pair, warm-seeded through
    // solve()'s opts.warm.
    auto prob_pipeline = solve_pipeline_build_tiny_nlp();
    prob_pipeline->transcribe();
    IpmSolver pipeline_engine;
    quiet_ipm(pipeline_engine);
    pipeline_engine.options().common.threads = 1;
    EngineRef pipeline_ref = &pipeline_engine;
    SolveOptions opts;
    opts.warm = &source_result.warm_;
    SolveResult pipeline_result = prob_pipeline->solve(pipeline_ref, opts);

    // Manual path: a fresh problem/engine pair driven directly through
    // run_engine_stage -- the same call the pipeline makes internally.
    auto prob_manual = solve_pipeline_build_tiny_nlp();
    prob_manual->transcribe();
    ASSERT_TRUE(prob_manual->problem_);
    IpmSolver manual_engine;
    quiet_ipm(manual_engine);
    manual_engine.options().common.threads = 1;
    const StageOutput manual_out =
        tycho::solvers::run_engine_stage(&manual_engine, Mode::Optimal, *prob_manual->problem_,
                                         prob_manual->active_variables_, &source_result.warm_);

    ASSERT_EQ(pipeline_result.stages_.size(), 1u);
    EXPECT_EQ(pipeline_result.status_, manual_out.report_.status_);
    EXPECT_NEAR(pipeline_result.stages_.back().objective_, manual_out.report_.objective_, 1e-12);
    ASSERT_EQ(prob_pipeline->active_variables_.size(), manual_out.primal_.size());
    for (int i = 0; i < manual_out.primal_.size(); ++i) {
        EXPECT_NEAR(prob_pipeline->active_variables_[i], manual_out.primal_[i], 1e-12);
    }
}

TEST(SolvePipeline, ConcurrentEngineUseRefuses) {
    // A reentrant solve() call on the SAME engine, made from inside the
    // outer call's own accept_stage() hook -- deterministic and
    // single-threaded, unlike a real concurrent-thread race, but it exercises
    // exactly what the latch defends against: the same engine identity
    // inside two overlapping solve() calls at once (the outer call's
    // latches are still held; it has not returned yet).
    class ReentrantProblem : public OptimizationProblem {
      public:
        EngineRef *reentry_engine_ = nullptr;

      protected:
        void accept_stage(const StageOutput &out) override {
            OptimizationProblem::accept_stage(out);
            if (this->reentry_engine_ != nullptr) {
                EngineRef *saved = this->reentry_engine_;
                this->reentry_engine_ = nullptr;
                EXPECT_THROW(this->solve(*saved), std::invalid_argument);
            }
        }
    };

    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;

    ReentrantProblem prob;
    prob.set_vars(Eigen::VectorXd::Constant(1, 0.0));
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob.add_objective(GenericFunction<-1, 1>(x * x), (Eigen::VectorXi(1) << 0).finished());
        prob.add_equal_con(GenericFunction<-1, -1>(x - 1.0), (Eigen::VectorXi(1) << 0).finished());
    }

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;
    prob.reentry_engine_ = &ref;

    SolveResult result = prob.solve(ref);
    EXPECT_TRUE(result.converged());
}

TEST(SolvePipeline, SamePhaseSolveFromIterationCallbackRefuses) {
    const std::string expected =
        "this phase or problem is already being solved, in another thread or from a callback of "
        "its own solve; use a copy for each thread";
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_num_partitions(1);
    IpmSolver outer;
    quiet_ipm(outer);
    outer.options().common.threads = 1;
    IpmSolver inner;
    quiet_ipm(inner);
    inner.options().common.threads = 1;

    bool attempted = false;
    std::string message;
    outer.engine().set_iteration_callback([&](const hven::IterationEvent &) {
        if (!attempted) {
            attempted = true;
            try {
                (void)phase->solve(inner);
            } catch (const std::invalid_argument &e) {
                message = e.what();
            } catch (...) {
                message = "wrong exception type";
            }
        }
        return hven::CallbackAction::kContinue;
    });

    SolveResult result = phase->solve(outer);
    EXPECT_TRUE(attempted);
    EXPECT_EQ(message, expected);
    EXPECT_TRUE(result.converged());

    SolveResult again = phase->solve(inner);
    EXPECT_TRUE(again.converged());
}

TEST(SolvePipeline, JetRunFromOwnIterationCallbackRefusesWithoutTouchingProblem) {
    const std::string expected =
        "this phase or problem is already being solved, in another thread or from a callback of "
        "its own solve; use a copy for each thread";
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_num_partitions(1);
    IpmSolver outer;
    quiet_ipm(outer);
    outer.options().common.threads = 1;
    IpmSolver prototype;
    quiet_ipm(prototype);
    prototype.options().common.threads = 1;
    phase->set_jet_job(prototype, SolveOptions{});

    bool attempted = false;
    bool problem_untouched = false;
    std::string message;
    outer.engine().set_iteration_callback([&](const hven::IterationEvent &) {
        if (!attempted) {
            attempted = true;
            auto before = phase->problem_;
            try {
                (void)phase->jet_run();
            } catch (const std::invalid_argument &e) {
                message = e.what();
            } catch (...) {
                message = "wrong exception type";
            }
            problem_untouched = (phase->problem_ == before);
        }
        return hven::CallbackAction::kContinue;
    });

    SolveResult result = phase->solve(outer);
    EXPECT_TRUE(attempted);
    EXPECT_EQ(message, expected);
    EXPECT_TRUE(problem_untouched);
    EXPECT_TRUE(result.converged());
}

TEST(SolvePipeline, SamePhaseSolveInAnotherThreadRefuses) {
    const std::string expected =
        "this phase or problem is already being solved, in another thread or from a callback of "
        "its own solve; use a copy for each thread";
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_num_partitions(1);
    IpmSolver outer;
    quiet_ipm(outer);
    outer.options().common.threads = 1;
    IpmSolver other;
    quiet_ipm(other);
    other.options().common.threads = 1;

    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool in_callback = false;
    bool release = false;
    outer.engine().set_iteration_callback([&](const hven::IterationEvent &) {
        std::unique_lock<std::mutex> lock(gate_mutex);
        in_callback = true;
        gate_cv.notify_all();
        gate_cv.wait(lock, [&] { return release; });
        return hven::CallbackAction::kContinue;
    });

    SolveResult result;
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            result = phase->solve(outer);
        } catch (...) {
            error = std::current_exception();
        }
    });

    bool reached = false;
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        reached = gate_cv.wait_for(lock, std::chrono::seconds(30), [&] { return in_callback; });
    }
    std::string message;
    if (reached) {
        try {
            (void)phase->solve(other);
            message = "no exception";
        } catch (const std::invalid_argument &e) {
            message = e.what();
        } catch (...) {
            message = "wrong exception type";
        }
    }
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release = true;
    }
    gate_cv.notify_all();
    worker.join();

    EXPECT_TRUE(reached);
    EXPECT_TRUE(error == nullptr);
    EXPECT_EQ(message, expected);
    if (!error) {
        EXPECT_TRUE(result.converged());
    }

    SolveResult again = phase->solve(other);
    EXPECT_TRUE(again.converged());
}

TEST(SolvePipeline, ProblemLatchRefusesPhaseHeldByOptimalControlProblem) {
    const std::string expected =
        "this phase or problem is already being solved, in another thread or from a callback of "
        "its own solve; use a copy for each thread";
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_num_partitions(1);
    OptimalControlProblemBase ocp;
    ocp.add_phase(phase);
    ocp.print_mesh_info_ = false;
    IpmSolver outer;
    quiet_ipm(outer);
    outer.options().common.threads = 1;
    IpmSolver inner;
    quiet_ipm(inner);
    inner.options().common.threads = 1;

    bool attempted = false;
    std::string message;
    outer.engine().set_iteration_callback([&](const hven::IterationEvent &) {
        if (!attempted) {
            attempted = true;
            try {
                (void)phase->solve(inner);
            } catch (const std::invalid_argument &e) {
                message = e.what();
            } catch (...) {
                message = "wrong exception type";
            }
        }
        return hven::CallbackAction::kContinue;
    });

    SolveResult ocp_result = ocp.solve(outer);
    EXPECT_TRUE(attempted);
    EXPECT_EQ(message, expected);
    EXPECT_TRUE(ocp_result.converged());

    SolveResult phase_result = phase->solve(inner);
    EXPECT_TRUE(phase_result.converged());
}

TEST(SolvePipeline, ProblemLatchRefusesProblemHoldingPhaseAndReleasesItsOwnLatch) {
    const std::string expected =
        "this phase or problem is already being solved, in another thread or from a callback of "
        "its own solve; use a copy for each thread";
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_num_partitions(1);
    OptimalControlProblemBase ocp;
    ocp.add_phase(phase);
    ocp.print_mesh_info_ = false;
    IpmSolver outer;
    quiet_ipm(outer);
    outer.options().common.threads = 1;
    IpmSolver inner;
    quiet_ipm(inner);
    inner.options().common.threads = 1;

    bool attempted = false;
    std::string message;
    outer.engine().set_iteration_callback([&](const hven::IterationEvent &) {
        if (!attempted) {
            attempted = true;
            try {
                (void)ocp.solve(inner);
            } catch (const std::invalid_argument &e) {
                message = e.what();
            } catch (...) {
                message = "wrong exception type";
            }
        }
        return hven::CallbackAction::kContinue;
    });

    SolveResult phase_result = phase->solve(outer);
    EXPECT_TRUE(attempted);
    EXPECT_EQ(message, expected);
    EXPECT_TRUE(phase_result.converged());

    SolveResult ocp_result = ocp.solve(inner);
    EXPECT_TRUE(ocp_result.converged());
}

TEST(SolvePipeline, DifferentPhasesSolveConcurrently) {
    auto phase_a = TychoTest::make_brach_phase(50, 8);
    auto phase_b = TychoTest::make_brach_phase(50, 8);
    phase_a->print_mesh_info_ = false;
    phase_b->print_mesh_info_ = false;
    phase_a->set_num_partitions(1);
    phase_b->set_num_partitions(1);
    IpmSolver engine_a;
    quiet_ipm(engine_a);
    engine_a.options().common.threads = 1;
    IpmSolver engine_b;
    quiet_ipm(engine_b);
    engine_b.options().common.threads = 1;

    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool in_callback = false;
    bool release = false;
    engine_a.engine().set_iteration_callback([&](const hven::IterationEvent &) {
        std::unique_lock<std::mutex> lock(gate_mutex);
        in_callback = true;
        gate_cv.notify_all();
        gate_cv.wait(lock, [&] { return release; });
        return hven::CallbackAction::kContinue;
    });

    SolveResult result_a;
    SolveResult result_b;
    std::exception_ptr error_a;
    std::thread worker([&] {
        try {
            result_a = phase_a->solve(engine_a);
        } catch (...) {
            error_a = std::current_exception();
        }
    });

    bool reached = false;
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        reached = gate_cv.wait_for(lock, std::chrono::seconds(30), [&] { return in_callback; });
    }
    std::string error_b;
    if (reached) {
        try {
            result_b = phase_b->solve(engine_b);
        } catch (const std::exception &e) {
            error_b = e.what();
        } catch (...) {
            error_b = "wrong exception type";
        }
    }
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release = true;
    }
    gate_cv.notify_all();
    worker.join();

    EXPECT_TRUE(reached);
    EXPECT_TRUE(error_a == nullptr);
    EXPECT_TRUE(error_b.empty()) << error_b;
    if (!error_a) {
        EXPECT_TRUE(result_a.converged());
    }
    if (error_b.empty()) {
        EXPECT_TRUE(result_b.converged());
    }
}

TEST(SolvePipeline, LastResultCachesTheReturn) {
    auto prob = solve_pipeline_build_tiny_nlp();
    EXPECT_THROW(prob->last_result(), std::logic_error);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;
    SolveResult result = prob->solve(ref);

    const SolveResult &cached = prob->last_result();
    EXPECT_EQ(cached.status_, result.status_);
    ASSERT_EQ(cached.stages_.size(), result.stages_.size());
    EXPECT_EQ(cached.stages_.back().objective_, result.stages_.back().objective_);
}

///////////////////////////////////////////////////////////////////////////////
// Adaptive mesh refinement through solve().
//
// Every other case above is a bare VF problem (OptimizationProblem), which
// never enables adaptive_mesh_enabled(). This drives a real Phase, with a
// real mesh, through solve(engine, opts), and pins that the transcribed
// problem's own dimension grows with the refined mesh rather than staying at
// the coarse start.
///////////////////////////////////////////////////////////////////////////////

TEST(SolvePipeline, AdaptiveMeshRefinesThroughNewSolvePipeline) {
    // Coarse start (8 segments) + a tight mesh tolerance: the same
    // combination test_mesh_refinement.cpp's MeshRefinementIterates uses to
    // force at least one real refinement within a handful of iterations.
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_adaptive_mesh(true);
    phase->set_mesh_tol(1e-7);
    phase->set_max_mesh_iters(4);

    phase->transcribe();
    ASSERT_TRUE(phase->problem_);
    const int coarse_primal_vars = phase->problem_->num_variables();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;
    SolveOptions opts;
    opts.presolve = true;

    SolveResult result = phase->solve(ref, opts);

    EXPECT_TRUE(result.converged());

    // The mesh loop actually iterated past iteration 0: a presolve stage,
    // then one main stage per mesh iteration (solve_only_first_ defaults
    // true, so presolve does not repeat).
    ASSERT_GE(result.stages_.size(), 3u);
    EXPECT_EQ(result.stages_.front().role_, "presolve");
    for (std::size_t i = 1; i < result.stages_.size(); ++i) {
        EXPECT_EQ(result.stages_[i].role_, "main");
    }
    // result.status_ is the last appended stage's status (also exercises the
    // pipeline's own cross-check between run_adaptive_mesh's return value
    // and result.stages_.back().status_).
    EXPECT_EQ(result.status_, result.stages_.back().status_);

    // The property a missing per-iteration re-transcription breaks: the
    // transcribed problem's dimension must have moved with the refined mesh.
    ASSERT_TRUE(phase->problem_);
    EXPECT_NE(phase->problem_->num_variables(), coarse_primal_vars);
}

// An adaptive mesh loop that ends normally appends its main stages and then
// the one polish stage.
TEST(SolvePipeline, PolishStageRunsAfterNormalAdaptiveMeshLoop) {
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_adaptive_mesh(true);
    phase->set_mesh_tol(1e-7);
    phase->set_max_mesh_iters(4);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    IpmSolver polish;
    quiet_ipm(polish);
    polish.options().common.threads = 1;
    EngineRef polish_ref = &polish;
    SolveOptions opts;
    opts.polish = &polish_ref;

    SolveResult result = phase->solve(&ipm, opts);
    ASSERT_GE(result.stages_.size(), 2u);
    for (std::size_t i = 0; i + 1 < result.stages_.size(); ++i) {
        EXPECT_EQ(result.stages_[i].role_, "main");
    }
    EXPECT_EQ(result.stages_.back().role_, "polish");
    std::size_t polish_count = 0;
    for (const auto &stage : result.stages_) {
        if (stage.role_ == "polish") {
            ++polish_count;
        }
    }
    EXPECT_EQ(polish_count, 1u);
}

///////////////////////////////////////////////////////////////////////////////
// Per-phase result slices: fill_phase_results() on
// ODEPhaseBase (one PhaseResult, index 0, spanning the whole declared
// problem) and OptimalControlProblemBase (one per phase, index-keyed,
// reusing the OCP's own per-phase offset bookkeeping), plus the snapshot
// (copy, not view) guarantee both overrides make.
///////////////////////////////////////////////////////////////////////////////

TEST(SolvePipeline, SinglePhaseSolveHasExactlyOnePhaseResult) {
    auto phase = TychoTest::make_linear_phase();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;
    SolveResult result = phase->solve(ref);

    ASSERT_EQ(result.phases_.size(), 1u);
    const PhaseResult &pr = result.phases_[0];

    EXPECT_EQ(pr.index_, 0);
    EXPECT_EQ(pr.var_start_, 0);
    EXPECT_EQ(pr.eq_start_, 0);
    EXPECT_EQ(pr.iq_start_, 0);
    EXPECT_EQ(pr.var_count_, result.warm_.x().size());
    EXPECT_EQ(pr.eq_count_, result.eq_lmults_.size());
    EXPECT_EQ(pr.iq_count_, result.iq_lmults_.size());

    // A single Phase IS the whole declared problem, so its slice must equal
    // the full declared-space vectors exactly, not merely be sized like them.
    ASSERT_EQ(pr.eq_lmults_.size(), result.eq_lmults_.size());
    EXPECT_TRUE((pr.eq_lmults_.array() == result.eq_lmults_.array()).all());
    ASSERT_EQ(pr.iq_lmults_.size(), result.iq_lmults_.size());
    EXPECT_TRUE((pr.iq_lmults_.array() == result.iq_lmults_.array()).all());
    ASSERT_EQ(pr.bound_lmults_.size(), result.bound_lmults_.size());
    EXPECT_TRUE((pr.bound_lmults_.array() == result.bound_lmults_.array()).all());
}

TEST(SolvePipeline, MultiPhaseSlicesTileTheWholeSpace) {
    // A genuinely heterogeneous 2-phase OCP: different mesh sizes (so the
    // two phases' ranges differ in WIDTH, not just position -- a same-size
    // pair cannot catch an offset bug that slices both phases from 0), a
    // real objective (delta time, from make_brach_phase), the control's
    // native box turned into an inequality-constraint pair at every path
    // node (control_bound_as_inequality=true), plus one more deterministic
    // inequality and one more deterministic variable bound per phase.
    //
    // The inequality is a hard pin (two rows forming an equality) on the
    // Front control, at an arbitrary constant strictly inside the outer
    // [-0.1, 2.0] box -- a pin away from the true unconstrained optimum
    // forces a genuinely nonzero multiplier there (the same mechanism
    // solve_pipeline_build_make_constraint_nlp above already relies on).
    //
    // The bound is the SAME pin mechanism applied at the Back control
    // instead, via a fixed (lower==upper) native variable bound. The default
    // MakeParameter fixed-variable treatment eliminates a fixed variable from
    // the reduced problem and zero-fills its bound multiplier, so the engine's
    // fixed_variable_treatment is set to RelaxBounds; that keeps it a genuine
    // two-sided bounded variable with a real z.
    //
    // Together this guarantees eq_lmults_/iq_lmults_/bound_lmults_ are all
    // nonzero and phase-distinct, rather than vacuously all-zero.
    auto phase0 =
        TychoTest::make_brach_phase(/*n_pts=*/50, /*n_defects=*/6, TranscriptionModes::LGL3,
                                    /*control_bound_as_inequality=*/true);
    auto phase1 =
        TychoTest::make_brach_phase(/*n_pts=*/50, /*n_defects=*/8, TranscriptionModes::LGL3,
                                    /*control_bound_as_inequality=*/true);

    Eigen::VectorXi theta_idx(1);
    theta_idx << 4;
    {
        auto args = Arguments<1>();
        auto theta = args.coeff<0>();
        phase0->add_inequal_con(PhaseRegionFlags::Front, StackedOutputs{1.5 - theta, theta - 1.5},
                                theta_idx, ScaleModes::AUTO);
    }
    {
        auto args = Arguments<1>();
        auto theta = args.coeff<0>();
        phase1->add_inequal_con(PhaseRegionFlags::Front, StackedOutputs{1.0 - theta, theta - 1.0},
                                theta_idx, ScaleModes::AUTO);
    }
    phase0->add_lu_var_bound(PhaseRegionFlags::Back, 4, 0.8, 0.8);
    phase1->add_lu_var_bound(PhaseRegionFlags::Back, 4, 0.3, 0.3);

    OptimalControlProblemBase ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().fixed_variable_treatment = hven::IpmFixedVariableTreatment::kRelaxBounds;
    EngineRef ref = &ipm;
    SolveResult result = ocp.solve(ref);
    EXPECT_TRUE(result.converged());

    ASSERT_EQ(result.phases_.size(), 2u);
    const PhaseResult &p0 = result.phases_[0];
    const PhaseResult &p1 = result.phases_[1];

    EXPECT_EQ(p0.index_, 0);
    EXPECT_EQ(p1.index_, 1);

    // Ranges are disjoint and cover the whole declared space exactly. The
    // two phases have different mesh sizes, so this also pins that the
    // offsets track each phase's OWN width, not a shared/guessed one.
    EXPECT_NE(p0.var_count_, p1.var_count_);
    EXPECT_EQ(p0.var_start_, 0);
    EXPECT_EQ(p1.var_start_, p0.var_count_);
    EXPECT_EQ(p0.var_count_ + p1.var_count_, result.warm_.x().size());

    EXPECT_EQ(p0.eq_start_, 0);
    EXPECT_EQ(p1.eq_start_, p0.eq_count_);
    EXPECT_EQ(p0.eq_count_ + p1.eq_count_, result.eq_lmults_.size());

    EXPECT_EQ(p0.iq_start_, 0);
    EXPECT_EQ(p1.iq_start_, p0.iq_count_);
    EXPECT_EQ(p0.iq_count_ + p1.iq_count_, result.iq_lmults_.size());

    // Guard on the fixture itself: none of the three declared-space blocks
    // is vacuously all-zero. A zero vector would make the concatenation
    // checks below pass under any slicing bug, including "both phases slice
    // from offset 0" -- the exact failure mode this test exists to catch.
    ASSERT_GT(result.eq_lmults_.size(), 0);
    ASSERT_GT(result.iq_lmults_.size(), 0);
    ASSERT_GT(result.bound_lmults_.size(), 0);
    EXPECT_FALSE((result.eq_lmults_.array() == 0.0).all());
    EXPECT_FALSE((result.iq_lmults_.array() == 0.0).all());
    EXPECT_FALSE((result.bound_lmults_.array() == 0.0).all());

    // Each phase's OWN slice carries genuine nonzero content too -- not just
    // the union of the two.
    EXPECT_FALSE((p0.eq_lmults_.array() == 0.0).all());
    EXPECT_FALSE((p1.eq_lmults_.array() == 0.0).all());
    EXPECT_FALSE((p0.iq_lmults_.array() == 0.0).all());
    EXPECT_FALSE((p1.iq_lmults_.array() == 0.0).all());
    EXPECT_FALSE((p0.bound_lmults_.array() == 0.0).all());
    EXPECT_FALSE((p1.bound_lmults_.array() == 0.0).all());

    // Concatenating the slices reproduces the full declared-space vectors
    // exactly, unconditionally on all three blocks (each is non-empty per
    // the fixture guard above).
    Eigen::VectorXd eq_cat(result.eq_lmults_.size());
    eq_cat << p0.eq_lmults_, p1.eq_lmults_;
    EXPECT_TRUE((eq_cat.array() == result.eq_lmults_.array()).all());

    Eigen::VectorXd iq_cat(result.iq_lmults_.size());
    iq_cat << p0.iq_lmults_, p1.iq_lmults_;
    EXPECT_TRUE((iq_cat.array() == result.iq_lmults_.array()).all());

    Eigen::VectorXd bound_cat(result.bound_lmults_.size());
    bound_cat << p0.bound_lmults_, p1.bound_lmults_;
    EXPECT_TRUE((bound_cat.array() == result.bound_lmults_.array()).all());
}

TEST(SolvePipeline, PhaseResultIsSnapshotNotView) {
    auto phase = solve_pipeline_make_probe_phase();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;
    SolveResult result = phase->solve(ref);

    ASSERT_EQ(result.phases_.size(), 1u);
    ASSERT_GT(result.phases_[0].eq_count_, 0);
    const Eigen::VectorXd before = result.phases_[0].eq_lmults_;

    // Mutate the phase's own post-solve state directly. If fill_phase_results
    // had captured a view (an Eigen::Ref/Map, or an alias into
    // active_eq_lmults_) instead of a value copy, this would reach back into
    // the already-returned SolveResult.
    phase->clobber_eq_lmults_for_test();

    ASSERT_EQ(result.phases_[0].eq_lmults_.size(), before.size());
    EXPECT_TRUE((result.phases_[0].eq_lmults_.array() == before.array()).all());
    EXPECT_FALSE((result.phases_[0].eq_lmults_.array() == 12345.0).all());
}

///////////////////////////////////////////////////////////////////////////////
// Crossover and warm value-flow end-to-end: the "hven.ipm.polish.v1"
// extension driving an IPM-to-SQP polish stage through opts.polish, and a
// core-only warm start crossing engines on its own. See hven's
// warmstart/ipm_polish_extension.h for the extension's contract and
// warmstart/warm_start.h for the currency it rides inside of.
///////////////////////////////////////////////////////////////////////////////

TEST(SolvePipeline, CrossoverPolishRunsSqpFromIpmWarm) {
    // First, confirm the claim the rest of this test relies on: a main-only
    // export of this fixture genuinely carries the "hven.ipm.polish.v1"
    // extension. Without this check the test below would pass identically
    // even if the export carried no extension at all -- the SQP polish
    // stage would just silently take the core-only ingest path instead of
    // the crossover, and still converge.
    {
        auto probe_phase = TychoTest::make_brach_phase(50, 8);
        probe_phase->print_mesh_info_ = false;
        IpmSolver probe_ipm;
        quiet_ipm(probe_ipm);
        probe_ipm.options().common.threads = 1;
        EngineRef probe_ref = &probe_ipm;
        SolveResult probe_result = probe_phase->solve(probe_ref);
        ASSERT_TRUE(probe_result.converged());
        EXPECT_NE(hven::find_ipm_polish(probe_result.warm_), nullptr);
    }

    // The brach fixture, solved to completion by the IPM engine, then polished
    // by an SQP solve seeded from the main stage's own export, which carries
    // the "hven.ipm.polish.v1" extension automatically as confirmed by the
    // probe above.
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef main_ref = &ipm;

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef polish_ref = &sqp;

    SolveOptions opts;
    opts.mode = Mode::Optimal;
    opts.polish = &polish_ref;

    SolveResult result = phase->solve(main_ref, opts);

    ASSERT_EQ(result.stages_.size(), 2u);
    EXPECT_EQ(result.stages_[0].role_, "main");
    EXPECT_EQ(result.stages_[0].engine_name_, "IpmSolver");
    EXPECT_EQ(result.stages_[1].role_, "polish");
    EXPECT_EQ(result.stages_[1].engine_name_, "SqpSolver");
    EXPECT_EQ(result.stages_[1].status_, hven::SolveStatus::kOptimal);
    EXPECT_TRUE(result.converged());
}

TEST(SolvePipeline, CoreOnlyWarmCrossesEngines) {
    // Source run: the bounded NLP, solved by the IPM engine. Its export
    // carries the polish extension, as the core-only payload built below
    // deliberately does not.
    auto prob_source = solve_pipeline_build_bounded_nlp();
    IpmSolver source_engine;
    quiet_ipm(source_engine);
    source_engine.options().common.threads = 1;
    EngineRef source_ref = &source_engine;
    SolveResult source_result = prob_source->solve(source_ref);
    ASSERT_TRUE(source_result.converged());
    ASSERT_FALSE(source_result.warm_.extensions().empty());

    // Seed a fresh SQP solve of the SAME declared problem from a core-only
    // payload built from the source result's own point and prices.
    auto prob_target = solve_pipeline_build_bounded_nlp();
    prob_target->transcribe();
    ASSERT_TRUE(prob_target->problem_);
    const Eigen::Index me = source_result.eq_lmults_.size();
    const Eigen::Index mi = source_result.iq_lmults_.size();
    Eigen::VectorXd lambda(me + mi);
    lambda.head(me) = source_result.eq_lmults_;
    lambda.tail(mi) = source_result.iq_lmults_;
    hven::WarmStart core_only = hven::WarmStart::seed(
        prob_target->problem_->as_nlp(), source_result.warm_.x(), lambda, source_result.warm_.z());
    ASSERT_TRUE(core_only.extensions().empty());

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef sqp_ref = &sqp;

    SolveOptions opts;
    opts.mode = Mode::Optimal;
    opts.warm = &core_only;

    SolveResult target_result;
    ASSERT_NO_THROW(target_result = prob_target->solve(sqp_ref, opts));
    EXPECT_TRUE(target_result.converged());
    ASSERT_EQ(prob_target->active_variables_.size(), 1);
    EXPECT_NEAR(prob_target->active_variables_[0], 2.0, 1e-4);

    // Deliberately no assertion on bound duals here. A core-only payload
    // carries only the currency's signed z = zL - zU difference, which does
    // not invert to the (zL, zU) pair the crossover needs -- see
    // ipm_polish_extension.h's own WHY IT EXISTS note -- so the SQP engine
    // never ingests warm.z on this path and fresh-seeds its bound duals
    // regardless of what a core-only value happens to carry there.
}

///////////////////////////////////////////////////////////////////////////////
// Stages that report no multipliers, cross-engine hand-offs, a caller-supplied
// warm payload that cannot be used, and the presolve-engine refusal.
///////////////////////////////////////////////////////////////////////////////

// An engine can finish a stage with NO prices at all: the engine layer drops
// the multipliers when a solve ends infeasible, stops in restoration, or ends
// a numerical failure without usable prices, and an Ipopt run aborted before
// finalize_solution can hand back short ones. Splitting an empty vector per
// phase reads past its end at every phase offset -- and Eigen's own bounds
// assert is compiled out of this project's Release build, so the read is
// silent. The StageOutput here is built by hand rather than extracted from a
// real failing solve, so the case is reached deterministically.
TEST(SolvePipeline, OcpAcceptsAStageThatReportedNoMultipliers) {
    auto phase0 = solve_pipeline_make_probe_phase();
    auto phase1 = solve_pipeline_make_probe_phase();

    SolvePipelineHookOcp ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ocp.solve(&ipm);
    // Fixture guard: the IPM stage DID leave prices behind, so the emptying
    // below is a real change of state, not a no-op on a phase that never had
    // any. (Whether that stage converged is beside the point here -- the IPM
    // engine reports multipliers either way.)
    ASSERT_GT(phase0->eq_lmults_size_for_test(), 0);
    ASSERT_GT(phase1->eq_lmults_size_for_test(), 0);
    ASSERT_TRUE(phase0->multipliers_loaded_for_test());

    StageOutput no_prices;
    no_prices.report_.status_ = hven::SolveStatus::kInfeasible;
    no_prices.primal_ = ocp.initial_primal();
    // eq_lmults_/iq_lmults_/bound_lmults_/eq_cons_/iq_cons_ all left empty --
    // the no-prices shape an infeasible or numerical failure produces.

    ASSERT_NO_THROW(ocp.accept_stage(no_prices));

    EXPECT_EQ(phase0->eq_lmults_size_for_test(), 0);
    EXPECT_EQ(phase0->iq_lmults_size_for_test(), 0);
    EXPECT_EQ(phase1->eq_lmults_size_for_test(), 0);
    EXPECT_EQ(phase1->iq_lmults_size_for_test(), 0);
    EXPECT_FALSE(phase0->multipliers_loaded_for_test());
    EXPECT_FALSE(phase1->multipliers_loaded_for_test());
    // And the readers built on that state refuse by name rather than handing
    // back whatever the emptied vectors happen to slice to.
    EXPECT_THROW((void)phase0->return_costate_traj(), std::invalid_argument);
}

// A stage with constraint values and no multipliers keeps those values
// readable, while every multiplier reader refuses.
TEST(SolvePipeline, PhaseKeepsConstraintValuesWithoutMultipliers) {
    auto phase = solve_pipeline_make_probe_phase();
    solve_pipeline_add_probe_inequality(phase);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SolveResult seed = phase->solve(&ipm);
    ASSERT_EQ(seed.phases_.size(), 1u);
    const Eigen::Index eq_rows = seed.phases_[0].eq_count_;
    const Eigen::Index iq_rows = seed.phases_[0].iq_count_;
    ASSERT_GT(eq_rows, 4);
    ASSERT_GT(iq_rows, 0);

    StageOutput stage;
    stage.report_.status_ = hven::SolveStatus::kInfeasible;
    stage.report_.engine_notes_["multipliers"] = "not prices of this problem's constraints";
    stage.primal_ = phase->initial_primal();
    stage.eq_cons_ = Eigen::VectorXd::Constant(eq_rows, 2.75);
    stage.iq_cons_ = Eigen::VectorXd::Constant(iq_rows, -3.25);
    ASSERT_NO_THROW(phase->accept_stage(stage));

    const auto eq0 = phase->return_equal_con_vals(0);
    ASSERT_EQ(eq0.size(), 1u);
    ASSERT_EQ(eq0[0].size(), 3);
    EXPECT_TRUE((eq0[0].array() == 2.75).all());
    const auto eq1 = phase->return_equal_con_vals(1);
    ASSERT_EQ(eq1.size(), 1u);
    ASSERT_EQ(eq1[0].size(), 1);
    EXPECT_DOUBLE_EQ(eq1[0][0], 2.75);

    const auto iq0 = phase->return_inequal_con_vals(0);
    ASSERT_FALSE(iq0.empty());
    Eigen::Index iq_returned = 0;
    for (const auto &vals : iq0) {
        ASSERT_GT(vals.size(), 0);
        EXPECT_TRUE((vals.array() == -3.25).all());
        iq_returned += vals.size();
    }
    EXPECT_EQ(iq_returned, iq_rows);
    EXPECT_NO_THROW((void)phase->return_u_spline_con_vals());

    std::vector<Eigen::VectorXd> errors;
    ASSERT_NO_THROW(errors = phase->return_traj_error());
    ASSERT_FALSE(errors.empty());
    for (const auto &err : errors) {
        ASSERT_EQ(err.size(), phase->x_vars() + 1);
        EXPECT_TRUE((err.head(phase->x_vars()).array() == 2.75).all());
    }

    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase->return_equal_con_lmults(0); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase->return_inequal_con_lmults(0); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase->return_u_spline_con_lmults(); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase->return_costate_traj(); }, "No costates to return");
}

// The same for a two-phase problem with link constraints: each phase and the
// link slots keep their own segment of the stage's constraint values.
TEST(SolvePipeline, OcpKeepsPerPhaseConstraintValuesWithoutMultipliers) {
    auto phase0 = solve_pipeline_make_probe_phase();
    auto phase1 = solve_pipeline_make_probe_phase();

    SolvePipelineHookOcp ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);

    Eigen::VectorXi idx(1);
    idx << 0;
    const int link_eq_index = ocp.add_direct_link_equal_con(
        0, PhaseRegionFlags::Front, idx, 1, PhaseRegionFlags::Front, idx, ScaleModes::AUTO);
    {
        auto args = tycho::vf::Arguments<2>();
        auto lhs = args.coeff<0>();
        auto rhs = args.coeff<1>();
        ocp.add_link_inequal_con(tycho::vf::GenericFunction<-1, -1>(lhs - rhs - 100.0), 0,
                                 PhaseRegionFlags::Front, idx, 1, PhaseRegionFlags::Front, idx,
                                 ScaleModes::AUTO);
    }

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SolveResult seed = ocp.solve(&ipm);
    ASSERT_EQ(seed.phases_.size(), 2u);
    const Eigen::Index p0_eq = seed.phases_[0].eq_count_;
    const Eigen::Index p1_eq = seed.phases_[1].eq_count_;
    const Eigen::Index p0_iq = seed.phases_[0].iq_count_;
    const Eigen::Index p1_iq = seed.phases_[1].iq_count_;
    ASSERT_GT(p0_eq, 0);
    ASSERT_GT(p1_eq, 0);
    ASSERT_GT(ocp.num_link_eq_cons_, 0);
    ASSERT_GT(ocp.num_link_iq_cons_, 0);
    const Eigen::Index link_eq_rows = ocp.num_link_eq_cons_;
    const Eigen::Index link_iq_rows = ocp.num_link_iq_cons_;

    StageOutput stage;
    stage.report_.status_ = hven::SolveStatus::kInfeasible;
    stage.report_.engine_notes_["multipliers"] = "not prices of this problem's constraints";
    stage.primal_ = ocp.initial_primal();

    const Eigen::Index total_eq = p0_eq + p1_eq + link_eq_rows;
    const Eigen::Index total_iq = p0_iq + p1_iq + link_iq_rows;
    stage.eq_cons_ = Eigen::VectorXd::Zero(total_eq);
    stage.eq_cons_.head(p0_eq).setConstant(11.0);
    stage.eq_cons_.segment(p0_eq, p1_eq).setConstant(22.0);
    stage.eq_cons_.segment(p0_eq + p1_eq, link_eq_rows).setConstant(33.0);
    stage.iq_cons_ = Eigen::VectorXd::Zero(total_iq);
    stage.iq_cons_.segment(p0_iq + p1_iq, link_iq_rows).setConstant(-44.0);
    ASSERT_NO_THROW(ocp.accept_stage(stage));

    const auto p0_vals = phase0->return_equal_con_vals(0);
    ASSERT_EQ(p0_vals.size(), 1u);
    ASSERT_EQ(p0_vals[0].size(), 3);
    EXPECT_TRUE((p0_vals[0].array() == 11.0).all());
    const auto p1_vals = phase1->return_equal_con_vals(0);
    ASSERT_EQ(p1_vals.size(), 1u);
    ASSERT_EQ(p1_vals[0].size(), 3);
    EXPECT_TRUE((p1_vals[0].array() == 22.0).all());

    auto p0_errors = phase0->return_traj_error();
    ASSERT_FALSE(p0_errors.empty());
    for (const auto &err : p0_errors) {
        EXPECT_TRUE((err.head(phase0->x_vars()).array() == 11.0).all());
    }
    auto p1_errors = phase1->return_traj_error();
    ASSERT_FALSE(p1_errors.empty());
    for (const auto &err : p1_errors) {
        EXPECT_TRUE((err.head(phase1->x_vars()).array() == 22.0).all());
    }

    const auto link_eq_vals = ocp.return_link_equal_con_vals(link_eq_index);
    ASSERT_EQ(link_eq_vals.size(), 1u);
    EXPECT_TRUE((link_eq_vals[0].array() == 33.0).all());
    const auto link_iq_vals = ocp.return_link_inequal_con_vals(0);
    ASSERT_EQ(link_iq_vals.size(), 1u);
    EXPECT_TRUE((link_iq_vals[0].array() == -44.0).all());

    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase0->return_equal_con_lmults(0); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase0->return_inequal_con_lmults(0); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase0->return_u_spline_con_lmults(); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase0->return_costate_traj(); }, "No costates to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase1->return_equal_con_lmults(0); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase1->return_inequal_con_lmults(0); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase1->return_u_spline_con_lmults(); }, "No multipliers to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)phase1->return_costate_traj(); }, "No costates to return");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)ocp.return_link_equal_con_lmults(link_eq_index); },
        " Post optimization info unavailable.");
    solve_pipeline_expect_no_multipliers_refusal(
        [&] { (void)ocp.return_link_inequal_con_lmults(0); },
        " Post optimization info unavailable.");
}

// A following stage that reports both constraint values and multipliers makes
// the multiplier readers readable again.
TEST(SolvePipeline, FollowingStageWithMultipliersRestoresMultiplierReaders) {
    auto phase = solve_pipeline_make_probe_phase();
    solve_pipeline_add_probe_inequality(phase);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SolveResult seed = phase->solve(&ipm);
    ASSERT_EQ(seed.phases_.size(), 1u);
    const Eigen::Index eq_rows = seed.phases_[0].eq_count_;
    const Eigen::Index iq_rows = seed.phases_[0].iq_count_;
    ASSERT_GT(eq_rows, 4);
    ASSERT_GT(iq_rows, 0);

    StageOutput values_only;
    values_only.report_.status_ = hven::SolveStatus::kInfeasible;
    values_only.primal_ = phase->initial_primal();
    values_only.eq_cons_ = Eigen::VectorXd::Constant(eq_rows, 2.75);
    values_only.iq_cons_ = Eigen::VectorXd::Constant(iq_rows, -3.25);
    ASSERT_NO_THROW(phase->accept_stage(values_only));
    EXPECT_THROW((void)phase->return_equal_con_lmults(0), std::invalid_argument);

    StageOutput both;
    both.report_.status_ = hven::SolveStatus::kOptimal;
    both.primal_ = phase->initial_primal();
    both.eq_cons_ = Eigen::VectorXd::Constant(eq_rows, 1.25);
    both.iq_cons_ = Eigen::VectorXd::Constant(iq_rows, -0.75);
    both.eq_lmults_ = Eigen::VectorXd::Constant(eq_rows, 5.5);
    both.iq_lmults_ = Eigen::VectorXd::Constant(iq_rows, -6.5);
    ASSERT_NO_THROW(phase->accept_stage(both));

    const auto eq_vals = phase->return_equal_con_vals(0);
    ASSERT_EQ(eq_vals.size(), 1u);
    EXPECT_TRUE((eq_vals[0].array() == 1.25).all());
    const auto iq_vals = phase->return_inequal_con_vals(0);
    ASSERT_FALSE(iq_vals.empty());
    for (const auto &vals : iq_vals) {
        EXPECT_TRUE((vals.array() == -0.75).all());
    }
    auto errors = phase->return_traj_error();
    ASSERT_FALSE(errors.empty());
    for (const auto &err : errors) {
        EXPECT_TRUE((err.head(phase->x_vars()).array() == 1.25).all());
    }

    const auto eq_lmults = phase->return_equal_con_lmults(0);
    ASSERT_EQ(eq_lmults.size(), 1u);
    ASSERT_EQ(eq_lmults[0].size(), 3);
    EXPECT_TRUE((eq_lmults[0].array() == 5.5).all());
    const auto iq_lmults = phase->return_inequal_con_lmults(0);
    ASSERT_FALSE(iq_lmults.empty());
    for (const auto &vals : iq_lmults) {
        EXPECT_TRUE((vals.array() == -6.5).all());
    }
    EXPECT_NO_THROW((void)phase->return_u_spline_con_lmults());
    auto costates = phase->return_costate_traj();
    ASSERT_FALSE(costates.empty());
    for (const auto &costate : costates) {
        ASSERT_GE(costate.size(), phase->x_vars());
        EXPECT_TRUE((costate.head(phase->x_vars()).array() == 5.5).all());
    }
}

// A real infeasible solve keeps the constraint values it measured. The linear
// trajectory can pick any back x, so the two contradictory back-x targets
// dominate the equality violation.
TEST(SolvePipeline, InfeasiblePhaseKeepsConstraintValuesWithoutMultipliers) {
    auto phase = solve_pipeline_make_probe_phase();
    phase->remove_equal_con(0);

    Eigen::VectorXi front_idx(2);
    front_idx << 0, 2;
    Eigen::VectorXd front_val(2);
    front_val << 0.0, 0.0;
    const int front_index = phase->add_boundary_value(PhaseRegionFlags::Front, front_idx,
                                                      front_val, ScaleModes::AUTO);

    Eigen::VectorXi back_idx(1);
    back_idx << 0;
    Eigen::VectorXd pos_val(1);
    pos_val << 7.0;
    const int pos_index =
        phase->add_boundary_value(PhaseRegionFlags::Back, back_idx, pos_val, ScaleModes::AUTO);
    Eigen::VectorXd neg_val(1);
    neg_val << -7.0;
    const int neg_index =
        phase->add_boundary_value(PhaseRegionFlags::Back, back_idx, neg_val, ScaleModes::AUTO);

    // The SQP engine: the interior-point engine measures no constraint values
    // at a locally infeasible point.
    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    SolveResult result = phase->solve(&sqp);

    EXPECT_FALSE(result.converged());
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    EXPECT_NE(stage.engine_notes_.find("multipliers"), stage.engine_notes_.end());
    ASSERT_TRUE(std::isfinite(stage.eq_violation_));

    const int equality_indices[] = {1, front_index, pos_index, neg_index};
    double largest = 0.0;
    for (int index : equality_indices) {
        const auto groups = phase->return_equal_con_vals(index);
        ASSERT_FALSE(groups.empty()) << index;
        for (const auto &vals : groups) {
            if (vals.size() > 0) {
                largest = std::max(largest, vals.cwiseAbs().maxCoeff());
            }
        }
    }
    EXPECT_GT(largest, 0.0);
    EXPECT_NEAR(largest, stage.eq_violation_, 1e-9 * std::max(1.0, stage.eq_violation_));
}

// A no-crash smoke test over the same ground, reached through a real solve: a
// 2-phase OCP with contradictory boundary values on one phase, solved by the
// SQP engine with a bounded iteration budget. Whatever the failing exit
// reports, every phase either carries its full declared multiplier width or
// none, and a stage that dropped its multipliers exposes no warm start and
// carries the note saying why.
TEST(SolvePipeline, MultiPhaseOcpSqpFailureExitReturnsACoherentResult) {
    auto phase0 = solve_pipeline_make_probe_phase();
    auto phase1 = solve_pipeline_make_probe_phase();

    // Two equality boundary values pinning the SAME entry to two different
    // values: infeasible by construction, with no dependence on the dynamics.
    Eigen::VectorXi idx(1);
    idx << 0;
    Eigen::VectorXd val(1);
    val << 7.0;
    phase0->add_boundary_value(PhaseRegionFlags::Back, idx, val, ScaleModes::AUTO);
    Eigen::VectorXd other(1);
    other << -7.0;
    phase0->add_boundary_value(PhaseRegionFlags::Back, idx, other, ScaleModes::AUTO);

    OptimalControlProblemBase ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    sqp.options().common.max_iterations = 25;
    EngineRef ref = &sqp;

    SolveResult result;
    ASSERT_NO_THROW(result = ocp.solve(ref));
    EXPECT_FALSE(result.converged());
    ASSERT_EQ(result.stages_.size(), 1u);
    EXPECT_EQ(result.stages_[0].engine_name_, "SqpSolver");

    ASSERT_EQ(result.phases_.size(), 2u);
    SolvePipelineProbePhase *const probe_phases[2] = {phase0.get(), phase1.get()};
    const auto &stage_notes = result.stages_[0].engine_notes_;
    const bool note_present = stage_notes.find("multipliers") != stage_notes.end();
    if (result.status_ == hven::SolveStatus::kInfeasible) {
        ASSERT_TRUE(note_present);
    }
    const bool dropped = note_present || result.status_ == hven::SolveStatus::kInfeasible;
    if (dropped) {
        EXPECT_TRUE(result.warm_.empty());
        EXPECT_EQ(result.eq_lmults_.size(), 0);
        EXPECT_EQ(result.iq_lmults_.size(), 0);
        EXPECT_EQ(result.bound_lmults_.size(), 0);
        for (std::size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(result.phases_[i].eq_lmults_.size(), 0);
            EXPECT_EQ(result.phases_[i].iq_lmults_.size(), 0);
            EXPECT_EQ(result.phases_[i].bound_lmults_.size(), 0);
            EXPECT_EQ(probe_phases[i]->eq_lmults_size_for_test(), 0);
            EXPECT_EQ(probe_phases[i]->iq_lmults_size_for_test(), 0);
            EXPECT_FALSE(probe_phases[i]->multipliers_loaded_for_test());
        }
    } else {
        EXPECT_FALSE(result.warm_.empty());
        int total_eq = 0;
        int total_iq = 0;
        int total_vars = 0;
        for (std::size_t i = 0; i < 2; ++i) {
            total_eq += result.phases_[i].eq_count_;
            total_iq += result.phases_[i].iq_count_;
            total_vars += result.phases_[i].var_count_;
            EXPECT_EQ(result.phases_[i].eq_lmults_.size(), result.phases_[i].eq_count_);
            EXPECT_EQ(result.phases_[i].iq_lmults_.size(), result.phases_[i].iq_count_);
            EXPECT_EQ(result.phases_[i].bound_lmults_.size(), result.phases_[i].var_count_);
            EXPECT_EQ(probe_phases[i]->eq_lmults_size_for_test(), result.phases_[i].eq_count_);
            EXPECT_EQ(probe_phases[i]->iq_lmults_size_for_test(), result.phases_[i].iq_count_);
            EXPECT_TRUE(probe_phases[i]->multipliers_loaded_for_test());
        }
        EXPECT_EQ(result.eq_lmults_.size(), total_eq);
        EXPECT_EQ(result.iq_lmults_.size(), total_iq);
        EXPECT_EQ(result.bound_lmults_.size(), total_vars);
    }
}

// The crossover the API advertises, on a problem with a fixed variable: the
// IPM main stage eliminates the fixed variable from its own reduced program,
// and the SQP polish stage that follows must still converge to the declared
// optimum.
TEST(SolvePipeline, CrossoverPolishSurvivesAFixedVariable) {
    auto prob = solve_pipeline_build_fixed_variable_nlp();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    // The DEFAULT treatment is the case under test, so it is asserted rather
    // than set: a future default of RelaxBounds would make this test vacuous.
    ASSERT_EQ(ipm.options().fixed_variable_treatment,
              hven::IpmFixedVariableTreatment::kMakeParameter);

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef polish_ref = &sqp;
    SolveOptions opts;
    opts.polish = &polish_ref;

    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(&ipm, opts));

    ASSERT_EQ(result.stages_.size(), 2u);
    EXPECT_EQ(result.stages_[0].engine_name_, "IpmSolver");
    EXPECT_EQ(result.stages_[1].role_, "polish");
    EXPECT_EQ(result.stages_[1].engine_name_, "SqpSolver");
    EXPECT_TRUE(result.converged());
    EXPECT_NEAR(prob->active_variables_[0], 1.0, 1e-6);
    EXPECT_NEAR(prob->active_variables_[1], 3.0, 1e-5);
}

// The same hand-off across two SEPARATE calls on one problem instance -- the
// chain the documentation gives for a cross-engine warm start: the first solve
// uses MakeParameter and eliminates the fixed variable from its own layout,
// and the second solve on the SQP engine must still reach the declared optimum
// from the exported warm start.
TEST(SolvePipeline, IpmThenSqpChainSurvivesAFixedVariable) {
    auto prob = solve_pipeline_build_fixed_variable_nlp();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SolveResult r1 = prob->solve(&ipm);
    ASSERT_TRUE(r1.converged());

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    SolveOptions opts;
    opts.warm = &r1.warm_;

    SolveResult r2;
    ASSERT_NO_THROW(r2 = prob->solve(&sqp, opts));

    ASSERT_EQ(r2.stages_.size(), 1u);
    EXPECT_EQ(r2.stages_[0].engine_name_, "SqpSolver");
    EXPECT_TRUE(r2.converged());
    EXPECT_NEAR(prob->active_variables_[0], 1.0, 1e-6);
    EXPECT_NEAR(prob->active_variables_[1], 3.0, 1e-5);
}

// A caller-supplied warm payload that is EMPTY costs the seeding and nothing
// else. It must not be diagnosed as a stamp mismatch either: a
// default-constructed payload carries a default stamp, so the emptiness test
// has to run first, or the refusal names the wrong cause.
TEST(SolvePipeline, EmptyCallerWarmRunsColdAndSaysSo) {
    auto prob = solve_pipeline_build_tiny_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    hven::WarmStart empty_payload;
    ASSERT_TRUE(empty_payload.empty());

    SolveOptions opts;
    opts.warm = &empty_payload;

    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(&ipm, opts));
    EXPECT_TRUE(result.converged());

    ASSERT_FALSE(result.stages_.empty());
    const auto &notes = result.stages_.front().engine_notes_;
    const auto note = notes.find("warm_payload");
    ASSERT_NE(note, notes.end());
    EXPECT_NE(note->second.find("empty"), std::string::npos);
}

// A caller-supplied warm payload carrying a NON-FINITE value degrades the same
// way. A diverged solve's export is empty, so a retry with it gets the empty
// note.
TEST(SolvePipeline, NonFiniteCallerWarmRunsColdAndSaysSo) {
    auto prob = solve_pipeline_build_diverging_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    prob->transcribe();
    ASSERT_TRUE(prob->problem_);
    const Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 1.0);
    Eigen::VectorXd lambda(1);
    lambda << std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd z = Eigen::VectorXd::Zero(1);
    hven::WarmStart non_finite = hven::WarmStart::seed(prob->problem_->pieces(), x, lambda, z);
    ASSERT_FALSE(non_finite.empty());

    SolveOptions retry;
    retry.mode = Mode::Feasible;
    retry.warm = &non_finite;
    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(&ipm, retry));
    ASSERT_FALSE(result.stages_.empty());
    const auto &notes = result.stages_.front().engine_notes_;
    const auto note = notes.find("warm_payload");
    ASSERT_NE(note, notes.end());
    EXPECT_NE(note->second.find("non-finite"), std::string::npos);

    // A diverged solve exports an empty payload; retrying with it runs cold
    // and reports the empty note instead.
    SolveOptions feasible;
    feasible.mode = Mode::Feasible;
    SolveResult diverged = prob->solve(&ipm, feasible);
    EXPECT_FALSE(diverged.converged());
    ASSERT_TRUE(diverged.warm_.empty());

    SolveOptions retry_diverged;
    retry_diverged.mode = Mode::Feasible;
    retry_diverged.warm = &diverged.warm_;
    SolveResult cold_result;
    ASSERT_NO_THROW(cold_result = prob->solve(&ipm, retry_diverged));
    ASSERT_FALSE(cold_result.stages_.empty());
    const auto &cold_notes = cold_result.stages_.front().engine_notes_;
    const auto cold_note = cold_notes.find("warm_payload");
    ASSERT_NE(cold_note, cold_notes.end());
    EXPECT_NE(cold_note->second.find("empty"), std::string::npos);
}

// A feasibility presolve hands the main stage its PRIMAL, not its
// multipliers. The multipliers a Mode::Feasible stage ends on are duals of a
// different objective -- the feasibility measure it minimized, not the
// problem's objective -- and seeding an optimality stage with them costs that
// stage extra iterations. What the main stage does inherit is the presolve's
// point, written onto the problem by accept_stage() before the main stage
// reads initial_primal().
//
// The reference arm is the same two engine runs issued as two separate
// solve() calls on one problem: that path carries the presolve's primal
// through the problem's own write-back and has no way to carry its duals at
// all, so it is exactly the semantics this hand-off is held to.
TEST(SolvePipeline, PresolveHandsTheMainStageItsPrimalNotItsDuals) {
    auto composed_phase = TychoTest::make_brach_phase(20, 4);
    composed_phase->print_mesh_info_ = false;
    IpmSolver composed_ipm;
    quiet_ipm(composed_ipm);
    composed_ipm.options().common.threads = 1;

    SolveOptions opts;
    opts.presolve = true;
    SolveResult composed = composed_phase->solve(composed_ipm, opts);

    ASSERT_EQ(composed.stages_.size(), 2u);
    ASSERT_EQ(composed.stages_[0].role_, "presolve");
    ASSERT_EQ(composed.stages_[1].role_, "main");
    ASSERT_TRUE(composed.converged());

    auto reference_phase = TychoTest::make_brach_phase(20, 4);
    reference_phase->print_mesh_info_ = false;
    IpmSolver reference_ipm;
    quiet_ipm(reference_ipm);
    reference_ipm.options().common.threads = 1;

    SolveOptions feasible;
    feasible.mode = Mode::Feasible;
    SolveResult reference_presolve = reference_phase->solve(reference_ipm, feasible);
    ASSERT_TRUE(reference_presolve.converged());
    SolveResult reference_main = reference_phase->solve(reference_ipm);
    ASSERT_TRUE(reference_main.converged());

    // Fixture guard: the feasibility stage really does end on non-trivial
    // multipliers, so "they were not chained" is a statement about something
    // that existed to chain.
    ASSERT_GT(reference_presolve.eq_lmults_.size(), 0);
    ASSERT_GT(reference_presolve.eq_lmults_.cwiseAbs().maxCoeff(), 0.0);

    EXPECT_EQ(composed.stages_[0].iterations_, reference_presolve.stages_[0].iterations_);
    EXPECT_EQ(composed.stages_[1].iterations_, reference_main.stages_[0].iterations_);
}

// What the presolve hand-off rests on: the point a finished stage leaves on
// the problem is the point the next stage starts from, unchanged. The main
// stage after a presolve is seeded through the problem itself and by nothing
// else, so if accept_stage()'s write-back and initial_primal()'s read-back
// were not exact inverses -- a rescale, a clamp, a reorder anywhere in the
// trajectory pack/unpack -- the main stage would silently start somewhere
// other than where the presolve ended, and every iteration-count comparison
// in this file would be measuring that instead of the seeding rule.
//
// Driven one stage at a time rather than through solve(), because the check
// is on the StageOutput the pipeline hands accept_stage() and that value is
// internal to a solve() call. Compared bit-for-bit, not approximately: with
// auto scaling off, as this fixture leaves it, the round trip has no numerics
// of its own to lose precision in (under auto scaling it would be (x*u)/u).
TEST(SolvePipeline, StageWriteBackHandsTheNextStageTheSamePoint) {
    auto phase = solve_pipeline_make_probe_phase();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    EngineRef ref = &ipm;

    phase->prepare_solve();
    ASSERT_TRUE(phase->problem_);
    StageOutput out = tycho::solvers::run_engine_stage(ref, Mode::Feasible, *phase->problem_,
                                                       phase->initial_primal(), nullptr);
    ASSERT_GT(out.primal_.size(), 0);
    phase->accept_stage(out);

    const Eigen::VectorXd next_start = phase->initial_primal();
    ASSERT_EQ(next_start.size(), out.primal_.size());
    EXPECT_TRUE((next_start.array() == out.primal_.array()).all())
        << "the write-back changed the point: max difference "
        << (next_start - out.primal_).cwiseAbs().maxCoeff();
}

// The other half of the rule: a main -> polish hand-off is Optimal -> Optimal,
// so the polish stage is seeded from the main stage's own export, multipliers
// and all. On a problem with an active inequality, a polish seeded from that
// export takes fewer iterations than the same polish engine started cold from
// the main stage's point, and carries no cold-run note.
TEST(SolvePipeline, PolishStageIsSeededFromTheMainStageExport) {
    auto prob = solve_pipeline_build_capturing_inequality_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    IpmSolver polish_ipm;
    quiet_ipm(polish_ipm);
    polish_ipm.options().common.threads = 1;
    EngineRef polish_ref = &polish_ipm;

    SolveOptions opts;
    opts.polish = &polish_ref;

    SolveResult result;
    ASSERT_NO_THROW(result = prob->solve(ipm, opts));
    ASSERT_EQ(result.stages_.size(), 2u);
    EXPECT_EQ(result.stages_[0].role_, "main");
    EXPECT_EQ(result.stages_[1].role_, "polish");
    EXPECT_TRUE(result.converged());
    EXPECT_EQ(result.stages_[1].engine_notes_.count("warm_handoff"), 0u);
    ASSERT_GT(prob->first_stage_primal_.size(), 0);

    auto cold_prob = solve_pipeline_build_inequality_nlp();
    cold_prob->set_vars(prob->first_stage_primal_);
    SolveResult cold_result;
    ASSERT_NO_THROW(cold_result = cold_prob->solve(polish_ipm));
    ASSERT_EQ(cold_result.stages_.size(), 1u);
    EXPECT_TRUE(cold_result.converged());
    EXPECT_LT(result.stages_[1].iterations_, cold_result.stages_.front().iterations_);
    EXPECT_NEAR(prob->active_variables_[0], 2.0, 1e-4);
}

// The same rule across two calls: a payload a caller took from a feasibility
// solve seeds an optimality solve's PRIMAL and not its multipliers.
// SolveOptions::set_warm() is what carries that provenance -- it reads the
// mode of the stage the payload came from -- while a bare
// `opts.warm = &r.warm_` states only the payload, and is taken as given.
TEST(SolvePipeline, CallerWarmFromAFeasibilitySolveSeedsThePrimalOnly) {
    auto phase = TychoTest::make_brach_phase(20, 4);
    phase->print_mesh_info_ = false;
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    SolveOptions feasible;
    feasible.mode = Mode::Feasible;
    SolveResult feasible_result = phase->solve(ipm, feasible);
    ASSERT_TRUE(feasible_result.converged());
    ASSERT_EQ(feasible_result.stages_.size(), 1u);
    // Fixture guard: the payload really does carry the multipliers whose
    // travel is at issue, and really is stamped as a feasibility result.
    ASSERT_EQ(feasible_result.stages_.front().mode_, Mode::Feasible);
    ASSERT_GT(feasible_result.eq_lmults_.size(), 0);
    ASSERT_GT(feasible_result.eq_lmults_.cwiseAbs().maxCoeff(), 0.0);

    SolveOptions seeded_opts;
    seeded_opts.set_warm(feasible_result);
    ASSERT_TRUE(seeded_opts.warm_duals_from_feasible_stage());
    SolveResult seeded = phase->solve(ipm, seeded_opts);
    ASSERT_TRUE(seeded.converged());

    const auto &notes = seeded.stages_.front().engine_notes_;
    const auto note = notes.find("warm_payload");
    ASSERT_NE(note, notes.end());
    EXPECT_NE(note->second.find("primal"), std::string::npos);

    // The same optimality solve from the same point with no payload at all --
    // which is what "primal only" amounts to here, the point being carried by
    // the problem's own write-back either way.
    auto reference_phase = TychoTest::make_brach_phase(20, 4);
    reference_phase->print_mesh_info_ = false;
    IpmSolver reference_ipm;
    quiet_ipm(reference_ipm);
    reference_ipm.options().common.threads = 1;
    SolveResult reference_feasible = reference_phase->solve(reference_ipm, feasible);
    ASSERT_TRUE(reference_feasible.converged());
    SolveResult reference = reference_phase->solve(reference_ipm);
    ASSERT_TRUE(reference.converged());

    EXPECT_EQ(seeded.stages_.front().iterations_, reference.stages_.front().iterations_);
}

// The case the primal seed exists for, and the one a single-instance test
// cannot see: the caller hands back a result taken on ANOTHER instance of the
// same declared problem. When the payload came from the same instance, that
// instance's current point already IS the payload's primal, so a stage that
// ignored the seed entirely would look identical.
//
// Instance A solves in feasibility mode from a workable start. Instance B is
// declared identically -- same variable, same row, same (absent) bounds, so
// the payload's stamp matches -- but starts at x = 1000, where a cold solve
// ends kNumericalError. So the observable is not an iteration count but the
// difference between failing and converging: B can only converge from A's
// point, and the only route from A's point into B is the seed.
TEST(SolvePipeline, CallerPrimalSeedStartsAnotherInstanceFromThatPoint) {
    auto instance_a = solve_pipeline_build_exp_nlp(1.0);
    IpmSolver ipm_a;
    quiet_ipm(ipm_a);
    ipm_a.options().common.threads = 1;

    SolveOptions feasible;
    feasible.mode = Mode::Feasible;
    SolveResult a = instance_a->solve(ipm_a, feasible);
    ASSERT_TRUE(a.converged());
    ASSERT_EQ(a.stages_.back().mode_, Mode::Feasible);
    ASSERT_EQ(a.warm_.x().size(), 1);
    ASSERT_NEAR(a.warm_.x()[0], std::log(5.0), 1e-6);

    // Fixture guard: instance B's own starting point is one a cold solve
    // cannot get anywhere from, so B converging below is evidence that its
    // starting point moved -- not that the problem is easy from anywhere.
    {
        auto cold_b = solve_pipeline_build_exp_nlp(1000.0);
        IpmSolver cold_ipm;
        quiet_ipm(cold_ipm);
        cold_ipm.options().common.threads = 1;
        SolveResult cold = cold_b->solve(cold_ipm);
        ASSERT_EQ(cold.stages_.back().status_, hven::SolveStatus::kNumericalError);
    }

    auto instance_b = solve_pipeline_build_exp_nlp(1000.0);
    IpmSolver ipm_b;
    quiet_ipm(ipm_b);
    ipm_b.options().common.threads = 1;

    SolveOptions seeded_opts;
    seeded_opts.set_warm(a);
    ASSERT_TRUE(seeded_opts.warm_duals_from_feasible_stage());
    SolveResult b = instance_b->solve(ipm_b, seeded_opts);

    EXPECT_TRUE(b.converged());
    EXPECT_NEAR(instance_b->active_variables_[0], std::log(5.0), 1e-6);

    // And it says which seeding it got: the primal, not the multipliers.
    const auto &notes = b.stages_.front().engine_notes_;
    const auto note = notes.find("warm_payload");
    ASSERT_NE(note, notes.end());
    EXPECT_NE(note->second.find("primal"), std::string::npos);
}

// The provenance set_warm() records belongs to the payload it was recorded
// for, not to the options value: overwriting warm= with a bare WarmStart
// afterwards leaves a payload that states nothing about where it came from,
// and it is taken as given.
TEST(SolvePipeline, WarmProvenanceDoesNotOutliveThePayloadItWasRecordedFor) {
    auto prob = solve_pipeline_build_tiny_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    SolveOptions feasible;
    feasible.mode = Mode::Feasible;
    SolveResult feasible_result = prob->solve(ipm, feasible);
    ASSERT_EQ(feasible_result.stages_.back().mode_, Mode::Feasible);

    SolveOptions opts;
    opts.set_warm(feasible_result);
    EXPECT_TRUE(opts.warm_duals_from_feasible_stage());

    // A different payload under the same options value: whatever was true of
    // the first one says nothing about this one.
    hven::WarmStart raw = feasible_result.warm_;
    opts.warm = &raw;
    EXPECT_FALSE(opts.warm_duals_from_feasible_stage());

    // Pointed back at the very payload set_warm() recorded, the record
    // applies again -- it was always a statement about that payload, and that
    // payload has not changed.
    opts.warm = &feasible_result.warm_;
    EXPECT_TRUE(opts.warm_duals_from_feasible_stage());
    opts.warm = nullptr;
    EXPECT_FALSE(opts.warm_duals_from_feasible_stage());
}

// An engine with no feasibility-only mode cannot run the presolve stage. The
// refusal belongs in the refusal matrix, before the latch and the
// transcription, and names both halves.
TEST(SolvePipeline, PresolveEngineWithoutFeasibleModeRefusesNamingBothParts) {
    auto prob = solve_pipeline_build_tiny_nlp();
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    EngineRef sqp_ref = &sqp;

    // Named explicitly as the presolve engine.
    {
        SolveOptions opts;
        opts.presolve_engine = &sqp_ref;
        try {
            prob->solve(&ipm, opts);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            const std::string what = e.what();
            EXPECT_NE(what.find("presolve="), std::string::npos);
            EXPECT_NE(what.find("SqpSolver"), std::string::npos);
        }
    }
    // Inherited from the main engine by presolve=true.
    {
        SolveOptions opts;
        opts.presolve = true;
        try {
            prob->solve(sqp_ref, opts);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            const std::string what = e.what();
            EXPECT_NE(what.find("presolve="), std::string::npos);
            EXPECT_NE(what.find("SqpSolver"), std::string::npos);
        }
    }
    // And eagerly, at the call that stages a batched job.
    {
        SolveOptions opts;
        opts.presolve = true;
        EXPECT_THROW(prob->set_jet_job(sqp_ref, opts), std::invalid_argument);
    }
}

// Two contradictory equality rows on x0: an infeasible problem exits without
// usable prices, so the engine drops the multipliers and the warm export and
// says so in the stage note.
TEST(SolvePipeline, MultipliersDroppedOnInfeasibleExit) {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;

    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_num_partitions(1);
    prob->set_vars(Eigen::VectorXd::Zero(2));
    {
        auto args = Arguments<1>();
        auto x1 = args.coeff<0>();
        prob->add_objective(GenericFunction<-1, 1>(x1 * x1), (Eigen::VectorXi(1) << 1).finished());
    }
    {
        auto args = Arguments<1>();
        auto x0 = args.coeff<0>();
        prob->add_equal_con(GenericFunction<-1, -1>(x0), (Eigen::VectorXi(1) << 0).finished());
    }
    {
        auto args = Arguments<1>();
        auto x0 = args.coeff<0>();
        prob->add_equal_con(GenericFunction<-1, -1>(x0 - 1.0),
                            (Eigen::VectorXi(1) << 0).finished());
    }

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    SolveResult result = prob->solve(&ipm);
    EXPECT_FALSE(result.converged());
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    ASSERT_EQ(result.status_, hven::SolveStatus::kInfeasible);
    EXPECT_EQ(result.eq_lmults_.size(), 0);
    EXPECT_EQ(result.iq_lmults_.size(), 0);
    EXPECT_EQ(result.bound_lmults_.size(), 0);
    EXPECT_TRUE(result.warm_.empty());
    EXPECT_NE(stage.engine_notes_.find("multipliers"), stage.engine_notes_.end());
}

// A stage stopped by the engine's iteration callback ends the solve: no later
// stage runs, whether a presolve stage, a main stage with a polish stage
// waiting, or an adaptive-mesh main stage is the one interrupted.
TEST(SolvePipeline, InterruptedStageEndsTheSolve) {
    auto stop_at_first = [](IpmSolver &ipm) {
        ipm.engine().set_iteration_callback(
            [](const hven::IterationEvent &) { return hven::CallbackAction::kStop; });
    };

    // Presolve interrupted: the main and polish stages never start.
    {
        auto prob = solve_pipeline_build_tiny_nlp();
        IpmSolver ipm;
        quiet_ipm(ipm);
        ipm.options().common.threads = 1;
        stop_at_first(ipm);
        SolveOptions opts;
        opts.presolve = true;
        SolveResult result = prob->solve(&ipm, opts);
        ASSERT_EQ(result.stages_.size(), 1u);
        EXPECT_EQ(result.stages_.front().role_, "presolve");
        EXPECT_EQ(result.status_, hven::SolveStatus::kInterrupted);
    }

    // Main interrupted with a polish stage configured: the polish stage never
    // starts.
    {
        auto prob = solve_pipeline_build_tiny_nlp();
        IpmSolver ipm;
        quiet_ipm(ipm);
        ipm.options().common.threads = 1;
        stop_at_first(ipm);
        SqpSolver sqp;
        sqp.options().common.verbosity = hven::Verbosity::kSilent;
        sqp.options().common.threads = 1;
        EngineRef polish_ref = &sqp;
        SolveOptions opts;
        opts.polish = &polish_ref;
        SolveResult result = prob->solve(&ipm, opts);
        ASSERT_EQ(result.stages_.size(), 1u);
        EXPECT_EQ(result.stages_.front().role_, "main");
        EXPECT_EQ(result.status_, hven::SolveStatus::kInterrupted);
    }

    // Adaptive mesh interrupted: the mesh loop does not start another main
    // stage.
    {
        auto phase = TychoTest::make_brach_phase(50, 8);
        phase->print_mesh_info_ = false;
        phase->set_adaptive_mesh(true);
        phase->set_mesh_tol(1e-7);
        phase->set_max_mesh_iters(4);
        IpmSolver ipm;
        quiet_ipm(ipm);
        ipm.options().common.threads = 1;
        stop_at_first(ipm);
        SolveResult result = phase->solve(&ipm);
        ASSERT_EQ(result.stages_.size(), 1u);
        EXPECT_EQ(result.stages_.front().role_, "main");
        EXPECT_EQ(result.status_, hven::SolveStatus::kInterrupted);
    }
}

// The adaptive mesh loop stops on a main stage that ends kTimeLimit, whatever
// mesh_abort_status is, leaving the mesh state cleared.
TEST(SolvePipeline, MeshLoopStopsOnTimeLimit) {
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_num_partitions(1);
    phase->set_adaptive_mesh(true);
    phase->set_mesh_tol(1e-7);
    phase->set_max_mesh_iters(4);
    phase->mesh_converged_ = true;
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.time_limit_seconds = 1e-9;

    SolveResult result = phase->solve(&ipm);
    ASSERT_EQ(result.stages_.size(), 1u);
    EXPECT_EQ(result.stages_.front().role_, "main");
    EXPECT_EQ(result.stages_.front().status_, hven::SolveStatus::kTimeLimit);
    EXPECT_EQ(result.status_, hven::SolveStatus::kTimeLimit);
    EXPECT_FALSE(phase->mesh_converged_);
    EXPECT_TRUE(phase->get_mesh_iters().empty());
}

// The adaptive mesh loop stops on a main-stage status at least as severe as
// mesh_abort_status_; with the default it continues after an iteration limit.
TEST(SolvePipeline, MeshLoopStopsOnSeverity) {
    auto build_phase = []() {
        auto phase = TychoTest::make_brach_phase(50, 8);
        phase->print_mesh_info_ = false;
        phase->set_adaptive_mesh(true);
        phase->set_mesh_tol(1e-7);
        phase->set_max_mesh_iters(2);
        return phase;
    };

    // An iteration-limit main stage aborts the loop when that is the abort
    // severity: exactly one main stage runs.
    {
        auto phase = build_phase();
        phase->mesh_abort_status_ = hven::SolveStatus::kIterationLimit;
        IpmSolver ipm;
        quiet_ipm(ipm);
        ipm.options().common.threads = 1;
        ipm.options().common.max_iterations = 1;
        SolveResult result = phase->solve(&ipm);
        ASSERT_EQ(result.stages_.size(), 1u);
        EXPECT_EQ(result.stages_.front().role_, "main");
        EXPECT_EQ(result.status_, hven::SolveStatus::kIterationLimit);
    }

    // The default abort severity is higher than an iteration limit, so the loop
    // takes another mesh iteration and runs another main stage.
    {
        auto phase = build_phase();
        phase->force_one_mesh_iter_ = true;
        ASSERT_EQ(phase->mesh_abort_status_, hven::SolveStatus::kDiverging);
        IpmSolver ipm;
        quiet_ipm(ipm);
        ipm.options().common.threads = 1;
        ipm.options().common.max_iterations = 1;
        SolveResult result = phase->solve(&ipm);
        EXPECT_GT(result.stages_.size(), 1u);
        EXPECT_EQ(result.stages_.front().role_, "main");
        EXPECT_EQ(result.stages_.front().status_, hven::SolveStatus::kIterationLimit);
    }
}

// A mesh check that throws hven::EvaluationError ends the refinement loop
// without failing solve(): the last main stage keeps its status, carries the
// note with the error's text, and the public converged flag stays false.
TEST(SolvePipeline, MeshCheckEvaluationErrorEndsRefinementWithStageStatus) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag);
    phase->mesh_converged_ = true;
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    solve_pipeline_arm_mesh_check_throw(ipm, flag, 1);

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm));
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    EXPECT_EQ(stage.status_, hven::SolveStatus::kOptimal);
    EXPECT_EQ(result.status_, stage.status_);
    ASSERT_EQ(stage.engine_notes_.count("mesh_check"), 1u);
    const std::string &note = stage.engine_notes_.at("mesh_check");
    EXPECT_EQ(note.rfind("the mesh check could not integrate the trajectory, so refinement "
                         "stopped: ",
                         0),
              0u)
        << note;
    EXPECT_NE(note.find("mesh check dynamics unavailable"), std::string::npos) << note;
    EXPECT_FALSE(phase->mesh_converged_);
}

// A mesh check that throws anything other than hven::EvaluationError still
// leaves solve().
TEST(SolvePipeline, MeshCheckInvalidArgumentLeavesSolve) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag);
    phase->mesh_converged_ = true;
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    solve_pipeline_arm_mesh_check_throw(ipm, flag, 2);

    try {
        phase->solve(&ipm);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("mesh check dynamics invalid argument"),
                  std::string::npos);
    }
    EXPECT_GT(flag->converged_iterations.load(), 0);
    EXPECT_FALSE(phase->mesh_converged_);
}

// An iteration-limit main stage ends without a solution. A mesh check that
// throws std::invalid_argument then ends the loop instead of the solve.
TEST(SolvePipeline, MeshCheckInvalidArgumentAfterIterationLimitEndsRefinement) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    phase->mesh_converged_ = true;
    flag->arm_on_accept.store(true);
    flag->accept_throw_mode.store(2);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm));
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    EXPECT_EQ(stage.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_EQ(result.status_, stage.status_);
    ASSERT_EQ(stage.engine_notes_.count("mesh_check"), 1u);
    const std::string &note = stage.engine_notes_.at("mesh_check");
    EXPECT_EQ(note.rfind("the stage ended without a solution, so its trajectory could not be "
                         "used for the mesh: ",
                         0),
              0u)
        << note;
    EXPECT_FALSE(phase->mesh_converged_);
}

// A mesh check that throws after an unsolved stage leaves the polish stage
// running: the check changes neither the mesh nor the transcription.
TEST(SolvePipeline, MeshCheckErrorAfterUnsolvedStageStillRunsPolish) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    phase->mesh_converged_ = true;
    flag->arm_on_accept.store(true);
    flag->accept_throw_mode.store(2);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;
    IpmSolver polish;
    quiet_ipm(polish);
    polish.options().common.threads = 1;
    EngineRef polish_ref = &polish;
    SolveOptions opts;
    opts.polish = &polish_ref;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm, opts));
    ASSERT_GE(result.stages_.size(), 2u);
    EXPECT_EQ(result.stages_.front().role_, "main");
    EXPECT_EQ(result.stages_.front().status_, hven::SolveStatus::kIterationLimit);
    ASSERT_EQ(result.stages_.front().engine_notes_.count("mesh_check"), 1u);
    EXPECT_EQ(result.stages_.back().role_, "polish");
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.stages_.back().status_));
}

// A mesh update that throws after an unsolved stage ends the loop with the
// mesh-check note instead of escaping solve().
TEST(SolvePipeline, MeshUpdateErrorAfterUnsolvedStageEndsRefinementWithNote) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    phase->force_one_mesh_iter_ = true;
    flag->update_throw_mode.store(2);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm));
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    EXPECT_EQ(stage.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_EQ(result.status_, stage.status_);
    ASSERT_EQ(stage.engine_notes_.count("mesh_check"), 1u);
    const std::string &note = stage.engine_notes_.at("mesh_check");
    EXPECT_EQ(note.rfind("the stage ended without a solution, so its trajectory could not be "
                         "used for the mesh: ",
                         0),
              0u)
        << note;
    EXPECT_NE(note.find("mesh update failed"), std::string::npos) << note;
    EXPECT_FALSE(phase->mesh_converged_);
}

// A mesh check that throws a type outside std::logic_error and
// std::runtime_error leaves solve() with that type, even after a stage that
// ended at its iteration limit.
TEST(SolvePipeline, MeshCheckUncaughtExceptionLeavesSolve) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    flag->arm_on_accept.store(true);
    flag->accept_throw_mode.store(3);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;

    try {
        phase->solve(&ipm);
        FAIL() << "expected SolvePipelineMeshCheckUncaughtError";
    } catch (const SolvePipelineMeshCheckUncaughtError &) {
    } catch (const std::exception &e) {
        FAIL() << "wrong exception type: " << e.what();
    }
}

// A re-transcription error after a mesh update that followed an unsolved stage
// ends the loop with the mesh-check note instead of escaping solve().
TEST(SolvePipeline, RetranscriptionErrorAfterUnsolvedStageEndsRefinement) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    phase->force_one_mesh_iter_ = true;
    flag->arm_retranscription_throw.store(true);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm));
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    EXPECT_EQ(stage.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_EQ(result.status_, stage.status_);
    ASSERT_EQ(stage.engine_notes_.count("mesh_check"), 1u);
    const std::string &note = stage.engine_notes_.at("mesh_check");
    EXPECT_EQ(note.rfind("the stage ended without a solution, so its trajectory could not be "
                         "used for the mesh: ",
                         0),
              0u)
        << note;
    EXPECT_NE(note.find("re-transcription after mesh update failed"), std::string::npos) << note;
}

// The same re-transcription error with a polish engine: solve() returns, the
// polish stage does not run, and the last stage says why.
TEST(SolvePipeline, RetranscriptionErrorAfterUnsolvedStageSkipsPolish) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    phase->force_one_mesh_iter_ = true;
    flag->arm_retranscription_throw.store(true);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;
    IpmSolver polish;
    quiet_ipm(polish);
    polish.options().common.threads = 1;
    EngineRef polish_ref = &polish;
    SolveOptions opts;
    opts.polish = &polish_ref;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm, opts));
    ASSERT_FALSE(result.stages_.empty());
    for (const auto &stage : result.stages_) {
        EXPECT_NE(stage.role_, "polish");
    }
    const auto &stage = result.stages_.back();
    EXPECT_EQ(stage.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_EQ(result.status_, stage.status_);
    ASSERT_EQ(stage.engine_notes_.count("mesh_check"), 1u);
    ASSERT_EQ(stage.engine_notes_.count("polish"), 1u);
    EXPECT_EQ(stage.engine_notes_.at("polish"),
              "the polish stage did not run, because the mesh update or re-transcription "
              "after a stage without a solution failed.");
}

// A forced refinement after a passed check clears the converged flag even when
// the following main stage ends at its iteration limit.
TEST(SolvePipeline, ForcedMeshIterationClearsConvergedFlagOnNextStageFailure) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag);
    phase->force_one_mesh_iter_ = true;
    phase->mesh_abort_status_ = hven::SolveStatus::kIterationLimit;
    flag->rough_after_update.store(true);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm));
    ASSERT_FALSE(result.stages_.empty());
    EXPECT_EQ(result.stages_.front().status_, hven::SolveStatus::kOptimal);
    EXPECT_EQ(result.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_FALSE(phase->mesh_converged_);
}

// A second solve whose first main stage aborts clears the mesh flags on every
// adaptive phase, not only on the problem-level flag.
TEST(SolvePipeline, TwoPhaseSecondSolveAbortClearsBothPhaseMeshFlags) {
    auto phase0 = TychoTest::make_brach_phase(50, 8);
    auto phase1 = TychoTest::make_brach_phase(50, 8);
    OptimalControlProblemBase ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);
    ocp.print_mesh_info_ = false;
    ocp.set_adaptive_mesh(true, true);
    ocp.set_mesh_tol(1e9);
    ocp.set_max_mesh_iters(2);
    phase0->print_mesh_info_ = false;
    phase1->print_mesh_info_ = false;
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    SolveResult first = ocp.solve(&ipm);
    ASSERT_TRUE(first.converged());
    ASSERT_TRUE(phase0->mesh_converged_);
    ASSERT_TRUE(phase1->mesh_converged_);

    solve_pipeline_load_rough_brach_guess(phase0);
    solve_pipeline_load_rough_brach_guess(phase1);
    ocp.mesh_abort_status_ = hven::SolveStatus::kIterationLimit;
    ipm.options().common.max_iterations = 1;
    SolveResult second = ocp.solve(&ipm);
    EXPECT_EQ(second.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_FALSE(phase0->mesh_converged_);
    EXPECT_FALSE(phase1->mesh_converged_);
}

// A new solve clears the mesh state left by an earlier solve even when its
// first main stage aborts before any mesh check runs.
TEST(SolvePipeline, SecondSolveResetsMeshStateWhenFirstMainStageAborts) {
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_adaptive_mesh(true);
    phase->set_mesh_tol(1e-4);
    phase->set_max_mesh_iters(5);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    SolveResult first = phase->solve(&ipm, {.presolve = true});
    ASSERT_TRUE(first.converged());
    ASSERT_TRUE(phase->mesh_converged_);
    ASSERT_FALSE(phase->get_mesh_iters().empty());

    solve_pipeline_load_rough_brach_guess(phase);
    phase->mesh_abort_status_ = hven::SolveStatus::kIterationLimit;
    ipm.options().common.max_iterations = 1;
    SolveResult second = phase->solve(&ipm);
    EXPECT_EQ(second.status_, hven::SolveStatus::kIterationLimit);
    EXPECT_FALSE(phase->mesh_converged_);
    EXPECT_TRUE(phase->get_mesh_iters().empty());
}

// SQP reports constraint row values, so an adaptive-mesh solve can estimate
// mesh error and run its mesh loop.
TEST(SolvePipeline, AdaptiveMeshRunsWithSqp) {
    auto phase = TychoTest::make_brach_phase(50, 8);
    phase->print_mesh_info_ = false;
    phase->set_adaptive_mesh(true);
    phase->set_mesh_tol(1e-7);
    phase->set_max_mesh_iters(2);
    phase->force_one_mesh_iter_ = true;
    phase->transcribe();
    ASSERT_TRUE(phase->problem_);
    const int coarse_variables = phase->problem_->num_variables();

    SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&sqp));
    ASSERT_FALSE(result.stages_.empty());
    EXPECT_EQ(result.stages_.front().role_, "main");
    EXPECT_EQ(result.stages_.front().engine_name_, "SqpSolver");
    EXPECT_GT(result.stages_.size(), 1u);
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.stages_.back().status_));
    ASSERT_TRUE(phase->problem_);
    EXPECT_NE(phase->problem_->num_variables(), coarse_variables);
}

// A transcription refused after it has rewritten a phase's row count must not
// leave the old link constraint values readable under the new layout.
TEST(SolvePipeline, RefusedRetranscriptionInvalidatesStoredLinkValues) {
    auto phase0 = solve_pipeline_make_probe_phase();
    auto phase1 = solve_pipeline_make_probe_phase();
    OptimalControlProblemBase ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);
    Eigen::VectorXi idx(1);
    idx << 0;
    const int link_index = ocp.add_direct_link_equal_con(
        0, PhaseRegionFlags::Front, idx, 1, PhaseRegionFlags::Front, idx, ScaleModes::AUTO);
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    SolveResult good = ocp.solve(&ipm);
    ASSERT_TRUE(good.converged());
    ASSERT_TRUE(ocp.post_opt_info_valid_);
    ASSERT_NO_THROW((void)ocp.return_link_equal_con_vals(link_index));

    Eigen::VectorXi back_idx(1);
    back_idx << 1;
    Eigen::VectorXd back_val(1);
    back_val << 1.0;
    phase0->add_boundary_value(PhaseRegionFlags::Back, back_idx, back_val, ScaleModes::AUTO);
    phase1->add_lower_var_bound(PhaseRegionFlags::Front, idx, 5.0);
    phase1->add_upper_var_bound(PhaseRegionFlags::Front, idx, 2.0);

    EXPECT_THROW(ocp.solve(&ipm), std::invalid_argument);
    EXPECT_THROW((void)ocp.return_link_equal_con_vals(link_index), std::invalid_argument);
}

// A transcription that throws in check_functions() after an adaptive solve
// leaves the solved layout and its multipliers readable.
TEST(SolvePipeline, FailedCheckTranscriptionKeepsSolvedMultipliersSinglePhase) {
    auto phase = solve_pipeline_make_static_param_brach_phase();
    phase->transcribe();
    ASSERT_TRUE(phase->problem_);
    const int coarse_vars = phase->problem_->num_variables();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SolveResult result = phase->solve(&ipm);
    ASSERT_TRUE(result.converged());
    ASSERT_EQ(result.phases_.size(), 1u);
    ASSERT_GE(result.stages_.size(), 2u);
    ASSERT_TRUE(phase->problem_);
    EXPECT_NE(phase->problem_->num_variables(), coarse_vars);

    const int solved_vars = phase->problem_->num_variables();
    const auto before_lmults = phase->return_equal_con_lmults(0);
    const auto before_vals = phase->return_equal_con_vals(0);
    ASSERT_FALSE(before_lmults.empty());

    Eigen::VectorXd one_param(1);
    one_param << 0.0;
    phase->set_static_params(one_param);
    EXPECT_THROW(phase->transcribe(), std::invalid_argument);

    ASSERT_TRUE(phase->problem_);
    EXPECT_EQ(phase->problem_->num_variables(), solved_vars);
    const auto after_lmults = phase->return_equal_con_lmults(0);
    const auto after_vals = phase->return_equal_con_vals(0);
    ASSERT_EQ(after_lmults.size(), before_lmults.size());
    ASSERT_EQ(after_vals.size(), before_vals.size());
    for (std::size_t i = 0; i < after_lmults.size(); ++i) {
        EXPECT_EQ(after_lmults[i].size(), before_lmults[i].size());
        EXPECT_EQ(after_vals[i].size(), before_vals[i].size());
    }
}

// The same for a two-phase problem: a transcription that throws in
// check_functions() leaves both phases' solved layout and multipliers readable.
TEST(SolvePipeline, FailedCheckRetranscriptionKeepsSolvedMultipliersMultiPhase) {
    auto phase0 = solve_pipeline_make_static_param_brach_phase();
    auto phase1 = solve_pipeline_make_static_param_brach_phase();
    OptimalControlProblemBase ocp;
    ocp.add_phase(phase0);
    ocp.add_phase(phase1);
    ocp.print_mesh_info_ = false;
    ocp.set_adaptive_mesh(true, true);
    ocp.set_mesh_tol(1e-7);
    ocp.set_max_mesh_iters(2);
    ocp.transcribe();
    ASSERT_TRUE(ocp.problem_);
    const int coarse_vars = ocp.problem_->num_variables();

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    SolveResult result = ocp.solve(&ipm);
    ASSERT_TRUE(result.converged());
    ASSERT_EQ(result.phases_.size(), 2u);
    ASSERT_GE(result.stages_.size(), 2u);
    ASSERT_TRUE(ocp.problem_);
    EXPECT_NE(ocp.problem_->num_variables(), coarse_vars);

    const int solved_vars = ocp.problem_->num_variables();
    const auto before0 = phase0->return_equal_con_lmults(0);
    const auto before1 = phase1->return_equal_con_lmults(0);
    ASSERT_FALSE(before0.empty());
    ASSERT_FALSE(before1.empty());

    Eigen::VectorXd one_param(1);
    one_param << 0.0;
    phase0->set_static_params(one_param);
    EXPECT_THROW(ocp.transcribe(), std::invalid_argument);

    ASSERT_TRUE(ocp.problem_);
    EXPECT_EQ(ocp.problem_->num_variables(), solved_vars);
    EXPECT_EQ(ocp.last_result().phases_.size(), 2u);
    const auto after0 = phase0->return_equal_con_lmults(0);
    const auto after1 = phase1->return_equal_con_lmults(0);
    ASSERT_EQ(after0.size(), before0.size());
    ASSERT_EQ(after1.size(), before1.size());
    for (std::size_t i = 0; i < after0.size(); ++i) {
        EXPECT_EQ(after0[i].size(), before0[i].size());
    }
    for (std::size_t i = 0; i < after1.size(); ++i) {
        EXPECT_EQ(after1[i].size(), before1[i].size());
    }
}

// A scaling refusal in the re-transcription after a mesh update ends the mesh
// loop without touching the solved layout or its multiplier slices.
TEST(SolvePipeline, ScalingErrorAfterMeshUpdateKeepsSolvedLayout) {
    auto flag = std::make_shared<SolvePipelineMeshCheckFlag>();
    auto phase = solve_pipeline_make_mesh_check_phase(flag, /*rough_start=*/true);
    phase->set_auto_scaling(true);
    phase->force_one_mesh_iter_ = true;
    auto constraint = [flag](const auto * /*self*/, const auto &x, auto &fx) {
        if (flag->throw_in_constraint.load()) {
            throw std::invalid_argument("constraint scaling unavailable");
        }
        fx[0] = x[0] - 100.0;
    };
    using ConstraintFn = decltype(constraint);
    Eigen::VectorXi path_idx(1);
    path_idx << 0;
    phase->add_inequal_con(
        PhaseRegionFlags::Path,
        tycho::vf::GenericFunction<-1, -1>(
            tycho::vf::LambdaFunction<-1, -1, ConstraintFn>(
                tycho::vf::InputOutputSize<-1, -1>{1, 1}, constraint)),
        path_idx, ScaleModes::AUTO);
    flag->arm_constraint_throw.store(true);

    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().common.max_iterations = 1;

    SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm));
    ASSERT_EQ(result.stages_.size(), 1u);
    EXPECT_EQ(result.stages_.front().role_, "main");
    EXPECT_EQ(result.stages_.front().status_, hven::SolveStatus::kIterationLimit);
    EXPECT_EQ(result.status_, hven::SolveStatus::kIterationLimit);
    ASSERT_EQ(result.stages_.front().engine_notes_.count("mesh_check"), 1u);
    ASSERT_EQ(result.phases_.size(), 1u);
    EXPECT_EQ(result.phases_[0].eq_count_, result.eq_lmults_.size());
    EXPECT_EQ(result.phases_[0].eq_lmults_.size(), result.eq_lmults_.size());
}

// A new transcription clears the post-optimality state of a phase, whether
// the phase is standalone or belongs to an OptimalControlProblem.
TEST(SolvePipeline, RetranscriptionClearsPostOptimalData) {
    IpmSolver ipm;
    quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    // Standalone phase.
    {
        auto phase = TychoTest::make_brach_phase(50, 8);
        phase->print_mesh_info_ = false;
        SolveResult result = phase->solve(&ipm);
        ASSERT_TRUE(result.converged());
        ASSERT_NO_THROW((void)phase->return_equal_con_lmults(0));
        phase->transcribe();
        try {
            (void)phase->return_equal_con_lmults(0);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_NE(std::string(e.what()).find("No multipliers to return"), std::string::npos);
        }
    }

    // Phase inside an OptimalControlProblem.
    {
        auto phase = TychoTest::make_brach_phase(50, 8);
        phase->print_mesh_info_ = false;
        OptimalControlProblemBase ocp;
        ocp.add_phase(phase);
        SolveResult result = ocp.solve(&ipm);
        ASSERT_TRUE(result.converged());
        ASSERT_NO_THROW((void)phase->return_equal_con_lmults(0));
        ocp.transcribe();
        try {
            (void)phase->return_equal_con_lmults(0);
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_NE(std::string(e.what()).find("No multipliers to return"), std::string::npos);
        }
    }
}
