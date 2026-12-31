///////////////////////////////////////////////////////////////////////////////
// Evaluation-exception handling: hven::EvaluationError at a trial point is a
// rejected trial, and at the start point it is reported as a failed start. Any
// other exception from the model propagates out of solve() unchanged and leaves
// the engine usable.
///////////////////////////////////////////////////////////////////////////////

#include "solver_test_utils.h"

#include "tycho/detail/solvers_vf/optimization_problem.h"

#include <hven/core/errors.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include <Eigen/Core>

using tycho::solvers::OptimizationProblem;

namespace {

// Scalar/SuperScalar-safe threshold test: the FD derivative modes may
// instantiate compute_impl with an Eigen::Array Scalar, where operator> yields
// an array expression rather than a bool.
inline bool eval_except_above(double v, double t) { return v > t; }
template <int W> inline bool eval_except_above(const Eigen::Array<double, W, 1> &v, double t) {
    return (v > t).any();
}

// Objective x^2 whose evaluation throws for x above a threshold, for at most
// a fixed number of evaluations — the analog of a transient excursion past an
// interpolation-table domain edge. The budget makes tests deterministic
// without depending on line-search geometry: after `throw_budget` throwing
// evaluations, the domain "heals" and every evaluation succeeds.
struct EvalExceptGuardedSquare
    : tycho::vf::VectorFunction<EvalExceptGuardedSquare, 1, 1,
                                tycho::vf::DenseDerivativeMode::FDiffFwd,
                                tycho::vf::DenseDerivativeMode::FDiffFwd> {
    using Base = tycho::vf::VectorFunction<EvalExceptGuardedSquare, 1, 1,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    double threshold_;
    std::shared_ptr<std::atomic<int>> throws_left_;
    bool throw_logic_error_;

    EvalExceptGuardedSquare(double threshold, int throw_budget, bool throw_logic_error = false)
        : threshold_(threshold), throws_left_(std::make_shared<std::atomic<int>>(throw_budget)),
          throw_logic_error_(throw_logic_error) {}

    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        VecRef<OutType> fx = fx_.const_cast_derived();
        if (eval_except_above(x[0], threshold_) && throws_left_->fetch_sub(1) > 0) {
            if (throw_logic_error_) {
                throw std::logic_error("user");
            }
            throw hven::EvaluationError("trial point outside evaluation domain");
        }
        fx[0] = x[0] * x[0];
    }
};

// min f(x) s.t. x - 1 = 0 from x0 = 0, with f the guarded square above. The
// full Newton step targets x = 1, which lies past the 0.1 threshold, so early
// line-search rungs evaluate in the throwing region while the committed start
// point (and its FD stencil) stay safely below it.
std::unique_ptr<OptimizationProblem> build_eval_except_nlp(int throw_budget,
                                                           bool throw_logic_error = false) {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.0));
    prob->add_objective(
        GenericFunction<-1, 1>(EvalExceptGuardedSquare(0.1, throw_budget, throw_logic_error)),
        (Eigen::VectorXi(1) << 0).finished());
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_equal_con(GenericFunction<-1, -1>(x - 1.0), (Eigen::VectorXi(1) << 0).finished());
    }
    return prob;
}

} // namespace

// One rejected trial is absorbed and the solve reaches the constrained optimum.
TEST(EvalExceptionRecovery, ThrowingRungIsRejectedNotFatal) {
    auto prob = build_eval_except_nlp(1);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    auto r = prob->solve(&ipm);
    EXPECT_EQ(r.status_, hven::SolveStatus::kOptimal);
    EXPECT_NEAR(r.objective(), 1.0, 1e-6);

    ASSERT_FALSE(r.stages_.empty());
    const auto &stage = r.stages_.back();
    ASSERT_EQ(stage.engine_details_.count("evaluation_errors"), 1u);
    EXPECT_GE(stage.engine_details_.at("evaluation_errors"), 1.0);
    ASSERT_EQ(stage.engine_notes_.count("last_evaluation_error"), 1u);
    EXPECT_NE(stage.engine_notes_.at("last_evaluation_error")
                  .find("trial point outside evaluation domain"),
              std::string::npos)
        << stage.engine_notes_.at("last_evaluation_error");
}

// An EvaluationError at the start point is reported as a failed start: the
// stage ends kNumericalError with stop reason kNonFiniteStart, the objective is
// NaN, and the start point is returned with no multipliers or warm start.
TEST(EvalExceptionRecovery, AnUnevaluableStartIsReported) {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;
    auto prob = std::make_unique<OptimizationProblem>();
    prob->set_vars(Eigen::VectorXd::Constant(1, 5.0)); // above threshold from the start
    prob->add_objective(GenericFunction<-1, 1>(EvalExceptGuardedSquare(0.1, 1 << 20)),
                        (Eigen::VectorXi(1) << 0).finished());
    {
        auto args = Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_equal_con(GenericFunction<-1, -1>(x - 1.0), (Eigen::VectorXi(1) << 0).finished());
    }

    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    tycho::solvers::SolveResult r;
    ASSERT_NO_THROW(r = prob->solve(&ipm));

    EXPECT_EQ(r.status_, hven::SolveStatus::kNumericalError);
    ASSERT_FALSE(r.stages_.empty());
    const auto &stage = r.stages_.back();
    EXPECT_EQ(stage.stop_reason_, hven::StopReason::kNonFiniteStart);
    EXPECT_NE(stage.message_.find("trial point outside evaluation domain"), std::string::npos)
        << stage.message_;
    EXPECT_TRUE(std::isnan(r.objective()));
    ASSERT_EQ(prob->return_vars().size(), 1);
    EXPECT_DOUBLE_EQ(prob->return_vars()[0], 5.0);
    EXPECT_EQ(r.eq_lmults_.size(), 0);
    EXPECT_EQ(r.iq_lmults_.size(), 0);
    EXPECT_EQ(r.bound_lmults_.size(), 0);
    EXPECT_TRUE(r.warm_.empty());
    EXPECT_EQ(stage.engine_notes_.count("multipliers"), 1u);
}

// Under the classic preset every trial step fails evaluation and no
// restoration is configured, so the stage ends kNumericalError with stop
// reason kEvaluationFailure and drops the multipliers.
TEST(EvalExceptionRecovery, ExhaustionWithoutRestorationIsReported) {
    auto prob = build_eval_except_nlp(1 << 20); // effectively unlimited throws
    tycho::solvers::IpmSolver ipm;
    ipm.options() = hven::ipm_preset("classic");
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    tycho::solvers::SolveResult r;
    ASSERT_NO_THROW(r = prob->solve(&ipm));

    EXPECT_EQ(r.status_, hven::SolveStatus::kNumericalError);
    ASSERT_FALSE(r.stages_.empty());
    const auto &stage = r.stages_.back();
    EXPECT_EQ(stage.stop_reason_, hven::StopReason::kEvaluationFailure);
    EXPECT_NE(stage.message_.find("could not be evaluated at any trial step"), std::string::npos)
        << stage.message_;
    EXPECT_NE(stage.message_.find("trial point outside evaluation domain"), std::string::npos)
        << stage.message_;
    ASSERT_EQ(prob->return_vars().size(), 1);
    EXPECT_TRUE(prob->return_vars().allFinite());
    EXPECT_EQ(r.eq_lmults_.size(), 0);
    EXPECT_EQ(r.iq_lmults_.size(), 0);
    EXPECT_EQ(r.bound_lmults_.size(), 0);
    EXPECT_EQ(stage.engine_notes_.count("multipliers"), 1u);
}

// A clean solve reports no evaluation diagnostics, and a subsequent solve on
// the same engine and problem starts without the previous solve's diagnostics.
TEST(EvalExceptionRecovery, DiagnosticsResetBetweenSolves) {
    auto clean = build_eval_except_nlp(0);
    tycho::solvers::IpmSolver ipm_clean;
    TychoTest::quiet_ipm(ipm_clean);
    ipm_clean.options().common.threads = 1;
    auto clean_result = clean->solve(&ipm_clean);
    EXPECT_EQ(clean_result.status_, hven::SolveStatus::kOptimal);
    ASSERT_FALSE(clean_result.stages_.empty());
    EXPECT_EQ(clean_result.stages_.back().engine_details_.count("evaluation_errors"), 0u);
    EXPECT_EQ(clean_result.stages_.back().engine_notes_.count("last_evaluation_error"), 0u);

    auto rescued = build_eval_except_nlp(1);
    tycho::solvers::IpmSolver ipm_rescued;
    TychoTest::quiet_ipm(ipm_rescued);
    ipm_rescued.options().common.threads = 1;
    auto rescued_result = rescued->solve(&ipm_rescued);
    EXPECT_EQ(rescued_result.status_, hven::SolveStatus::kOptimal);
    ASSERT_FALSE(rescued_result.stages_.empty());
    EXPECT_EQ(rescued_result.stages_.back().engine_details_.count("evaluation_errors"), 1u);
    EXPECT_EQ(rescued_result.stages_.back().engine_notes_.count("last_evaluation_error"), 1u);

    auto again_result = rescued->solve(&ipm_rescued);
    EXPECT_EQ(again_result.status_, hven::SolveStatus::kOptimal);
    ASSERT_FALSE(again_result.stages_.empty());
    EXPECT_EQ(again_result.stages_.back().engine_details_.count("evaluation_errors"), 0u);
    EXPECT_EQ(again_result.stages_.back().engine_notes_.count("last_evaluation_error"), 0u);
}

// Any exception other than hven::EvaluationError propagates unchanged, and the
// engine remains usable for a later clean solve.
TEST(EvalExceptionRecovery, AnotherExceptionLeavesSolveUnchanged) {
    {
        auto prob = build_eval_except_nlp(1 << 20, true);
        tycho::solvers::IpmSolver ipm;
        TychoTest::quiet_ipm(ipm);
        ipm.options().common.threads = 1;
        try {
            prob->solve(&ipm);
            FAIL() << "expected std::logic_error";
        } catch (const std::logic_error &e) {
            EXPECT_STREQ(e.what(), "user");
        }

        auto clean = build_eval_except_nlp(0);
        auto result = clean->solve(&ipm);
        EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    }
    {
        auto prob = build_eval_except_nlp(1 << 20, true);
        tycho::solvers::SqpSolver sqp;
        sqp.options().common.verbosity = hven::Verbosity::kSilent;
        sqp.options().common.threads = 1;
        try {
            prob->solve(&sqp);
            FAIL() << "expected std::logic_error";
        } catch (const std::logic_error &e) {
            EXPECT_STREQ(e.what(), "user");
        }

        auto clean = build_eval_except_nlp(0);
        auto result = clean->solve(&sqp);
        EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    }
}
