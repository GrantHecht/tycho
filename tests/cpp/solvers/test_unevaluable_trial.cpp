///////////////////////////////////////////////////////////////////////////////
// A model that cannot be evaluated at a trial point is a rejected step: an
// interpolation table queried outside its range, an integrator that blows up,
// a Kepler propagation with an unusable position, and a batch whose failure
// keeps the evaluation-error type and names the offending trajectory.
///////////////////////////////////////////////////////////////////////////////

#include "solver_test_utils.h"

#include <hven/core/errors.h>
#include <tycho/tycho.h>

#include <gtest/gtest.h>

#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace {

struct unevaluable_trial_blowup_ode_impl : tycho::oc::ODESize<1, 0, 0> {
    static auto Definition() {
        auto args = tycho::vf::Arguments<2>();
        auto x = args.coeff<0>();
        return x * x;
    }
};
BUILD_ODE_FROM_EXPRESSION(unevaluable_trial_blowup_ode, unevaluable_trial_blowup_ode_impl);

bool unevaluable_trial_mentions_trajectory(const std::string &message, int index) {
    const std::string spaced = "trajectory " + std::to_string(index);
    const std::string equals = "trajectory=" + std::to_string(index);
    return message.find(spaced) != std::string::npos || message.find(equals) != std::string::npos;
}

} // namespace

// A table on [0, 2] whose minimum is at 1.9. The values follow
// (t - 1.9)^2 - 0.048 * (t - 1.9)^4: the quartic makes the curvature at the
// start 0.1 small while the slope stays substantial, so the first Newton step
// lands far past the table's upper edge at 2.
TEST(UnevaluableTrial, ATableQueryOutsideItsRangeIsARejectedStep) {
    constexpr int n = 201;
    const Eigen::VectorXd ts = Eigen::VectorXd::LinSpaced(n, 0.0, 2.0);
    Eigen::VectorXd vs(n);
    for (int i = 0; i < n; ++i) {
        const double d = ts[i] - 1.9;
        vs[i] = d * d - 0.048 * d * d * d * d;
    }
    auto table = std::make_shared<tycho::oc::InterpTable1D>(ts, vs, tycho::InterpType::Cubic);

    auto prob = std::make_unique<tycho::solvers::OptimizationProblem>();
    prob->set_num_partitions(1);
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.1));
    {
        auto args = tycho::vf::Arguments<1>();
        prob->add_objective(tycho::vf::interp_scalar(table, args),
                            (Eigen::VectorXi(1) << 0).finished());
    }

    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    const tycho::solvers::SolveResult result = prob->solve(&ipm);
    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    ASSERT_EQ(stage.engine_details_.count("evaluation_errors"), 1u);
    EXPECT_GE(stage.engine_details_.at("evaluation_errors"), 1.0);
}

// The variable is x(0), and the equality constraint is x(1) = 5 for
// x' = x^2, whose solution is 5/6. From 0.5 the constraint's Newton step lands
// at 1.5, where the solution blows up before t = 1; the integration throws
// and the solver rejects that trial instead of failing.
TEST(UnevaluableTrial, AnIntegratorThatBlowsUpIsARejectedStep) {
    unevaluable_trial_blowup_ode ode;
    tycho::integrators::Integrator<unevaluable_trial_blowup_ode> integ(ode, tycho::IVPAlg::DOPRI87,
                                                                       0.01);

    auto prob = std::make_unique<tycho::solvers::OptimizationProblem>();
    prob->set_num_partitions(1);
    prob->set_vars(Eigen::VectorXd::Constant(1, 0.5));
    {
        auto args = tycho::vf::Arguments<1>();
        auto x = args.coeff<0>();
        prob->add_objective(tycho::vf::GenericFunction<-1, 1>(x * x),
                            (Eigen::VectorXi(1) << 0).finished());
    }
    {
        auto args = tycho::vf::Arguments<1>();
        auto x = args.coeff<0>();
        auto zero = tycho::vf::Constant<-1, 1>(1, Eigen::Matrix<double, 1, 1>::Constant(0.0));
        auto one = tycho::vf::Constant<-1, 1>(1, Eigen::Matrix<double, 1, 1>::Constant(1.0));
        auto arc_input = tycho::vf::StackedOutputs{x, zero, one};
        auto arc = integ.eval(arc_input);
        auto endpoint = arc.template coeff<0>();
        prob->add_equal_con(tycho::vf::GenericFunction<-1, -1>(endpoint - 5.0),
                            (Eigen::VectorXi(1) << 0).finished());
    }

    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    const tycho::solvers::SolveResult result = prob->solve(&ipm);
    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    ASSERT_EQ(prob->return_vars().size(), 1);
    EXPECT_NEAR(prob->return_vars()[0], 5.0 / 6.0, 1e-6);
    ASSERT_FALSE(result.stages_.empty());
    const auto &stage = result.stages_.back();
    ASSERT_EQ(stage.engine_details_.count("evaluation_errors"), 1u);
    EXPECT_GE(stage.engine_details_.at("evaluation_errors"), 1.0);
    const auto note = stage.engine_notes_.find("last_evaluation_error");
    ASSERT_NE(note, stage.engine_notes_.end());
    EXPECT_NE(note->second.find("finite"), std::string::npos) << note->second;
}

TEST(UnevaluableTrial, AKeplerPropagationWithoutAPositionIsRefused) {
    tycho::astro::KeplerPropagator propagator(398600.4418);
    Eigen::Matrix<double, 7, 1> input;
    input << 7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 100.0;
    Eigen::Matrix<double, 6, 1> output;

    Eigen::Matrix<double, 7, 1> nan_input = input;
    nan_input[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(propagator.compute(nan_input, output), hven::EvaluationError);

    Eigen::Matrix<double, 7, 1> zero_radius = input;
    zero_radius.head<3>().setZero();
    EXPECT_THROW(propagator.compute(zero_radius, output), hven::EvaluationError);
}

TEST(UnevaluableTrial, ABatchOfTrajectoriesKeepsTheErrorType) {
    unevaluable_trial_blowup_ode ode;
    using IntegratorType = tycho::integrators::Integrator<unevaluable_trial_blowup_ode>;
    using State = IntegratorType::IntegRet;

    for (bool vectorize : {false, true}) {
        IntegratorType integ(ode, tycho::IVPAlg::DOPRI87, 0.01);
        integ.set_abs_tol(1e-8);
        integ.set_rel_tol(1e-8);
        integ.vectorize_batch_calls_ = vectorize;

        std::vector<State> starts(3);
        starts[0] << 0.25, 0.0;
        starts[1] << 2.0, 0.0;
        starts[2] << 0.5, 0.0;
        const Eigen::VectorXd tfs = Eigen::VectorXd::Constant(3, 1.0);

        try {
            (void)integ.integrate(starts, tfs);
            FAIL() << "expected hven::EvaluationError (vectorize=" << vectorize << ")";
        } catch (const hven::EvaluationError &e) {
            const std::string message = e.what();
            EXPECT_TRUE(unevaluable_trial_mentions_trajectory(message, 1))
                << "vectorize=" << vectorize << ": " << message;
        } catch (const std::exception &e) {
            FAIL() << "expected hven::EvaluationError, got " << e.what()
                   << " (vectorize=" << vectorize << ")";
        }
    }
}
