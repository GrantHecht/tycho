///////////////////////////////////////////////////////////////////////////////
// result.objective() reports the caller's scale with automatic scaling on.
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <tuple>

using namespace tycho;
using namespace TychoTest;

namespace {

tycho::solvers::SolveResult objective_scaling_solve(tycho::oc::ODEPhaseBase &phase,
                                                    bool presolve = false) {
    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    ipm.options().common.optimality_tol = 1e-10;
    ipm.options().common.feasibility_tol = 1e-10;
    return phase.solve(ipm, {.presolve = presolve});
}

tycho::solvers::SolveResult
objective_scaling_solve_ocp(tycho::oc::OptimalControlProblemBase &ocp) {
    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    ipm.options().common.optimality_tol = 1e-10;
    ipm.options().common.feasibility_tol = 1e-10;
    return ocp.solve(ipm);
}

} // namespace

TEST(ObjectiveScaling, BrachistochroneAutoScalingMatchesUnscaled) {
    auto scaled = make_brach_phase(50, 16);
    scaled->set_auto_scaling(true);
    auto unscaled = make_brach_phase(50, 16);
    unscaled->set_auto_scaling(false);

    auto r_scaled = objective_scaling_solve(*scaled);
    auto r_unscaled = objective_scaling_solve(*unscaled);
    ASSERT_TRUE(r_scaled.converged());
    ASSERT_TRUE(r_unscaled.converged());

    const double tf_scaled = scaled->return_traj().back()[3];
    const double tf_unscaled = unscaled->return_traj().back()[3];
    EXPECT_NEAR(r_scaled.objective(), tf_scaled, 1e-6 * std::abs(tf_scaled));
    EXPECT_NEAR(r_unscaled.objective(), tf_unscaled, 1e-6 * std::abs(tf_unscaled));
    EXPECT_NEAR(r_scaled.objective(), r_unscaled.objective(),
                1e-6 * std::abs(r_scaled.objective()));
    EXPECT_NEAR(r_scaled.objective(), 1.8013, 0.01);
}

TEST(ObjectiveScaling, IntegralObjectiveAutoScalingUsesCallerScale) {
    auto make_phase = [](bool auto_scaling) {
        auto phase = make_linear_phase(4);
        Eigen::VectorXi x_idx(1);
        x_idx << 0;
        auto integrand = 100.0 * vf::Arguments<1>().coeff<0>();
        phase->add_integral_objective(vf::GenericFunction<-1, 1>(integrand), x_idx,
                                      ScaleModes::AUTO);
        phase->set_auto_scaling(auto_scaling);
        return phase;
    };

    auto scaled = make_phase(true);
    auto unscaled = make_phase(false);
    auto r_scaled = objective_scaling_solve(*scaled);
    auto r_unscaled = objective_scaling_solve(*unscaled);
    ASSERT_TRUE(r_scaled.converged());
    ASSERT_TRUE(r_unscaled.converged());

    EXPECT_NEAR(r_scaled.objective(), 50.0, 1e-6 * 50.0);
    EXPECT_NEAR(r_unscaled.objective(), 50.0, 1e-6 * 50.0);
}

TEST(ObjectiveScaling, CustomObjectiveScaleConvertedToCallerScale) {
    auto phase = make_brach_phase(50, 16);
    phase->remove_state_objective(-1);
    phase->add_delta_time_objective(1.0, 2.0);
    phase->set_auto_scaling(true);

    auto r = objective_scaling_solve(*phase);
    ASSERT_TRUE(r.converged());

    const double tf = phase->return_traj().back()[3];
    EXPECT_NEAR(r.objective(), tf, 1e-6 * std::abs(tf));
    EXPECT_NEAR(r.objective(), 1.8013, 0.01);
}

TEST(ObjectiveScaling, UnsynchronizedObjectiveScalesSumPieces) {
    auto phase = make_brach_phase(50, 16);
    phase->set_auto_scaling(true);
    phase->sync_objective_scales_ = false;
    Eigen::VectorXi x_idx(1);
    x_idx << 0;
    phase->add_state_objective(PhaseRegionFlags::Back,
                               vf::GenericFunction<-1, 1>(vf::Arguments<1>().coeff<0>()), x_idx,
                               ScaleModes::AUTO);

    auto r = objective_scaling_solve(*phase);
    ASSERT_TRUE(r.converged());

    const Eigen::VectorXd final_point = phase->return_traj().back();
    const double expected = final_point[0] + final_point[3];
    EXPECT_NEAR(r.objective(), expected, 1e-6 * std::abs(expected));
}

TEST(ObjectiveScaling, TwoPhaseOcpLinkAndPhaseObjectivesUseCallerScale) {
    auto make_ocp = [](bool auto_scaling) {
        auto phase0 = make_brach_phase(30, 8);
        auto phase1 = make_brach_phase(30, 8);
        auto ocp = std::make_shared<OptimalControlProblemBase>();
        ocp->add_phase(phase0);
        ocp->add_phase(phase1);

        Eigen::VectorXi t_idx(1);
        t_idx << 3;
        auto args = vf::Arguments<2>();
        auto link_obj = vf::GenericFunction<-1, 1>(args.coeff<0>() + args.coeff<1>());
        ocp->add_link_objective(link_obj, 0, PhaseRegionFlags::Back, t_idx, 1,
                                PhaseRegionFlags::Back, t_idx, Eigen::VectorXi(),
                                ScaleModes::AUTO);
        ocp->set_auto_scaling(auto_scaling, true);
        return std::tuple{ocp, phase0, phase1};
    };

    auto [scaled_ocp, scaled_p0, scaled_p1] = make_ocp(true);
    auto [unscaled_ocp, unscaled_p0, unscaled_p1] = make_ocp(false);
    auto r_scaled = objective_scaling_solve_ocp(*scaled_ocp);
    auto r_unscaled = objective_scaling_solve_ocp(*unscaled_ocp);
    ASSERT_TRUE(r_scaled.converged());
    ASSERT_TRUE(r_unscaled.converged());

    const double scaled_expected =
        2.0 * (scaled_p0->return_traj().back()[3] + scaled_p1->return_traj().back()[3]);
    const double unscaled_expected =
        2.0 * (unscaled_p0->return_traj().back()[3] + unscaled_p1->return_traj().back()[3]);
    EXPECT_NEAR(r_scaled.objective(), scaled_expected,
                1e-6 * std::abs(scaled_expected));
    EXPECT_NEAR(r_unscaled.objective(), unscaled_expected,
                1e-6 * std::abs(unscaled_expected));
    EXPECT_NEAR(r_scaled.objective(), r_unscaled.objective(),
                1e-6 * std::abs(r_scaled.objective()));
}

TEST(ObjectiveScaling, PresolveStageUsesCallerScale) {
    auto phase = make_brach_phase(50, 16);
    phase->set_auto_scaling(true);

    auto r = objective_scaling_solve(*phase, true);
    ASSERT_TRUE(r.converged());
    ASSERT_EQ(r.stages_.size(), 2u);
    EXPECT_EQ(r.stages_.front().role_, "presolve");

    const double tf = phase->return_traj().back()[3];
    EXPECT_NEAR(r.objective(), tf, 1e-6 * std::abs(tf));
}

TEST(ObjectiveScaling, AdaptiveMeshUsesCallerScale) {
    auto phase = make_brach_phase(50, 8);
    phase->set_auto_scaling(true);
    phase->set_adaptive_mesh(true);
    phase->print_mesh_info_ = false;
    phase->set_mesh_tol(1e-4);
    phase->set_max_mesh_iters(2);

    auto r = objective_scaling_solve(*phase);
    ASSERT_TRUE(r.converged());

    const double tf = phase->return_traj().back()[3];
    EXPECT_NEAR(r.objective(), tf, 1e-6 * std::abs(tf));
}
