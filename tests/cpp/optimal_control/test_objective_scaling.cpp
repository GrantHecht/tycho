///////////////////////////////////////////////////////////////////////////////
// result.objective() reports the caller's scale with automatic scaling on.
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <tuple>
#include <vector>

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

std::tuple<std::shared_ptr<ODEPhase<LinearODE>>, std::shared_ptr<ODEPhase<LinearODE>>>
objective_scaling_make_linked_linear_phases(double x_shift = 0.0, bool fix_x = true) {
    auto make_phase = [=](double t_begin, double t_end, bool fix_front) {
        constexpr int n_pts = 5;
        std::vector<Eigen::VectorXd> traj;
        traj.reserve(n_pts);
        for (int i = 0; i < n_pts; ++i) {
            double s = static_cast<double>(i) / (n_pts - 1);
            double t = t_begin + (t_end - t_begin) * s;
            Eigen::VectorXd pt(3);
            pt << t + x_shift, 1.0, t;
            traj.push_back(pt);
        }
        LinearODE ode;
        auto phase =
            std::make_shared<ODEPhase<LinearODE>>(ode, TranscriptionModes::LGL3, traj, 2);
        if (fix_front) {
            // State x, its rate v and the time t; without fix_x only v and t.
            const Eigen::Index first = fix_x ? 0 : 1;
            Eigen::VectorXi idx(3);
            idx << 0, 1, 2;
            Eigen::VectorXd val(3);
            val << x_shift, 1.0, 0.0;
            phase->add_boundary_value(PhaseRegionFlags::Front, Eigen::VectorXi(idx.tail(3 - first)),
                                      Eigen::VectorXd(val.tail(3 - first)), ScaleModes::AUTO);
        }
        Eigen::VectorXi back_idx(1);
        back_idx << 2;
        Eigen::VectorXd back_val(1);
        back_val << t_end;
        phase->add_boundary_value(PhaseRegionFlags::Back, back_idx, back_val, ScaleModes::AUTO);
        return phase;
    };
    auto phase0 = make_phase(0.0, 1.0, true);
    auto phase1 = make_phase(1.0, 2.0, false);
    return {phase0, phase1};
}

void objective_scaling_check_two_phase_link(bool problem_on, bool phase0_on, bool phase1_on) {
    auto [phase0, phase1] = objective_scaling_make_linked_linear_phases();
    Eigen::VectorXd units0(3), units1(3);
    units0 << 2.0, 3.0, 4.0;
    units1 << 5.0, 7.0, 9.0;
    phase0->set_units(units0);
    phase1->set_units(units1);
    phase0->set_auto_scaling(phase0_on);
    phase1->set_auto_scaling(phase1_on);

    auto ocp = std::make_shared<OptimalControlProblemBase>();
    ocp->add_phase(phase0);
    ocp->add_phase(phase1);
    ocp->set_auto_scaling(problem_on, false);

    Eigen::VectorXi link_idx(3);
    link_idx << 0, 1, 2;
    ocp->add_direct_link_equal_con(0, PhaseRegionFlags::Back, link_idx, 1,
                                   PhaseRegionFlags::Front, link_idx, ScaleModes::AUTO);
    Eigen::VectorXi x_idx(1);
    x_idx << 0;
    auto args = vf::Arguments<2>();
    auto link_obj = vf::GenericFunction<-1, 1>(args.coeff<0>() + args.coeff<1>());
    ocp->add_link_objective(link_obj, 0, PhaseRegionFlags::Back, x_idx, 1,
                            PhaseRegionFlags::Front, x_idx, ScaleModes::AUTO);

    auto r = objective_scaling_solve_ocp(*ocp);
    ASSERT_TRUE(r.converged());

    const Eigen::VectorXd end0 = phase0->return_traj().back();
    const Eigen::VectorXd start1 = phase1->return_traj().front();
    EXPECT_NEAR(end0[0], start1[0], 1e-5);
    EXPECT_NEAR(end0[1], start1[1], 1e-5);
    EXPECT_NEAR(end0[2], start1[2], 1e-5);
    const double expected = end0[0] + start1[0];
    EXPECT_NEAR(r.objective(), expected, 1e-5 * std::max(1.0, std::abs(expected)));
    EXPECT_NEAR(expected, 2.0, 1e-4);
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
        Eigen::VectorXd units(3);
        units << 2.0, 3.0, 4.0;
        phase->set_units(units);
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
        phase0->set_units(brach_nonunit_units());
        phase1->set_units(brach_nonunit_units());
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

TEST(ObjectiveScaling, TwoPhaseOcpCustomLinkObjectiveScaleUsesCallerScale) {
    auto phase0 = make_brach_phase(30, 8);
    auto phase1 = make_brach_phase(30, 8);
    phase0->set_units(brach_nonunit_units());
    phase1->set_units(brach_nonunit_units());
    phase0->remove_state_objective(-1);
    phase1->remove_state_objective(-1);
    phase0->add_delta_time_objective(1.0, 1.0);
    phase1->add_delta_time_objective(1.0, 1.0);

    auto ocp = std::make_shared<OptimalControlProblemBase>();
    ocp->add_phase(phase0);
    ocp->add_phase(phase1);

    Eigen::VectorXi t_idx(1);
    t_idx << 3;
    auto args = vf::Arguments<2>();
    auto link_obj = vf::GenericFunction<-1, 1>(args.coeff<0>() + args.coeff<1>());
    ocp->add_link_objective(link_obj, 0, PhaseRegionFlags::Back, t_idx, 1,
                            PhaseRegionFlags::Back, t_idx, Eigen::VectorXi(), 3.0);
    ocp->set_auto_scaling(true, true);

    auto r = objective_scaling_solve_ocp(*ocp);
    ASSERT_TRUE(r.converged());
    EXPECT_NEAR(ocp->return_link_objective_scales(0)[0], 3.0, 1e-12);

    const double expected =
        2.0 * (phase0->return_traj().back()[3] + phase1->return_traj().back()[3]);
    EXPECT_NEAR(r.objective(), expected, 1e-6 * std::abs(expected));
}

TEST(ObjectiveScaling, TwoPhaseLinkProblemScalingOnly) {
    objective_scaling_check_two_phase_link(/*problem_on=*/true, /*phase0_on=*/false,
                                           /*phase1_on=*/false);
}

TEST(ObjectiveScaling, TwoPhaseLinkPhaseScalingOnly) {
    objective_scaling_check_two_phase_link(/*problem_on=*/false, /*phase0_on=*/true,
                                           /*phase1_on=*/true);
}

TEST(ObjectiveScaling, TwoPhaseLinkMixedPhaseScaling) {
    objective_scaling_check_two_phase_link(/*problem_on=*/false, /*phase0_on=*/true,
                                           /*phase1_on=*/false);
}

// Objectives keep their weights against each other whichever flags are on: x^2 at the end of
// phase 0 and (x - 1)^2 at the start of phase 1 have their minimum at x = 0.5.
TEST(ObjectiveScaling, TwoPhaseObjectivesKeepTheirWeightsWithMixedFlags) {
    for (int flags = 0; flags < 8; ++flags) {
        SCOPED_TRACE(flags);
        auto [phase0, phase1] = objective_scaling_make_linked_linear_phases(-0.8, false);
        phase0->set_auto_scaling((flags & 1) != 0);
        phase1->set_auto_scaling((flags & 2) != 0);
        Eigen::VectorXi x_idx(1);
        x_idx << 0;
        auto x = vf::Arguments<1>().coeff<0>();
        phase0->add_state_objective(PhaseRegionFlags::Back, vf::GenericFunction<-1, 1>(x * x),
                                    x_idx, ScaleModes::AUTO);
        phase1->add_state_objective(PhaseRegionFlags::Front,
                                    vf::GenericFunction<-1, 1>((x - 1.0) * (x - 1.0)), x_idx,
                                    ScaleModes::AUTO);

        OptimalControlProblemBase ocp;
        ocp.add_phase(phase0);
        ocp.add_phase(phase1);
        ocp.set_auto_scaling((flags & 4) != 0, false);
        Eigen::VectorXi link_idx(3);
        link_idx << 0, 1, 2;
        ocp.add_direct_link_equal_con(0, PhaseRegionFlags::Back, link_idx, 1,
                                      PhaseRegionFlags::Front, link_idx, ScaleModes::AUTO);

        auto r = objective_scaling_solve_ocp(ocp);
        ASSERT_TRUE(r.converged());
        EXPECT_NEAR(phase0->return_traj().back()[0], 0.5, 1e-6);
        EXPECT_NEAR(r.objective(), 0.5, 1e-6);
    }
}

// One link function applied to link parameters with different units cannot share one scale.
TEST(ObjectiveScaling, LinkApplicationsWithDifferentUnitsAreRefused) {
    for (bool scaling : {false, true}) {
        SCOPED_TRACE(scaling);
        auto [phase0, phase1] = objective_scaling_make_linked_linear_phases();
        OptimalControlProblemBase ocp;
        ocp.add_phase(phase0);
        ocp.add_phase(phase1);
        Eigen::VectorXi link_idx(3);
        link_idx << 0, 1, 2;
        ocp.add_direct_link_equal_con(0, PhaseRegionFlags::Back, link_idx, 1,
                                      PhaseRegionFlags::Front, link_idx, ScaleModes::AUTO);
        Eigen::VectorXd params(2), units(2);
        params << 1.0, 1.0;
        units << 2.0, 5.0;
        ocp.set_link_params(params, units);
        Eigen::VectorXi first(1), second(1);
        first << 0;
        second << 1;
        ocp.add_link_param_equal_con(
            vf::GenericFunction<-1, -1>(vf::Arguments<1>().coeff<0>() - 3.0),
            std::vector<Eigen::VectorXi>{first, second}, ScaleModes::AUTO);
        ocp.set_auto_scaling(scaling, true);

        if (scaling) {
            EXPECT_THROW(objective_scaling_solve_ocp(ocp), std::invalid_argument);
        } else {
            auto r = objective_scaling_solve_ocp(ocp);
            ASSERT_TRUE(r.converged());
            EXPECT_NEAR(ocp.return_link_params()[0], 3.0, 1e-8);
            EXPECT_NEAR(ocp.return_link_params()[1], 3.0, 1e-8);
        }
    }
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
