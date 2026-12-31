///////////////////////////////////////////////////////////////////////////////
// Multi-phase OCP and solver integration tests
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <gtest/gtest.h>

using namespace tycho;
using namespace TychoTest;

TEST_F(OptimalControlTest, TwoPhaseOCPConstruct) {
    auto phase1 = make_brach_phase(50, 16);
    auto phase2 = make_brach_phase(50, 16);

    OptimalControlProblemBase ocp;
    ocp.add_phase(phase1);
    ocp.add_phase(phase2);
    // Should construct without error
    SUCCEED();
}

TEST_F(OptimalControlTest, BrachistochroneSolveOptimize) {
    auto phase = make_brach_phase(100, 32);
    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;

    auto status = phase->solve(&ipm, {.presolve = true}).status_;
    EXPECT_EQ(status, hven::SolveStatus::kOptimal) << "Brachistochrone should converge to optimal";

    auto result = phase->return_traj();
    double tf = result.back()[3];
    // Known optimal time ~1.8013 s
    EXPECT_NEAR(tf, 1.8013, 0.01) << "Optimal time should be near 1.8013 s, got " << tf;
}

TEST_F(OptimalControlTest, BrachistochroneFinalBoundary) {
    auto phase = make_brach_phase(100, 32);
    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;

    auto status = phase->solve(&ipm, {.presolve = true}).status_;
    ASSERT_EQ(status, hven::SolveStatus::kOptimal);

    auto result = phase->return_traj();
    // Check final boundary conditions: x(tf)=10, y(tf)=5
    EXPECT_NEAR(result.back()[0], 10.0, 1e-4);
    EXPECT_NEAR(result.back()[1], 5.0, 1e-4);
    // Check initial boundary conditions
    EXPECT_NEAR(result.front()[0], 0.0, 1e-4);
    EXPECT_NEAR(result.front()[1], 10.0, 1e-4);
    EXPECT_NEAR(result.front()[2], 0.0, 1e-4);
    EXPECT_NEAR(result.front()[3], 0.0, 1e-4);
}

TEST_F(OptimalControlTest, TrajectorylessPhaseSolveInOCPThrowsWithPhaseNumber) {
    OptimalControlProblemBase ocp;
    ocp.add_phase(make_linear_phase(2));
    LinearODE ode;
    auto empty = std::make_shared<ODEPhase<LinearODE>>(ode, TranscriptionModes::LGL3);
    ocp.add_phase(empty);

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    try {
        (void)ocp.solve(&ipm);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("No trajectory is set: call set_traj() first."), std::string::npos)
            << msg;
        EXPECT_NE(msg.find("phase 1"), std::string::npos) << msg;
    }
    EXPECT_THROW((void)ocp.transcribe(), std::invalid_argument);
}

TEST_F(OptimalControlTest, KeplerPhaseConstruct) {
    double mu = 398600.4418;
    Kepler kep(mu);

    // Circular orbit initial state
    double r0 = 7000.0;
    double v_circ = std::sqrt(mu / r0);
    double T = 2.0 * std::numbers::pi * std::sqrt(r0 * r0 * r0 / mu);

    int n_pts = 50;
    std::vector<Eigen::VectorXd> traj;
    traj.reserve(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        double s = static_cast<double>(i) / (n_pts - 1);
        double t = s * T / 4.0;
        double angle = s * std::numbers::pi / 2.0;
        Eigen::VectorXd pt(7);
        pt << r0 * std::cos(angle), r0 * std::sin(angle), 0.0, -v_circ * std::sin(angle),
            v_circ * std::cos(angle), 0.0, t;
        traj.push_back(pt);
    }

    auto phase = std::make_shared<ODEPhase<Kepler>>(kep, TranscriptionModes::LGL3, traj, 16);
    // Should construct without error
    EXPECT_GT(traj.size(), 0u);
}
