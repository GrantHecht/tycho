///////////////////////////////////////////////////////////////////////////////
// Interior-point solver convergence and result tests
///////////////////////////////////////////////////////////////////////////////

#include "solver_test_utils.h"
#include "tycho/detail/utils/get_core_count.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <hven/experimental/options.h>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace tycho;
using TychoTest::make_brach_solver_phase;
using TychoTest::SolverTest;

TEST_F(SolverTest, BrachistochroneEndToEnd) {
    auto phase = make_brach_solver_phase(32);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    auto result = phase->solve(&ipm, {.presolve = true});
    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);

    auto traj = phase->return_traj();
    double tf = traj.back()[3];
    EXPECT_NEAR(tf, 1.8013, 0.01);
}

TEST_F(SolverTest, BrachistochroneSolveOnly) {
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    // solve() only finds feasibility
    auto result = phase->solve(&ipm, {.mode = tycho::solvers::Mode::Feasible});
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.status_));
}

TEST_F(SolverTest, SettingsDefaultsRegression) {
    tycho::solvers::IpmSolver ipm;
    std::ostringstream tycho_options;
    hven::dump_options(ipm.options(), tycho_options);

    hven::IpmOptions expected;
    expected.common.verbosity = hven::Verbosity::kIterations;
    expected.common.threads = std::min(8, tycho::utils::get_core_count());
    std::ostringstream expected_options;
    hven::dump_options(expected, expected_options);

    EXPECT_EQ(tycho_options.str(), expected_options.str());
}

TEST_F(SolverTest, DefaultThreadsAreAtMostTheCoreCountAndWrittenValueStays) {
    tycho::solvers::IpmSolver ipm;
    EXPECT_EQ(ipm.options().common.threads, std::min(8, tycho::utils::get_core_count()));

    ipm.options().common.threads = 11;
    EXPECT_EQ(ipm.options().common.threads, 11);
}

TEST_F(SolverTest, DefaultSolveSetsViolationLimitFactorOnItsEngine) {
    using Factor = hven::experimental::IpmViolationLimitFactor;
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    const auto result = phase->solve(&ipm);
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.status_));

    const hven::IpmOptions &ran = ipm.engine().options();
    ASSERT_TRUE(ran.experimental.is_set<Factor>());
    EXPECT_DOUBLE_EQ(ran.experimental.get<Factor>(), 1.1);
    EXPECT_FALSE(ipm.options().experimental.is_set<Factor>());
}

TEST_F(SolverTest, UserViolationLimitFactorWins) {
    using Factor = hven::experimental::IpmViolationLimitFactor;
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().experimental.set<Factor>(1.0e4);

    const auto result = phase->solve(&ipm);
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.status_));

    ASSERT_TRUE(ipm.engine().options().experimental.is_set<Factor>());
    EXPECT_DOUBLE_EQ(ipm.engine().options().experimental.get<Factor>(), 1.0e4);
    EXPECT_DOUBLE_EQ(ipm.options().experimental.get<Factor>(), 1.0e4);
}

TEST_F(SolverTest, ViolationLimitFactorFollowsAcceptanceMode) {
    using Factor = hven::experimental::IpmViolationLimitFactor;
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    const auto first = phase->solve(&ipm);
    EXPECT_TRUE(tycho::solvers::stage_succeeded(first.status_));
    ASSERT_TRUE(ipm.engine().options().experimental.is_set<Factor>());
    EXPECT_DOUBLE_EQ(ipm.engine().options().experimental.get<Factor>(), 1.1);

    ipm.options() = hven::ipm_preset("classic");
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    const auto second = phase->solve(&ipm);
    EXPECT_TRUE(tycho::solvers::stage_succeeded(second.status_));
    EXPECT_FALSE(ipm.engine().options().experimental.is_set<Factor>());

    ipm.options() = tycho::solvers::IpmSolver::default_options();
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    const auto third = phase->solve(&ipm);
    EXPECT_TRUE(tycho::solvers::stage_succeeded(third.status_));
    ASSERT_TRUE(ipm.engine().options().experimental.is_set<Factor>());
    EXPECT_DOUBLE_EQ(ipm.engine().options().experimental.get<Factor>(), 1.1);
}

TEST_F(SolverTest, PolishEngineRunsWithViolationLimitFactor) {
    using Factor = hven::experimental::IpmViolationLimitFactor;
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    tycho::solvers::IpmSolver polish;
    TychoTest::quiet_ipm(polish);
    polish.options().common.threads = 1;
    tycho::solvers::EngineRef polish_ref = &polish;

    const auto result = phase->solve(&ipm, {.polish = &polish_ref});
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.status_));
    ASSERT_TRUE(polish.engine().options().experimental.is_set<Factor>());
    EXPECT_DOUBLE_EQ(polish.engine().options().experimental.get<Factor>(), 1.1);
}

TEST_F(SolverTest, ClassicPresetLeavesViolationLimitFactorUnset) {
    using Factor = hven::experimental::IpmViolationLimitFactor;
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    ipm.options() = hven::ipm_preset("classic");
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    tycho::solvers::SolveResult result;
    ASSERT_NO_THROW(result = phase->solve(&ipm, {.presolve = true}));
    EXPECT_TRUE(tycho::solvers::stage_succeeded(result.status_));
    EXPECT_FALSE(ipm.engine().options().experimental.is_set<Factor>());
}

TEST_F(SolverTest, ClassicPresetRefusesViolationLimitFactor) {
    using Factor = hven::experimental::IpmViolationLimitFactor;
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    ipm.options() = hven::ipm_preset("classic");
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    ipm.options().experimental.set<Factor>(1.0e4);

    try {
        phase->solve(&ipm);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("ipm.violation_limit_factor"), std::string::npos)
            << e.what();
    }
}

TEST_F(SolverTest, OptimizeThrowsOnSizeMismatch) {
    auto phase = make_brach_solver_phase(16);
    phase->transcribe();
    ASSERT_NE(phase->problem_, nullptr);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    Eigen::VectorXd wrong_size = Eigen::VectorXd::Zero(3);
    try {
        tycho::solvers::run_engine_stage(&ipm, tycho::solvers::Mode::Optimal, *phase->problem_,
                                         wrong_size, nullptr);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        const std::string expected = fmt::format("starting point has 3 entries, expected {}",
                                                 phase->problem_->num_variables());
        EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
    }
}

TEST_F(SolverTest, ResultAccessorPopulatedAfterSolve) {
    auto phase = make_brach_solver_phase(32);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    auto r = phase->solve(&ipm, {.presolve = true});
    EXPECT_EQ(r.status_, hven::SolveStatus::kOptimal);

    ASSERT_NE(phase->problem_, nullptr);
    EXPECT_GT(r.iterations(), 0);
    EXPECT_GT(r.objective(), 0.0);
    ASSERT_FALSE(r.stages_.empty());
    EXPECT_GT(r.stages_.back().wall_time_s_, 0.0);
    EXPECT_EQ(r.warm_.x().size(), Eigen::Index(phase->problem_->num_variables()));

    // Cross-check: primals should produce the expected brachistochrone trajectory
    auto traj = phase->return_traj();
    double tf = traj.back()[3];
    EXPECT_NEAR(tf, 1.8013, 0.01);
}

TEST_F(SolverTest, ADivergedPresolveDoesNotStopTheMainStage) {
    auto phase = make_brach_solver_phase(16);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    // The tight tolerance ladder makes the presolve stage diverge; the main
    // stage still runs and reports its own outcome.
    ipm.options().common.optimality_tol = 1e-22;
    ipm.options().common.feasibility_tol = 1e-22;
    ipm.options().termination.complementarity_tol = 1e-22;
    ipm.options().termination.acceptable_stationarity_tol = 1e-21;
    ipm.options().termination.acceptable_equality_tol = 1e-21;
    ipm.options().termination.acceptable_inequality_tol = 1e-21;
    ipm.options().termination.acceptable_complementarity_tol = 1e-21;
    ipm.options().termination.divergence_stationarity_tol = 1e-20;
    ipm.options().termination.divergence_equality_tol = 1e-20;
    ipm.options().termination.divergence_inequality_tol = 1e-20;
    ipm.options().termination.divergence_complementarity_tol = 1e-20;

    auto r = phase->solve(&ipm, {.presolve = true});
    EXPECT_EQ(r.status_, hven::SolveStatus::kDiverging);
    ASSERT_EQ(r.stages_.size(), 2u);
    EXPECT_EQ(r.stages_[0].status_, hven::SolveStatus::kDiverging);
    EXPECT_EQ(r.stages_[1].status_, hven::SolveStatus::kDiverging);
}

TEST_F(SolverTest, MultiplierAndConstraintResultPopulation) {
    auto phase = make_brach_solver_phase(32);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    auto r = phase->solve(&ipm, {.presolve = true});
    ASSERT_EQ(r.status_, hven::SolveStatus::kOptimal);
    ASSERT_NE(phase->problem_, nullptr);

    auto &problem = *phase->problem_;
    EXPECT_EQ(r.eq_lmults_.size(), Eigen::Index(problem.num_equality_rows()));
    EXPECT_EQ(r.iq_lmults_.size(), Eigen::Index(problem.num_inequality_rows()));
    EXPECT_EQ(r.bound_lmults_.size(), Eigen::Index(problem.num_variables()));

    const tycho::solvers::StageOutput out = tycho::solvers::run_engine_stage(
        &ipm, tycho::solvers::Mode::Optimal, problem, r.warm_.x(), nullptr);
    EXPECT_EQ(out.report_.status_, hven::SolveStatus::kOptimal);
    EXPECT_EQ(out.eq_cons_.size(), Eigen::Index(problem.num_equality_rows()));
    EXPECT_EQ(out.iq_cons_.size(), Eigen::Index(problem.num_inequality_rows()));
}
