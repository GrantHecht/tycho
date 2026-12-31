///////////////////////////////////////////////////////////////////////////////
// Jet batch runner tests
//
// jet_run() -- the entry point Jet::map dispatches to on each pool worker --
// clones the prototype engine set_jet_job() staged, plus any staged
// presolve/polish auxiliary engine, solves the clones with the staged
// SolveOptions, and returns the deciding stage's status. IpmSolver and
// SqpSolver clones are built from hven::worker_options() of the prototype's
// options (one backend thread, silent output); an IpoptSolver clone comes
// from clone_prototype().
// last_result() reflects the call afterward. A problem that never had
// set_jet_job() called on it refuses with std::logic_error, naming the
// missing call -- Jet::map's own plumbing (single problem list, single
// generator, a pool-saturating job count, multiple generators dispatched by
// index) still runs every job and correctly propagates the first job's
// exception to the caller (Jet::map's own future-draining behavior),
// rather than hanging or losing the failure, so the four
// *RefusesWithNoJobStaged tests below exercise that plumbing without staging
// a job. JetRunUsesAClonedEnginePerProblem below is the real-dispatch case:
// a staged prototype never runs itself, only its settings are cloned into
// each per-job engine, and the staged SolveOptions (not just the shared
// engine's settings) reach each clone. The JetNestedDeathTest cases cover a
// generator that itself calls Jet::map.
///////////////////////////////////////////////////////////////////////////////

#include "solver_test_utils.h"
#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <numeric>
#include <stdexcept>
#include <thread>

using namespace tycho;
using TychoTest::BrachODE;
using TychoTest::make_brach_solver_phase;
using TychoTest::quiet_ipm;
using TychoTest::SolverTest;

// Jet lives in tycho::solvers; this file previously relied on the
// TychoTest -> tycho::solvers using-directive leak (fixed in
// solver_test_utils.h) to see it unqualified.
using tycho::solvers::BackendProblemBase;
using tycho::solvers::IpmSolver;
using tycho::solvers::Jet;
using tycho::solvers::SolveOptions;
using tycho::solvers::SolveResult;

TEST_F(SolverTest, JetMapPrebuiltProblemsRefusesWithNoJobStaged) {
    std::vector<std::shared_ptr<ODEPhase<BrachODE>>> phases;
    for (int i = 0; i < 3; ++i) {
        phases.push_back(make_brach_solver_phase(16));
    }

    EXPECT_THROW(Jet::map(phases, false), std::logic_error);
}

TEST_F(SolverTest, JetMapSingleGeneratorRefusesWithNoJobStaged) {
    std::function<std::shared_ptr<ODEPhase<BrachODE>>(int)> gen = [](int n_segs) {
        return make_brach_solver_phase(n_segs);
    };

    std::vector<int> args = {16, 16};
    EXPECT_THROW(Jet::map(gen, args, false), std::logic_error);
}

TEST_F(SolverTest, JetMapSaturatedPoolRefusesWithNoJobStaged) {
    // Regression coverage retained from the earlier deadlock test: with more
    // jobs than pool threads, every job's exception must still be collected
    // (and the first re-thrown) without the pool hanging.
    int nt = tycho::utils::get_num_threads();
    int num_jobs = std::max(nt + 2, 6); // more jobs than pool threads

    std::vector<std::shared_ptr<ODEPhase<BrachODE>>> phases;
    for (int i = 0; i < num_jobs; ++i) {
        phases.push_back(make_brach_solver_phase(16));
    }

    EXPECT_THROW(Jet::map(phases, false), std::logic_error);
}

TEST_F(SolverTest, JetMapMultiGeneratorRefusesWithNoJobStaged) {
    std::function<std::shared_ptr<ODEPhase<BrachODE>>(int)> gen16 = [](int) {
        return make_brach_solver_phase(16);
    };
    std::function<std::shared_ptr<ODEPhase<BrachODE>>(int)> gen32 = [](int) {
        return make_brach_solver_phase(32);
    };

    std::vector<std::function<std::shared_ptr<ODEPhase<BrachODE>>(int)>> genfuncs = {gen16, gen32};
    std::vector<int> args = {0, 0, 0}; // dummy args
    Eigen::VectorXi genfidxes(3);
    genfidxes << 0, 1, 0; // gen16, gen32, gen16

    EXPECT_THROW(Jet::map(genfuncs, args, genfidxes, false), std::logic_error);
}

TEST_F(SolverTest, JetMapNullProblemInListRejected) {
    auto phase = make_brach_solver_phase(16);
    IpmSolver prototype;
    quiet_ipm(prototype);
    phase->set_jet_job(prototype, SolveOptions{});
    std::vector<std::shared_ptr<BackendProblemBase>> jobs = {phase, nullptr};

    try {
        Jet::map(jobs, false);
        FAIL() << "expected std::invalid_argument for a null problem entry";
    } catch (const std::invalid_argument &e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("job 1"), std::string::npos) << msg;
    }
}

TEST_F(SolverTest, JetRunUsesAClonedEnginePerProblem) {
    auto phase1 = make_brach_solver_phase(16);
    auto phase2 = make_brach_solver_phase(16);

    // The prototype carries a marker setting (max_iterations = 1) and is
    // shared, unmodified, as the job description for both problems.
    IpmSolver prototype;
    quiet_ipm(prototype);
    prototype.options().common.max_iterations = 1;
    prototype.options().common.threads = 1;

    // phase1 stages the default (main-stage-only) options; phase2 stages
    // presolve=true, so its clone runs a Feasible stage ahead of the main
    // one. Different options per problem also pins that each problem's
    // clone is independently configured/solved rather than one clone's
    // result being shared across both -- not just settings-propagation from
    // one shared prototype, which the max_iterations marker alone already
    // covers.
    phase1->set_jet_job(prototype, SolveOptions{});
    phase2->set_jet_job(prototype, SolveOptions{.presolve = true});

    std::vector<std::shared_ptr<BackendProblemBase>> jobs = {phase1, phase2};
    auto results = Jet::map(jobs, false);
    ASSERT_EQ(results.size(), 2u);

    // The prototype itself never ran: its own options are exactly as staged
    // (jet_run() clones settings, never dispatches through the prototype
    // instance itself).
    EXPECT_EQ(prototype.options().common.max_iterations, 1);
    EXPECT_EQ(prototype.options().common.threads, 1);
    EXPECT_EQ(prototype.options().common.verbosity, hven::Verbosity::kSilent);

    for (const auto &r : results) {
        ASSERT_TRUE(r);
        const SolveResult &sr = r->last_result();
        ASSERT_FALSE(sr.stages_.empty());
        // Marker visible in every stage report: every engine that actually
        // ran was capped at the prototype's max_iterations = 1.
        for (const auto &stage : sr.stages_) {
            EXPECT_LE(stage.iterations_, 1);
        }
    }

    // phase1 (no presolve staged) ran exactly the main stage; phase2
    // (presolve=true staged) ran a presolve stage ahead of it -- the staged
    // SolveOptions, not just the shared engine settings, reached jet_run()'s
    // clone.
    const SolveResult &result1 = results[0]->last_result();
    ASSERT_EQ(result1.stages_.size(), 1u);
    EXPECT_EQ(result1.stages_[0].role_, "main");

    const SolveResult &result2 = results[1]->last_result();
    ASSERT_EQ(result2.stages_.size(), 2u);
    EXPECT_EQ(result2.stages_[0].role_, "presolve");
    EXPECT_EQ(result2.stages_[1].role_, "main");
}

TEST_F(SolverTest, JetCloneIsSilentAndLeavesThePrototypeAlone) {
    auto phase = make_brach_solver_phase(16);

    IpmSolver prototype;
    prototype.options().common.verbosity = hven::Verbosity::kIterations;
    prototype.options().common.threads = 4;
    phase->set_jet_job(prototype, SolveOptions{});

    std::vector<std::shared_ptr<BackendProblemBase>> jobs = {phase};
    ::testing::internal::CaptureStdout();
    auto results = Jet::map(jobs, false);
    std::fflush(stdout);
    const std::string printed = ::testing::internal::GetCapturedStdout();

    EXPECT_TRUE(printed.empty()) << printed;
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(prototype.options().common.verbosity, hven::Verbosity::kIterations);
    EXPECT_EQ(prototype.options().common.threads, 4);
}

///////////////////////////////////////////////////////////////////////////////
// Jet::map called from a generator that Jet::map is running
///////////////////////////////////////////////////////////////////////////////

namespace {

struct JetNestSolve {
    hven::SolveStatus status;
    int iterations;
    std::vector<Eigen::VectorXd> traj;
};

std::shared_ptr<ODEPhase<BrachODE>> jet_nest_make_job(int n_segs, IpmSolver &prototype) {
    auto phase = make_brach_solver_phase(n_segs);
    phase->set_jet_job(prototype, SolveOptions{});
    return phase;
}

// Runs outer_jobs jobs whose generator solves one more job through a nested
// Jet::map. Returns the nested solves, then the outer ones.
std::vector<JetNestSolve> jet_nest_run(int outer_jobs, IpmSolver &prototype, bool nested_verbose) {
    using Phase = std::shared_ptr<ODEPhase<BrachODE>>;
    std::vector<Phase> nested(outer_jobs);
    std::function<Phase(int)> gen = [&](int i) {
        const std::vector<Phase> jobs = {jet_nest_make_job(16, prototype)};
        nested[i] = Jet::map(jobs, nested_verbose).front();
        return jet_nest_make_job(12, prototype);
    };

    std::vector<int> args(outer_jobs);
    std::iota(args.begin(), args.end(), 0);
    std::vector<Phase> all = Jet::map(gen, args, false);
    all.insert(all.begin(), nested.begin(), nested.end());

    std::vector<JetNestSolve> solves;
    for (const auto &phase : all) {
        const SolveResult &result = phase->last_result();
        solves.push_back({result.status_, result.stages_.back().iterations_, phase->return_traj()});
    }
    return solves;
}

// Body of a death-test child. It ends the process itself, so that a hang fails
// the test instead of blocking the pool's join at exit. Exit status: 0 success,
// 1 time-out, 2 wrong result, output or exception.
[[noreturn]] void jet_nest_compare_then_exit(int threads, int outer_jobs) {
    int status = 0;
    try {
        IpmSolver prototype;
        quiet_ipm(prototype);

        // Reference: the same nested call at one thread, where no pool is used.
        tycho::utils::set_num_threads(1);
        const auto expected = jet_nest_run(outer_jobs, prototype, false);
        tycho::utils::set_num_threads(threads);

        // The nested call asks for its banner and progress, which a pool worker
        // must not print.
        ::testing::internal::CaptureStdout();
        std::packaged_task<std::vector<JetNestSolve>()> task(
            [&] { return jet_nest_run(outer_jobs, prototype, true); });
        auto pooled = task.get_future();
        std::thread runner(std::move(task));
        if (pooled.wait_for(std::chrono::seconds(120)) != std::future_status::ready) {
            std::fprintf(stderr, "nested Jet::map did not return within 120 s: deadlock\n");
            std::fflush(stderr);
            std::_Exit(1);
        }
        runner.join();
        const auto solves = pooled.get();
        std::fflush(stdout);
        const std::string printed = ::testing::internal::GetCapturedStdout();
        if (!printed.empty()) {
            std::fprintf(stderr, "nested Jet::map printed: %s\n", printed.c_str());
            status = 2;
        }

        for (std::size_t i = 0; i < expected.size(); ++i) {
            bool same = expected[i].status == hven::SolveStatus::kOptimal &&
                        solves[i].status == expected[i].status &&
                        solves[i].iterations == expected[i].iterations &&
                        solves[i].traj.size() == expected[i].traj.size();
            for (std::size_t k = 0; same && k < expected[i].traj.size(); ++k) {
                same = (solves[i].traj[k] - expected[i].traj[k]).cwiseAbs().maxCoeff() < 1e-9;
            }
            if (!same) {
                std::fprintf(stderr, "solve %zu differs from the one-thread call or failed\n", i);
                status = 2;
            }
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "nested Jet::map threw: %s\n", e.what());
        status = 2;
    }
    std::fflush(stderr);
    std::_Exit(status);
}

} // namespace

using JetNestedDeathTest = SolverTest;

TEST_F(JetNestedDeathTest, OneOuterOneNestedJobCompletes) {
    // Re-execute the binary for the child, so it starts with a fresh pool.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(jet_nest_compare_then_exit(4, 1), ::testing::ExitedWithCode(0), "");
}

TEST_F(JetNestedDeathTest, NestedJobOnEveryPoolWorkerCompletes) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(jet_nest_compare_then_exit(4, 4), ::testing::ExitedWithCode(0), "");
}
