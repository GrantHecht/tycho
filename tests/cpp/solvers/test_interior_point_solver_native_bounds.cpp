///////////////////////////////////////////////////////////////////////////////
// Native variable bounds on optimal-control phases: a control path bound
// solves without inequality rows, agrees with the equivalent inequality-box
// formulation, and solves under every shipped interior-point preset.
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include "solver_test_utils.h"

#include <hven/ipm/ipm_solver.h>
#include <hven/model/assembly_declaration.h>
#include <hven/solver/solve_result.h>
#include <hven/trace/trace.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

// The standard brachistochrone phase: a control path bound over 32 segments,
// carried as native variable bounds.
auto native_bounds_build_brach() { return TychoTest::make_brach_phase(100, 32); }

// The same problem with the control box written as a pair of inequality rows
// instead, describing the same feasible set through a different NLP structure.
auto native_bounds_build_brach_with_inequality_box() {
    return TychoTest::make_brach_phase(100, 32, tycho::TranscriptionModes::LGL3,
                                       /*control_bound_as_inequality=*/true);
}

// The bound widening hven applies to one finite side: the factor times
// max(1, |bound|), capped at min(1e-4, feasibility_tol).
double native_bounds_side_shift(double bound, double factor, double cap) {
    return std::min(cap, factor * std::max(1.0, std::abs(bound)));
}

// Checks every collected iterate against the declared bounds, allowing exactly
// the widening hven applies plus 1e-12.
void native_bounds_check_iterates(const std::vector<Eigen::VectorXd> &iterates,
                                  const std::vector<hven::VariableBound> &bounds, double factor,
                                  double cap) {
    for (std::size_t i = 0; i < iterates.size(); ++i) {
        const Eigen::VectorXd &x = iterates[i];
        SCOPED_TRACE(::testing::Message() << "iterate " << i << " of " << iterates.size());
        for (const auto &bound : bounds) {
            ASSERT_GE(bound.index, 0);
            ASSERT_LT(bound.index, x.size());
            const double value = x[bound.index];
            if (std::isfinite(bound.lower)) {
                const double shift =
                    native_bounds_side_shift(bound.lower, factor, cap) + 1.0e-12;
                EXPECT_GE(value, bound.lower - shift);
            }
            if (std::isfinite(bound.upper)) {
                const double shift =
                    native_bounds_side_shift(bound.upper, factor, cap) + 1.0e-12;
                EXPECT_LE(value, bound.upper + shift);
            }
        }
    }
}

// Records the last KKT dimension the engine reports for a solve.
struct NativeBoundsKktDimensionSink : hven::TraceSink {
    hven::Index kkt_dimension = -1;
    bool seen = false;

    void on_ipm_kkt_analysis(const hven::IpmKktAnalysisTraceEvent &event) override {
        kkt_dimension = event.kkt_dimension;
        seen = true;
    }
};

} // namespace

// A real phase problem with a control path bound, solved natively. The bound
// is inactive at the brachistochrone optimum and is recorded as a variable
// bound rather than as inequality rows.
TEST(NativeBounds, PhaseWithAControlPathBoundSolvesNatively) {
    auto phase = native_bounds_build_brach();
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;

    std::vector<Eigen::VectorXd> iterates;
    ipm.engine().set_iteration_callback([&iterates](const hven::IterationEvent &event) {
        iterates.emplace_back(event.x);
        return hven::CallbackAction::kContinue;
    });

    const auto result = phase->solve(&ipm, {.presolve = true});
    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);

    ASSERT_NE(phase->problem_, nullptr);
    EXPECT_FALSE(phase->problem_->declaration().variable_bounds.empty());
    EXPECT_EQ(phase->problem_->num_inequality_rows(), 0);

    ASSERT_GE(iterates.size(), 3u);
    const double factor = ipm.options().bound_relax_factor;
    const double cap = std::min(1.0e-4, ipm.options().common.feasibility_tol);
    native_bounds_check_iterates(iterates, phase->problem_->declaration().variable_bounds,
                                 factor, cap);

    const auto traj = phase->return_traj();
    EXPECT_NEAR(traj.back()[3], 1.8013, 0.01);
}

// The same feasible set expressed both ways on one build. Both converge to the
// same trajectory, and the bound formulation carries no inequality rows while
// the constrained formulation carries no bound records.
TEST(NativeBounds, ABoundAndAnEquivalentInequalityBoxAgree) {
    auto bounded = native_bounds_build_brach();
    auto constrained = native_bounds_build_brach_with_inequality_box();
    tycho::solvers::IpmSolver ipm_bounded;
    tycho::solvers::IpmSolver ipm_constrained;
    TychoTest::quiet_ipm(ipm_bounded);
    TychoTest::quiet_ipm(ipm_constrained);
    ipm_bounded.options().common.threads = 1;
    ipm_constrained.options().common.threads = 1;

    NativeBoundsKktDimensionSink bounded_sink;
    NativeBoundsKktDimensionSink constrained_sink;
    ipm_bounded.engine().attach_trace(&bounded_sink);
    ipm_constrained.engine().attach_trace(&constrained_sink);

    const auto bounded_result = bounded->solve(&ipm_bounded, {.presolve = true});
    const auto constrained_result = constrained->solve(&ipm_constrained, {.presolve = true});

    ipm_bounded.engine().attach_trace(nullptr);
    ipm_constrained.engine().attach_trace(nullptr);

    EXPECT_TRUE(bounded_sink.seen);
    EXPECT_TRUE(constrained_sink.seen);
    ASSERT_EQ(bounded_result.status_, hven::SolveStatus::kOptimal);
    ASSERT_EQ(constrained_result.status_, hven::SolveStatus::kOptimal);

    EXPECT_NEAR(bounded->return_traj().back()[3], constrained->return_traj().back()[3], 1.0e-3);

    ASSERT_NE(bounded->problem_, nullptr);
    ASSERT_NE(constrained->problem_, nullptr);
    const int constrained_iq = constrained->problem_->num_inequality_rows();
    const int bounded_iq = bounded->problem_->num_inequality_rows();
    EXPECT_GT(constrained_iq - bounded_iq, 0);
    EXPECT_FALSE(bounded->problem_->declaration().variable_bounds.empty());
    EXPECT_TRUE(constrained->problem_->declaration().variable_bounds.empty());
    EXPECT_EQ(bounded_sink.kkt_dimension,
              bounded->problem_->num_variables() + bounded->problem_->num_equality_rows());
    EXPECT_LT(bounded_sink.kkt_dimension, constrained_sink.kkt_dimension);
}

// Every shipped preset solves the natively bounded phase to the same optimum.
TEST(NativeBounds, EveryPresetSolvesANativelyBoundedPhase) {
    const char *presets[] = {"classic", "filter_l1", "soc_recovery_l1", "soc_proximal", "merit_l1"};
    for (const char *name : presets) {
        SCOPED_TRACE(name);
        auto phase = native_bounds_build_brach();
        tycho::solvers::IpmSolver ipm;
        ipm.options() = hven::ipm_preset(name);
        TychoTest::quiet_ipm(ipm);
        ipm.options().common.threads = 1;

        const auto result = phase->solve(&ipm, {.presolve = true});
        EXPECT_TRUE(tycho::solvers::stage_succeeded(result.status_));

        ASSERT_NE(phase->problem_, nullptr);
        EXPECT_FALSE(phase->problem_->declaration().variable_bounds.empty());

        const auto traj = phase->return_traj();
        EXPECT_NEAR(traj.back()[3], 1.8013, 0.01);
    }
}
