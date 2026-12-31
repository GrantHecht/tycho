///////////////////////////////////////////////////////////////////////////////
// Fixed-variable treatment on bounded nonlinear programs: solves of small
// hand-built QPs where a variable is pinned by equal bounds, checking the
// returned primal point and the declared bound records.
///////////////////////////////////////////////////////////////////////////////

#include "tycho/detail/solvers_vf/optimization_problem.h"

#include <gtest/gtest.h>

#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace {

// Adds the objective term (x[index] - center)^2.
void nlp_var_bounds_add_shifted_square(tycho::solvers::OptimizationProblem &prob, int index,
                                       double center) {
    auto args = tycho::vf::Arguments<1>();
    auto term = (args.coeff<0>() - center).squared_norm();
    prob.add_objective(tycho::vf::GenericFunction<-1, 1>(term),
                       (Eigen::VectorXi(1) << index).finished());
}

// Adds one shifted square per variable: sum_i (x_i - centers[i])^2.
void nlp_var_bounds_add_separable_objective(tycho::solvers::OptimizationProblem &prob,
                                            const std::vector<double> &centers) {
    for (int i = 0; i < static_cast<int>(centers.size()); i++) {
        nlp_var_bounds_add_shifted_square(prob, i, centers[i]);
    }
}

// Adds the objective term (x[i0] + x[i1])^2, a Hessian cross-term between two
// variables.
void nlp_var_bounds_add_pair_square(tycho::solvers::OptimizationProblem &prob, int i0, int i1) {
    auto args = tycho::vf::Arguments<2>();
    auto term = (args.coeff<0>() + args.coeff<1>()).squared_norm();
    prob.add_objective(tycho::vf::GenericFunction<-1, 1>(term),
                       (Eigen::VectorXi(2) << i0, i1).finished());
}

// Adds the equality constraint x[i0] == target.
void nlp_var_bounds_add_single_sum_con(tycho::solvers::OptimizationProblem &prob, int i0,
                                       double target) {
    auto args = tycho::vf::Arguments<1>();
    auto con = args.coeff<0>() - target;
    prob.add_equal_con(tycho::vf::GenericFunction<-1, -1>(con),
                       (Eigen::VectorXi(1) << i0).finished());
}

// Adds the inequality constraint x[i0] <= target.
void nlp_var_bounds_add_upper_iq_con(tycho::solvers::OptimizationProblem &prob, int i0,
                                     double target) {
    auto args = tycho::vf::Arguments<1>();
    auto con = args.coeff<0>() - target;
    prob.add_inequal_con(tycho::vf::GenericFunction<-1, -1>(con),
                         (Eigen::VectorXi(1) << i0).finished());
}

// A quadratic whose Hessian is block sparse: the third variable does not
// couple to the first two. It declares that structure through
// hessian_elem_is_nonzero and honors it in add_hessian_elem.
//
// f(u) = (u0 + u1)^2 + (u0 - 1)^2 + (u2 - 1)^2
struct NlpVarBoundsSparseHessianQuad
    : tycho::vf::VectorFunction<NlpVarBoundsSparseHessianQuad, 3, 1,
                                tycho::vf::DenseDerivativeMode::FDiffFwd,
                                tycho::vf::DenseDerivativeMode::FDiffFwd> {
    using Base = tycho::vf::VectorFunction<NlpVarBoundsSparseHessianQuad, 3, 1,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    // The two blocks are {0, 1} and {2}: an element couples only within a block.
    static bool couples(int row, int col) { return (row < 2) == (col < 2); }

    template <class InType, class OutType>
    inline void compute_impl(tycho::vf::CVecRef<InType> x, tycho::vf::CVecRef<OutType> fx_) const {
        tycho::vf::VecRef<OutType> fx = fx_.const_cast_derived();
        fx[0] = (x[0] + x[1]) * (x[0] + x[1]) + (x[0] - 1.0) * (x[0] - 1.0) +
                (x[2] - 1.0) * (x[2] - 1.0);
    }

    inline bool hessian_elem_is_nonzero(int row, int col) const { return couples(row, col); }

    inline void add_hessian_elem(double v, int row, int col, double *mpt, const int *lpt,
                                 int &freeloc) const {
        if (couples(row, col)) {
            assert(lpt[freeloc] >= 0 &&
                   "KKT Hessian fill cursor landed on an eliminated element's slot");
            mpt[lpt[freeloc]] += v;
            freeloc++;
        }
    }
};

// Adds the equality constraint sum(x[indices]) == target over exactly two
// variables.
void nlp_var_bounds_add_pair_sum_con(tycho::solvers::OptimizationProblem &prob, int i0, int i1,
                                     double target) {
    auto args = tycho::vf::Arguments<2>();
    auto con = args.coeff<0>() + args.coeff<1>() - target;
    prob.add_equal_con(tycho::vf::GenericFunction<-1, -1>(con),
                       (Eigen::VectorXi(2) << i0, i1).finished());
}

// Same, over exactly three variables.
void nlp_var_bounds_add_triple_sum_con(tycho::solvers::OptimizationProblem &prob, int i0, int i1,
                                       int i2, double target) {
    auto args = tycho::vf::Arguments<3>();
    auto con = args.coeff<0>() + args.coeff<1>() + args.coeff<2>() - target;
    prob.add_equal_con(tycho::vf::GenericFunction<-1, -1>(con),
                       (Eigen::VectorXi(3) << i0, i1, i2).finished());
}

// Solves `prob` from `guess` with a fresh silent interior-point engine. The
// answer is prob.return_vars().
tycho::solvers::SolveResult nlp_var_bounds_solve(tycho::solvers::OptimizationProblem &prob,
                                                 const Eigen::VectorXd &guess) {
    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    prob.set_vars(guess);
    return prob.solve(&ipm);
}

} // namespace

// min sum_i x_i^2 started at the origin, which is also the minimizer.
TEST(NlpVarBoundsReduction, ObjectiveStartedAtItsOwnCentreConverges) {
    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {0.0, 0.0, 0.0});

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(3));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    for (int i = 0; i < 3; i++) {
        EXPECT_NEAR(solution[i], 0.0, 1e-9) << "coordinate " << i;
    }
}

// The same objective with a step still required: x0 + x1 = 4 moves the first
// two coordinates while the third stays at its own objective centre.
TEST(NlpVarBoundsReduction, ObjectiveAtItsOwnCentreConvergesWithAStepStillRequired) {
    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {0.0, 0.0, 0.0});
    nlp_var_bounds_add_pair_sum_con(prob, 0, 1, 4.0);

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(3));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_NEAR(solution[0], 2.0, 1e-6);
    EXPECT_NEAR(solution[1], 2.0, 1e-6);
    EXPECT_NEAR(solution[2], 0.0, 1e-9);
}

// Same problem with x1 pinned by equal bounds. The remaining variables reach
// the same optimum as the hand-eliminated two-variable reference, and the
// pinned value appears exactly in the returned full-space solution even though
// the initial guess disagreed with it.
TEST(NlpVarBoundsReduction, FixedVariableQpMatchesHandEliminatedProblem) {
    tycho::solvers::OptimizationProblem reference_prob;
    nlp_var_bounds_add_separable_objective(reference_prob, {1.0, 3.0});
    nlp_var_bounds_add_pair_sum_con(reference_prob, 0, 1, 6.0);

    const auto reference = nlp_var_bounds_solve(reference_prob, Eigen::VectorXd::Zero(2));
    ASSERT_EQ(reference.status_, hven::SolveStatus::kOptimal)
        << "the hand-eliminated reference problem must solve before it can be compared against";
    const Eigen::VectorXd reference_solution = reference_prob.return_vars();
    ASSERT_NEAR(reference_solution[0], 2.0, 1e-6);
    ASSERT_NEAR(reference_solution[1], 4.0, 1e-6);

    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {1.0, 2.0, 3.0});
    nlp_var_bounds_add_pair_sum_con(prob, 0, 2, 6.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    Eigen::VectorXd guess(3);
    guess << 0.0, -5.0, 0.0;
    const auto result = nlp_var_bounds_solve(prob, guess);

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], 7.0);
    EXPECT_NEAR(solution[0], reference_solution[0], 1e-6);
    EXPECT_NEAR(solution[2], reference_solution[1], 1e-6);
}

// The fixed variable is coupled to a free one through an objective Hessian
// cross-term:
//
//   min (x0 + x1)^2 + (x0 - 1)^2 + (x2 - 1)^2   s.t. x2 = 1,   x1 fixed at 7
//
// Eliminating x1 leaves min (y0 + 7)^2 + (y0 - 1)^2, whose optimum is y0 = -3.
TEST(NlpVarBoundsReduction, FixedVariableCoupledThroughObjectiveHessian) {
    tycho::solvers::OptimizationProblem reference_prob;
    nlp_var_bounds_add_shifted_square(reference_prob, 0, -7.0);
    nlp_var_bounds_add_shifted_square(reference_prob, 0, 1.0);
    nlp_var_bounds_add_shifted_square(reference_prob, 1, 1.0);
    nlp_var_bounds_add_single_sum_con(reference_prob, 1, 1.0);

    const auto reference = nlp_var_bounds_solve(reference_prob, Eigen::VectorXd::Zero(2));
    ASSERT_EQ(reference.status_, hven::SolveStatus::kOptimal)
        << "the hand-eliminated reference problem must solve before it can be compared against";
    const Eigen::VectorXd reference_solution = reference_prob.return_vars();
    ASSERT_NEAR(reference_solution[0], -3.0, 1e-6);
    ASSERT_NEAR(reference_solution[1], 1.0, 1e-6);

    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_pair_square(prob, 0, 1);
    nlp_var_bounds_add_shifted_square(prob, 0, 1.0);
    nlp_var_bounds_add_shifted_square(prob, 2, 1.0);
    nlp_var_bounds_add_single_sum_con(prob, 2, 1.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(3));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], 7.0);
    EXPECT_NEAR(solution[0], reference_solution[0], 1e-6);
    EXPECT_NEAR(solution[2], reference_solution[1], 1e-6);
    EXPECT_NEAR(solution[0], -3.0, 1e-6);
}

// The fixed variable sits inside a constraint's Jacobian row:
//
//   min sum (x_i - c_i)^2, c = (1, 2, 3)   s.t. x0 + x1 = 3,   x1 fixed at 7
//
// The constrained optimum has x0 = 3 - 7 = -4, and x1 keeps its pinned value.
TEST(NlpVarBoundsReduction, FixedVariableInsideConstraintJacobian) {
    tycho::solvers::OptimizationProblem reference_prob;
    nlp_var_bounds_add_separable_objective(reference_prob, {1.0, 3.0});
    nlp_var_bounds_add_single_sum_con(reference_prob, 0, -4.0);

    const auto reference = nlp_var_bounds_solve(reference_prob, Eigen::VectorXd::Zero(2));
    ASSERT_EQ(reference.status_, hven::SolveStatus::kOptimal)
        << "the hand-eliminated reference problem must solve before it can be compared against";
    const Eigen::VectorXd reference_solution = reference_prob.return_vars();
    ASSERT_NEAR(reference_solution[0], -4.0, 1e-6);
    ASSERT_NEAR(reference_solution[1], 3.0, 1e-6);

    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {1.0, 2.0, 3.0});
    nlp_var_bounds_add_pair_sum_con(prob, 0, 1, 3.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(3));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], 7.0);
    EXPECT_NEAR(solution[0], reference_solution[0], 1e-6);
    EXPECT_NEAR(solution[2], reference_solution[1], 1e-6);
    EXPECT_NEAR(solution[0], -4.0, 1e-6);
}

// Two fixed variables interleaved with three free ones, with the constraint
// spanning only the free ones.
// min sum (x_i - c_i)^2, c = (1..5), s.t. x0 + x2 + x4 = 6, x1 = -2, x3 = 10.
// On the free block the optimum is (0, 2, 4).
TEST(NlpVarBoundsReduction, TwoInterleavedFixedVariablesSolve) {
    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {1.0, 2.0, 3.0, 4.0, 5.0});
    nlp_var_bounds_add_triple_sum_con(prob, 0, 2, 4, 6.0);
    prob.add_variable_bound(1, -2.0, -2.0);
    prob.add_variable_bound(3, 10.0, 10.0);

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(5));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], -2.0);
    EXPECT_DOUBLE_EQ(solution[3], 10.0);
    EXPECT_NEAR(solution[0], 0.0, 1e-6);
    EXPECT_NEAR(solution[2], 2.0, 1e-6);
    EXPECT_NEAR(solution[4], 4.0, 1e-6);
}

// The coupled problem with an objective that declares a sparse Hessian, so the
// reduced Hessian fill meets a nontrivial advance predicate.
TEST(NlpVarBoundsReduction, SparseHessianFunctionUnderElimination) {
    tycho::solvers::OptimizationProblem reference_prob;
    nlp_var_bounds_add_shifted_square(reference_prob, 0, -7.0);
    nlp_var_bounds_add_shifted_square(reference_prob, 0, 1.0);
    nlp_var_bounds_add_shifted_square(reference_prob, 1, 1.0);
    nlp_var_bounds_add_single_sum_con(reference_prob, 1, 1.0);

    const auto reference = nlp_var_bounds_solve(reference_prob, Eigen::VectorXd::Zero(2));
    ASSERT_EQ(reference.status_, hven::SolveStatus::kOptimal)
        << "the hand-eliminated reference problem must solve before it can be compared against";
    const Eigen::VectorXd reference_solution = reference_prob.return_vars();
    ASSERT_NEAR(reference_solution[0], -3.0, 1e-6);
    ASSERT_NEAR(reference_solution[1], 1.0, 1e-6);

    tycho::solvers::OptimizationProblem prob;
    prob.add_objective(tycho::vf::GenericFunction<-1, 1>(NlpVarBoundsSparseHessianQuad()),
                       (Eigen::VectorXi(3) << 0, 1, 2).finished());
    nlp_var_bounds_add_single_sum_con(prob, 2, 1.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(3));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], 7.0);
    // Derivatives here are finite-difference, so this is compared a little
    // looser than the analytic problems above.
    EXPECT_NEAR(solution[0], reference_solution[0], 1e-5);
    EXPECT_NEAR(solution[2], reference_solution[1], 1e-5);
}

// A fixed variable alongside an active inequality:
//
//   min sum (x_i - c_i)^2, c = (1, 2, 3)   s.t. x0 + x1 = 3, x2 <= 1,
//                                               x1 fixed at 7
//
// The equality forces x0 = -4 and the inequality cuts x2 off at 1.
TEST(NlpVarBoundsReduction, FixedVariableWithActiveInequality) {
    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {1.0, 2.0, 3.0});
    nlp_var_bounds_add_pair_sum_con(prob, 0, 1, 3.0);
    nlp_var_bounds_add_upper_iq_con(prob, 2, 1.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    const auto result = nlp_var_bounds_solve(prob, Eigen::VectorXd::Zero(3));

    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    ASSERT_NE(prob.problem_, nullptr);
    EXPECT_EQ(prob.problem_->num_inequality_rows(), 1);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], 7.0);
    EXPECT_NEAR(solution[0], -4.0, 1e-6);
    EXPECT_NEAR(solution[2], 1.0, 1e-5); // approached from below through the barrier
}

// A configuration that throws is not remembered as committed: both solves of
// the all-fixed problem throw, and correcting the bounds lets the same problem
// solve normally.
TEST(NlpVarBoundsReduction, AThrownConfigurationIsNotCommitted) {
    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {1.0, 2.0});
    nlp_var_bounds_add_pair_sum_con(prob, 0, 1, 6.0);
    prob.add_variable_bound(0, 4.0, 4.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    prob.set_vars(Eigen::VectorXd::Zero(2));

    try {
        prob.solve(&ipm);
        FAIL() << "expected std::invalid_argument for an all-fixed problem";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("all 2 primal variables are fixed"), std::string::npos)
            << e.what();
    }
    try {
        prob.solve(&ipm);
        FAIL() << "expected the second solve to fail the same way";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("all 2 primal variables are fixed"), std::string::npos)
            << e.what();
    }

    // Correcting the bounds reduces properly and solves:
    // min (y-1)^2 + (7-2)^2 s.t. y + 7 = 6, so the free variable is -1.
    prob.clear_variable_bounds();
    prob.add_variable_bound(1, 7.0, 7.0);
    prob.set_vars(Eigen::VectorXd::Zero(2));
    const auto result = prob.solve(&ipm);
    EXPECT_EQ(result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(solution[1], 7.0);
    EXPECT_NEAR(solution[0], -1.0, 1e-6);
}

// One solver instance, three solves, different bounds in between: each solve
// reclassifies the current bounds.
TEST(NlpVarBoundsReduction, SecondSolveAfterBoundChangeUsesTheNewValue) {
    tycho::solvers::OptimizationProblem prob;
    nlp_var_bounds_add_separable_objective(prob, {1.0, 2.0, 3.0});
    nlp_var_bounds_add_pair_sum_con(prob, 0, 2, 6.0);
    prob.add_variable_bound(1, 7.0, 7.0);

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;

    prob.set_vars(Eigen::VectorXd::Zero(3));
    const auto first = prob.solve(&ipm);
    ASSERT_EQ(first.status_, hven::SolveStatus::kOptimal);
    EXPECT_DOUBLE_EQ(prob.return_vars()[1], 7.0);

    prob.clear_variable_bounds();
    prob.add_variable_bound(1, 9.0, 9.0);
    prob.set_vars(Eigen::VectorXd::Zero(3));
    const auto second = prob.solve(&ipm);
    EXPECT_EQ(second.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd second_solution = prob.return_vars();
    EXPECT_DOUBLE_EQ(second_solution[1], 9.0);
    EXPECT_NEAR(second_solution[0], 2.0, 1e-6);
    EXPECT_NEAR(second_solution[2], 4.0, 1e-6);

    prob.clear_variable_bounds();
    prob.set_vars(Eigen::VectorXd::Zero(3));
    const auto third = prob.solve(&ipm);
    EXPECT_EQ(third.status_, hven::SolveStatus::kOptimal);
    EXPECT_NEAR(prob.return_vars()[1], 2.0, 1e-6);
}
