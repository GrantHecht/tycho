///////////////////////////////////////////////////////////////////////////////
// The transcribed problem: the declaration a transcription fills, the layout
// it hands to a TranscribedProblem, and the agreement between a VectorFunction
// problem and the same problem written as an hven::Nlp.
///////////////////////////////////////////////////////////////////////////////

#include <tycho/tycho.h>

#include "tycho/detail/solvers_vf/transcribed_problem.h"
#include "tycho/detail/solvers_vf/transcription_declaration.h"

#include <hven/model/nlp.h>
#include <hven/model/structure_identity.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using tycho::vf::Arguments;
using tycho::vf::GenericFunction;

namespace {

constexpr double transcribed_problem_inf = std::numeric_limits<double>::infinity();

/// One small problem, built the same way every time it is asked for:
///
///   min  (x0 - 1)^2 + (x1 - 2)^2 + (x2 - 3)^2
///   s.t. x0 + x1 + x2 - 3 = 0
///        0.5 + x1 - x0 <= 0
///        x0 >= 0.25
///
/// Three variables, one equality row and one inequality row.
void transcribed_problem_build_shared(tycho::solvers::OptimizationProblem &prob) {
    prob.set_vars((Eigen::VectorXd(3) << 0.5, 1.5, 1.0).finished());

    const Eigen::VectorXi all3 = (Eigen::VectorXi(3) << 0, 1, 2).finished();
    {
        auto args = Arguments<3>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        auto x2 = args.coeff<2>();
        prob.add_objective(GenericFunction<-1, 1>((x0 - 1.0) * (x0 - 1.0) +
                                                  (x1 - 2.0) * (x1 - 2.0) +
                                                  (x2 - 3.0) * (x2 - 3.0)),
                           all3);
    }
    {
        auto args = Arguments<3>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        auto x2 = args.coeff<2>();
        prob.add_equal_con(GenericFunction<-1, -1>(x0 + x1 + x2 - 3.0), all3);
    }
    {
        auto args = Arguments<3>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob.add_inequal_con(GenericFunction<-1, -1>(0.5 + x1 - x0), all3);
    }
    prob.add_variable_bound(0, 0.25, transcribed_problem_inf);
}

/// The same problem written directly against hven's callback NLP.
///
///   min  (x0 - 1)^2 + (x1 - 2)^2
///   s.t. x0^2 + x1^2 = 4
///        x0 >= 1.2
struct transcribed_problem_circle_nlp final : hven::Nlp {
    hven::NlpDimensions dimensions() const override { return {2, 1, 2, 2}; }

    void bounds(hven::VecRef x_lower, hven::VecRef x_upper, hven::VecRef g_lower,
                hven::VecRef g_upper) const override {
        x_lower << 1.2, -hven::kInfinity;
        x_upper.setConstant(hven::kInfinity);
        g_lower << 4.0;
        g_upper << 4.0;
    }

    double eval_f(hven::ConstVecRef x) const override {
        const double a = x[0] - 1.0;
        const double b = x[1] - 2.0;
        return a * a + b * b;
    }

    void eval_grad_f(hven::ConstVecRef x, hven::VecRef grad) const override {
        grad << 2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0);
    }

    void eval_g(hven::ConstVecRef x, hven::VecRef g) const override {
        g[0] = x[0] * x[0] + x[1] * x[1];
    }

    void jacobian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const override {
        rows << 0, 0;
        cols << 0, 1;
    }

    void eval_jacobian(hven::ConstVecRef x, hven::VecRef values) const override {
        values << 2.0 * x[0], 2.0 * x[1];
    }

    void hessian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const override {
        rows << 0, 1;
        cols << 0, 1;
    }

    void eval_hessian(hven::ConstVecRef, double obj_factor, hven::ConstVecRef lambda,
                      hven::VecRef values) const override {
        const double diagonal = 2.0 * obj_factor + 2.0 * lambda[0];
        values << diagonal, diagonal;
    }

    std::string name() const override { return "transcribed_problem_circle_nlp"; }
};

/// The same objective over the annulus 1 <= x0^2 + x1^2 <= 3 as a one-row
/// range constraint.
struct transcribed_problem_annulus_nlp final : hven::Nlp {
    hven::NlpDimensions dimensions() const override { return {2, 1, 2, 2}; }

    void bounds(hven::VecRef x_lower, hven::VecRef x_upper, hven::VecRef g_lower,
                hven::VecRef g_upper) const override {
        x_lower.setConstant(-hven::kInfinity);
        x_upper.setConstant(hven::kInfinity);
        g_lower << 1.0;
        g_upper << 3.0;
    }

    double eval_f(hven::ConstVecRef x) const override {
        const double a = x[0] - 1.0;
        const double b = x[1] - 2.0;
        return a * a + b * b;
    }

    void eval_grad_f(hven::ConstVecRef x, hven::VecRef grad) const override {
        grad << 2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0);
    }

    void eval_g(hven::ConstVecRef x, hven::VecRef g) const override {
        g[0] = x[0] * x[0] + x[1] * x[1];
    }

    void jacobian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const override {
        rows << 0, 0;
        cols << 0, 1;
    }

    void eval_jacobian(hven::ConstVecRef x, hven::VecRef values) const override {
        values << 2.0 * x[0], 2.0 * x[1];
    }

    void hessian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const override {
        rows << 0, 1;
        cols << 0, 1;
    }

    void eval_hessian(hven::ConstVecRef, double obj_factor, hven::ConstVecRef lambda,
                      hven::VecRef values) const override {
        const double diagonal = 2.0 * obj_factor + 2.0 * lambda[0];
        values << diagonal, diagonal;
    }

    std::string name() const override { return "transcribed_problem_annulus_nlp"; }
};

/// Adds one one-row equality piece applied three times, every application writing
/// row 0, and marks its rows as shared.
void transcribed_problem_add_shared_row(tycho::solvers::TranscriptionDeclaration &declaration) {
    Eigen::MatrixXi vindex(2, 3);
    vindex << 0, 0, 0, 1, 1, 1;
    Eigen::MatrixXi cindex = Eigen::MatrixXi::Zero(1, 3);
    auto args = Arguments<2>();
    tycho::solvers::ConstraintFunction piece(GenericFunction<-1, -1>(args.squared_norm() - 1.0),
                                             vindex, cindex);
    const int shared = declaration.add_equality(piece, tycho::solvers::ThreadingFlags::kMainThread);
    declaration.equality(shared).index_data.unique_constraints = false;
}

/// Builds a small HangingChain-shaped phase: a one-state, one-control chain
/// ODE under LGL5 collocation with an integral parameter function that
/// accumulates the chain's arc length into one static-parameter row across
/// every segment. The accumulator piece and every segment's integrand piece
/// all write that same row, which is what shares a constraint row: the
/// equality pieces' claimed row total runs past the declared equality-row
/// count by one row per segment.
std::shared_ptr<tycho::oc::ODEPhaseBase>
transcribed_problem_build_hanging_chain_phase(int num_segments) {
    auto ode = tycho::ODEBuilder(1, 1)
                   .define([](auto &args) { return args.u_var(0); })
                   .var_names({{"x", 0}, {"t", 1}, {"u", 2}})
                   .build();

    constexpr double a = 1.0;
    constexpr double b = 3.0;
    constexpr double L = 4.0;

    std::vector<Eigen::VectorXd> traj_ig;
    traj_ig.reserve(std::size_t(num_segments) + 1);
    for (int i = 0; i <= num_segments; i++) {
        const double s = static_cast<double>(i) / num_segments;
        Eigen::VectorXd pt(3);
        pt << a + (b - a) * s, s, (b - a);
        traj_ig.push_back(pt);
    }

    auto phase = ode.phase(tycho::TranscriptionModes::LGL5, traj_ig, num_segments);

    Eigen::VectorXd sp(1);
    sp[0] = L;
    phase.set_static_params(sp);

    auto len_args = Arguments<1>();
    auto lu = len_args.coeff<0>();
    auto length_expr = sqrt(1.0 + lu * lu);
    phase.add_integral_param_function(GenericFunction<-1, 1>(length_expr), {"u"}, 0);

    auto phase_ptr = phase.base_ptr();
    phase_ptr->transcribe();
    return phase_ptr;
}

} // namespace

TEST(TranscribedProblem, VectorFunctionProblemMatchesTheSameNlp) {
    tycho::solvers::OptimizationProblem prob;
    const Eigen::VectorXd start = (Eigen::VectorXd(2) << 1.5, 1.0).finished();
    prob.set_vars(start);
    const Eigen::VectorXi both = (Eigen::VectorXi(2) << 0, 1).finished();
    {
        auto args = Arguments<2>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob.add_objective(
            GenericFunction<-1, 1>((x0 - 1.0) * (x0 - 1.0) + (x1 - 2.0) * (x1 - 2.0)), both);
    }
    {
        auto args = Arguments<2>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob.add_equal_con(GenericFunction<-1, -1>(x0 * x0 + x1 * x1 - 4.0), both);
    }
    prob.add_variable_bound(0, 1.2, transcribed_problem_inf);

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;

    const auto vf_result = prob.solve(ipm);
    ASSERT_EQ(vf_result.status_, hven::SolveStatus::kOptimal);

    hven::IpmOptions manual_options = ipm.options();
    manual_options.phases = {hven::IpmPhase::kOptimize};
    hven::IpmSolver manual_solver(manual_options);
    hven::Problem manual_problem(std::make_shared<transcribed_problem_circle_nlp>());
    const hven::IpmResult manual_result = manual_solver.solve(manual_problem, start);
    ASSERT_EQ(manual_result.status, hven::SolveStatus::kOptimal);

    const Eigen::VectorXd vf_x = prob.return_vars();
    ASSERT_EQ(vf_x.size(), manual_result.x.size());
    for (Eigen::Index i = 0; i < vf_x.size(); i++) {
        EXPECT_NEAR(vf_x[i], manual_result.x[i], 1e-8);
    }
    ASSERT_EQ(vf_result.eq_lmults_.size(), 1);
    ASSERT_EQ(manual_result.lambda.size(), 1);
    EXPECT_NEAR(vf_result.eq_lmults_[0], manual_result.lambda[0], 1e-6);
    ASSERT_EQ(vf_result.bound_lmults_.size(), manual_result.z.size());
    ASSERT_EQ(vf_result.bound_lmults_.size(), 2);
    EXPECT_GT(std::abs(vf_result.bound_lmults_[0]), 1e-3);
    for (Eigen::Index i = 0; i < vf_result.bound_lmults_.size(); i++) {
        EXPECT_NEAR(vf_result.bound_lmults_[i], manual_result.z[i], 1e-6);
    }

    prob.set_vars(start);
    tycho::solvers::SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    const auto sqp_result = prob.solve(sqp);
    ASSERT_EQ(sqp_result.status_, hven::SolveStatus::kOptimal);
    const Eigen::VectorXd sqp_x = prob.return_vars();
    ASSERT_EQ(sqp_x.size(), vf_x.size());
    for (Eigen::Index i = 0; i < sqp_x.size(); i++) {
        EXPECT_NEAR(sqp_x[i], vf_x[i], 1e-6);
    }
}

TEST(TranscribedProblem, VectorFunctionInequalitiesMatchTheSameNlp) {
    tycho::solvers::OptimizationProblem prob;
    const Eigen::VectorXd start = (Eigen::VectorXd(2) << 0.8, 0.8).finished();
    prob.set_vars(start);
    const Eigen::VectorXi both = (Eigen::VectorXi(2) << 0, 1).finished();
    {
        auto args = Arguments<2>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob.add_objective(
            GenericFunction<-1, 1>((x0 - 1.0) * (x0 - 1.0) + (x1 - 2.0) * (x1 - 2.0)), both);
    }
    {
        auto args = Arguments<2>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob.add_inequal_con(GenericFunction<-1, -1>(x0 * x0 + x1 * x1 - 3.0), both);
    }
    {
        auto args = Arguments<2>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob.add_inequal_con(GenericFunction<-1, -1>(1.0 - x0 * x0 - x1 * x1), both);
    }

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    const auto vf_result = prob.solve(ipm);
    ASSERT_EQ(vf_result.status_, hven::SolveStatus::kOptimal);

    hven::IpmOptions manual_options = ipm.options();
    manual_options.phases = {hven::IpmPhase::kOptimize};
    hven::IpmSolver manual_solver(manual_options);
    hven::Problem manual_problem(std::make_shared<transcribed_problem_annulus_nlp>());
    const hven::IpmResult manual_result = manual_solver.solve(manual_problem, start);
    ASSERT_EQ(manual_result.status, hven::SolveStatus::kOptimal);

    const Eigen::VectorXd vf_x = prob.return_vars();
    ASSERT_EQ(vf_x.size(), manual_result.x.size());
    for (Eigen::Index i = 0; i < vf_x.size(); i++) {
        EXPECT_NEAR(vf_x[i], manual_result.x[i], 1e-6);
    }
    ASSERT_EQ(vf_result.iq_lmults_.size(), 2);
    ASSERT_EQ(manual_result.lambda.size(), 1);
    EXPECT_NEAR(manual_result.lambda[0], vf_result.iq_lmults_[0] - vf_result.iq_lmults_[1], 1e-5);
}

TEST(TranscribedProblem, TheDeclarationCarriesWhatTheTranscriptionDeclared) {
    tycho::solvers::OptimizationProblem prob;
    transcribed_problem_build_shared(prob);
    prob.transcribe();
    ASSERT_NE(prob.problem_, nullptr);

    const auto &declared = prob.problem_->declaration();
    EXPECT_EQ(declared.primal_vars, 3);
    EXPECT_EQ(declared.equality_rows, 1);
    EXPECT_EQ(declared.inequality_rows, 1);
    EXPECT_EQ(declared.fixing_rows, 0);
    EXPECT_EQ(declared.partition_count, std::max(prob.num_partitions_, 1));

    ASSERT_EQ(declared.objectives.size(), 1u);
    ASSERT_EQ(declared.equality_constraints.size(), 1u);
    ASSERT_EQ(declared.inequality_constraints.size(), 1u);

    const auto expected_mode = [](bool thread_safe) {
        return thread_safe ? hven::ThreadingFlags::kRoundRobin : hven::ThreadingFlags::kMainThread;
    };
    EXPECT_EQ(declared.objectives[0].get_thread_mode(),
              expected_mode(declared.objectives[0].function.thread_safe()));
    EXPECT_EQ(declared.equality_constraints[0].get_thread_mode(),
              expected_mode(declared.equality_constraints[0].function.thread_safe()));
    EXPECT_EQ(declared.inequality_constraints[0].get_thread_mode(),
              expected_mode(declared.inequality_constraints[0].function.thread_safe()));

    ASSERT_EQ(declared.variable_bounds.size(), 1u);
    EXPECT_EQ(declared.variable_bounds[0].index, 0);
    EXPECT_DOUBLE_EQ(declared.variable_bounds[0].lower, 0.25);
    EXPECT_EQ(declared.variable_bounds[0].upper, transcribed_problem_inf);
}

TEST(TranscribedProblem, TwoConstructionsDeclareTheSameProblem) {
    tycho::solvers::OptimizationProblem first;
    tycho::solvers::OptimizationProblem second;
    transcribed_problem_build_shared(first);
    transcribed_problem_build_shared(second);
    first.transcribe();
    second.transcribe();
    ASSERT_NE(first.problem_, nullptr);
    ASSERT_NE(second.problem_, nullptr);

    EXPECT_TRUE(hven::declaration_key(first.problem_->declaration()) ==
                hven::declaration_key(second.problem_->declaration()));
}

TEST(TranscribedProblem, AnInvertedBoundIsRefusedWhereItIsDeclared) {
    tycho::solvers::OptimizationProblem prob;
    transcribed_problem_build_shared(prob);
    EXPECT_THROW(prob.add_variable_bound(1, 2.0, 1.0), std::invalid_argument);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(prob.add_variable_bound(1, nan, 1.0), std::invalid_argument);
    EXPECT_THROW(prob.add_variable_bound(-1, 0.0, 1.0), std::invalid_argument);
}

TEST(TranscribedProblem, AnEmptyBoundIntersectionIsRefusedAtTheLayout) {
    tycho::solvers::OptimizationProblem prob;
    transcribed_problem_build_shared(prob);
    prob.add_variable_bound(1, -1.0, 0.0);
    prob.add_variable_bound(1, 1.0, 2.0);
    EXPECT_THROW(prob.transcribe(), std::invalid_argument);
}

TEST(TranscribedProblem, ASharedRowStillRefusesAWrongInequalityCount) {
    tycho::solvers::TranscriptionDeclaration declaration(1);
    transcribed_problem_add_shared_row(declaration);

    Eigen::MatrixXi vindex(2, 1);
    vindex << 0, 1;
    Eigen::MatrixXi cindex(1, 1);
    cindex << 0;
    auto args = Arguments<2>();
    tycho::solvers::ConstraintFunction piece(GenericFunction<-1, -1>(args.squared_norm() - 0.5),
                                             vindex, cindex);
    declaration.add_inequality(piece, tycho::solvers::ThreadingFlags::kMainThread);

    EXPECT_THROW(declaration.lay(2, 1, 2), std::invalid_argument);
}

TEST(TranscribedProblem, ASharedRowDeclaresItsOvercount) {
    tycho::solvers::TranscriptionDeclaration declaration(1);
    transcribed_problem_add_shared_row(declaration);

    const auto problem = declaration.lay(2, 1, 0);
    ASSERT_NE(problem, nullptr);
    EXPECT_EQ(problem->num_variables(), 2);
    EXPECT_EQ(problem->num_equality_rows(), 1);
    EXPECT_EQ(problem->declaration().equality_constraints.size(), 1u);
    EXPECT_EQ(problem->declaration().equality_shared_row_overcount, 2);
    EXPECT_NO_THROW(problem->declaration().validate());
}

TEST(TranscribedProblem, AnExtremeEqualityRowCountIsRefused) {
    tycho::solvers::TranscriptionDeclaration declaration(1);
    transcribed_problem_add_shared_row(declaration);

    EXPECT_THROW(declaration.lay(2, std::numeric_limits<int>::min(), 0), std::invalid_argument);
}

TEST(TranscribedProblem, NoSharedRowMeansNoOvercount) {
    tycho::solvers::OptimizationProblem prob;
    transcribed_problem_build_shared(prob);
    prob.transcribe();
    ASSERT_NE(prob.problem_, nullptr);

    EXPECT_EQ(prob.problem_->declaration().equality_shared_row_overcount, 0);
}

TEST(TranscribedProblem, TheHangingChainDeclaresItsSharedRowOvercount) {
    for (int num_segments : {4, 7}) {
        SCOPED_TRACE(num_segments);
        auto phase = transcribed_problem_build_hanging_chain_phase(num_segments);
        ASSERT_NE(phase->problem_, nullptr);
        EXPECT_EQ(phase->problem_->declaration().equality_shared_row_overcount, num_segments);
    }
}

TEST(TranscribedProblem, DefaultPartitionCount) {
    tycho::solvers::OptimizationProblem prob;
    EXPECT_EQ(prob.num_partitions_, tycho::solvers::BackendProblemBase::default_num_partitions());
}
