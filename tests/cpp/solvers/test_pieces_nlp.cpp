///////////////////////////////////////////////////////////////////////////////
// The callback NLP tycho builds from a declaration: analytic derivatives
// checked against central differences, the lower-triangle Hessian structure,
// agreement of the two engines on one small problem, and the IPM-to-SQP warm
// start hand-off.
///////////////////////////////////////////////////////////////////////////////

#include "solver_test_utils.h"

#include "tycho/detail/solvers_vf/optimization_problem.h"
#include "tycho/detail/solvers_vf/transcribed_problem.h"

#include <hven/model/nlp.h>

#include <gtest/gtest.h>

#include <limits>
#include <memory>

#include <Eigen/Core>

namespace {

constexpr double pieces_nlp_inf = std::numeric_limits<double>::infinity();

// A four-variable problem with a nonlinear objective, two nonlinear equality
// pieces, one inequality piece, and one variable bound.
std::unique_ptr<tycho::solvers::OptimizationProblem> pieces_nlp_build_problem() {
    using tycho::vf::Arguments;
    using tycho::vf::GenericFunction;

    auto prob = std::make_unique<tycho::solvers::OptimizationProblem>();
    prob->set_num_partitions(1);
    prob->set_vars((Eigen::VectorXd(4) << 0.5, 0.75, 0.4375, 0.1).finished());
    const Eigen::VectorXi all4 = (Eigen::VectorXi(4) << 0, 1, 2, 3).finished();

    {
        auto args = Arguments<4>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        auto x2 = args.coeff<2>();
        auto x3 = args.coeff<3>();
        auto objective = (x0 - 0.5) * (x0 - 0.5) + (x1 - 0.5) * (x1 - 0.5) +
                         (x2 - 0.5) * (x2 - 0.5) + (x3 - 1.0) * (x3 - 1.0) + 0.5 * x0 * x1;
        prob->add_objective(GenericFunction<-1, 1>(objective), all4);
    }
    {
        auto args = Arguments<4>();
        auto x0 = args.coeff<0>();
        auto x1 = args.coeff<1>();
        prob->add_equal_con(GenericFunction<-1, -1>(x0 * x0 + x1 - 1.0), all4);
    }
    {
        auto args = Arguments<4>();
        auto x1 = args.coeff<1>();
        auto x2 = args.coeff<2>();
        prob->add_equal_con(GenericFunction<-1, -1>(x1 * x1 + x2 - 1.0), all4);
    }
    {
        auto args = Arguments<4>();
        auto x3 = args.coeff<3>();
        prob->add_inequal_con(GenericFunction<-1, -1>(x3 - 0.25), all4);
    }
    prob->add_variable_bound(0, -2.0, pieces_nlp_inf);
    return prob;
}

Eigen::MatrixXd pieces_nlp_jacobian(const hven::Nlp &nlp, const Eigen::VectorXd &x) {
    const hven::NlpDimensions dims = nlp.dimensions();
    hven::IndexVec rows(dims.jacobian_nonzeros);
    hven::IndexVec cols(dims.jacobian_nonzeros);
    nlp.jacobian_structure(rows, cols);
    Eigen::VectorXd values(dims.jacobian_nonzeros);
    nlp.eval_jacobian(x, values);

    Eigen::MatrixXd jac = Eigen::MatrixXd::Zero(dims.m, dims.n);
    for (hven::Index k = 0; k < dims.jacobian_nonzeros; ++k) {
        jac(rows[k], cols[k]) += values[k];
    }
    return jac;
}

Eigen::VectorXd pieces_nlp_lagrangian_gradient(const hven::Nlp &nlp, const Eigen::VectorXd &x,
                                               double obj_factor, const Eigen::VectorXd &lambda) {
    const hven::NlpDimensions dims = nlp.dimensions();
    Eigen::VectorXd grad(dims.n);
    nlp.eval_grad_f(x, grad);
    grad *= obj_factor;
    grad += pieces_nlp_jacobian(nlp, x).transpose() * lambda;
    return grad;
}

} // namespace

TEST(PiecesNlp, ObjectiveGradientMatchesCentralDifferences) {
    auto prob = pieces_nlp_build_problem();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);
    auto nlp = prob->problem_->make_nlp();

    const hven::NlpDimensions dims = nlp->dimensions();
    ASSERT_EQ(dims.n, 4);
    ASSERT_EQ(dims.m, 3);

    Eigen::VectorXd x(4);
    x << 0.4, 0.6, 0.8, 0.2;
    Eigen::VectorXd grad(4);
    nlp->eval_grad_f(x, grad);

    constexpr double h = 1e-6;
    for (Eigen::Index j = 0; j < dims.n; ++j) {
        Eigen::VectorXd xp = x;
        Eigen::VectorXd xm = x;
        xp[j] += h;
        xm[j] -= h;
        const double fd = (nlp->eval_f(xp) - nlp->eval_f(xm)) / (2.0 * h);
        EXPECT_NEAR(grad[j], fd, 1e-6) << "gradient component " << j;
    }
}

TEST(PiecesNlp, ConstraintJacobianMatchesCentralDifferences) {
    auto prob = pieces_nlp_build_problem();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);
    auto nlp = prob->problem_->make_nlp();

    const hven::NlpDimensions dims = nlp->dimensions();
    Eigen::VectorXd x(4);
    x << 0.4, 0.6, 0.8, 0.2;
    const Eigen::MatrixXd jac = pieces_nlp_jacobian(*nlp, x);

    constexpr double h = 1e-6;
    for (Eigen::Index j = 0; j < dims.n; ++j) {
        Eigen::VectorXd xp = x;
        Eigen::VectorXd xm = x;
        xp[j] += h;
        xm[j] -= h;
        Eigen::VectorXd gp(dims.m);
        Eigen::VectorXd gm(dims.m);
        nlp->eval_g(xp, gp);
        nlp->eval_g(xm, gm);
        for (Eigen::Index i = 0; i < dims.m; ++i) {
            const double fd = (gp[i] - gm[i]) / (2.0 * h);
            EXPECT_NEAR(jac(i, j), fd, 1e-6) << "Jacobian entry (" << i << ", " << j << ")";
        }
    }
}

TEST(PiecesNlp, LagrangianHessianMatchesCentralDifferences) {
    auto prob = pieces_nlp_build_problem();
    prob->transcribe();
    ASSERT_TRUE(prob->problem_);
    auto nlp = prob->problem_->make_nlp();

    const hven::NlpDimensions dims = nlp->dimensions();
    Eigen::VectorXd x(4);
    x << 0.4, 0.6, 0.8, 0.2;
    Eigen::VectorXd lambda(3);
    lambda << 0.7, -0.4, 0.3;

    hven::IndexVec hrows(dims.hessian_nonzeros);
    hven::IndexVec hcols(dims.hessian_nonzeros);
    nlp->hessian_structure(hrows, hcols);
    for (hven::Index k = 0; k < dims.hessian_nonzeros; ++k) {
        EXPECT_GE(hrows[k], hcols[k]) << "Hessian entry " << k;
    }

    constexpr double h = 1e-6;
    for (const double obj_factor : {0.0, 1.0, 2.5}) {
        Eigen::VectorXd hvals(dims.hessian_nonzeros);
        nlp->eval_hessian(x, obj_factor, lambda, hvals);
        Eigen::MatrixXd hess = Eigen::MatrixXd::Zero(dims.n, dims.n);
        for (hven::Index k = 0; k < dims.hessian_nonzeros; ++k) {
            hess(hrows[k], hcols[k]) += hvals[k];
        }

        for (Eigen::Index j = 0; j < dims.n; ++j) {
            Eigen::VectorXd xp = x;
            Eigen::VectorXd xm = x;
            xp[j] += h;
            xm[j] -= h;
            const Eigen::VectorXd gp =
                pieces_nlp_lagrangian_gradient(*nlp, xp, obj_factor, lambda);
            const Eigen::VectorXd gm =
                pieces_nlp_lagrangian_gradient(*nlp, xm, obj_factor, lambda);
            for (Eigen::Index i = j; i < dims.n; ++i) {
                const double fd = (gp[i] - gm[i]) / (2.0 * h);
                EXPECT_NEAR(hess(i, j), fd, 1e-4)
                    << "Hessian entry (" << i << ", " << j << "), obj_factor " << obj_factor;
            }
        }
    }
}

TEST(PiecesNlp, IpmAndSqpReachTheSamePoint) {
    auto prob_ipm = pieces_nlp_build_problem();
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    const tycho::solvers::SolveResult ipm_result = prob_ipm->solve(&ipm);
    ASSERT_TRUE(ipm_result.converged());

    auto prob_sqp = pieces_nlp_build_problem();
    tycho::solvers::SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    const tycho::solvers::SolveResult sqp_result = prob_sqp->solve(&sqp);
    ASSERT_TRUE(sqp_result.converged());

    const Eigen::VectorXd x_ipm = prob_ipm->return_vars();
    const Eigen::VectorXd x_sqp = prob_sqp->return_vars();
    ASSERT_EQ(x_ipm.size(), x_sqp.size());
    for (Eigen::Index i = 0; i < x_ipm.size(); ++i) {
        EXPECT_NEAR(x_ipm[i], x_sqp[i], 1e-6) << "variable " << i;
    }
}

TEST(PiecesNlp, IpmWarmStartIsAcceptedBySqp) {
    const Eigen::VectorXd start = (Eigen::VectorXd(4) << -1.0, 0.0, 1.0, 2.0).finished();

    auto prob_ipm = pieces_nlp_build_problem();
    prob_ipm->set_vars(start);
    tycho::solvers::IpmSolver ipm;
    TychoTest::quiet_ipm(ipm);
    ipm.options().common.threads = 1;
    const tycho::solvers::SolveResult ipm_result = prob_ipm->solve(&ipm);
    ASSERT_TRUE(ipm_result.converged());
    ASSERT_FALSE(ipm_result.warm_.empty());

    auto prob_sqp_cold = pieces_nlp_build_problem();
    prob_sqp_cold->set_vars(start);
    tycho::solvers::SqpSolver sqp_cold;
    sqp_cold.options().common.verbosity = hven::Verbosity::kSilent;
    sqp_cold.options().common.threads = 1;
    const tycho::solvers::SolveResult cold_result = prob_sqp_cold->solve(&sqp_cold);
    ASSERT_TRUE(cold_result.converged());
    ASSERT_FALSE(cold_result.stages_.empty());
    ASSERT_GE(cold_result.stages_.front().iterations_, 3);

    auto prob_sqp = pieces_nlp_build_problem();
    prob_sqp->set_vars(start);
    tycho::solvers::SqpSolver sqp;
    sqp.options().common.verbosity = hven::Verbosity::kSilent;
    sqp.options().common.threads = 1;
    tycho::solvers::SolveOptions opts;
    opts.warm = &ipm_result.warm_;

    tycho::solvers::SolveResult sqp_result;
    ASSERT_NO_THROW(sqp_result = prob_sqp->solve(&sqp, opts));
    EXPECT_TRUE(sqp_result.converged());
    ASSERT_FALSE(sqp_result.stages_.empty());
    EXPECT_EQ(sqp_result.stages_.front().engine_notes_.count("warm_payload"), 0u);
    EXPECT_LT(sqp_result.stages_.front().iterations_, cold_result.stages_.front().iterations_);
}
