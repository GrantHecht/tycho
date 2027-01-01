///////////////////////////////////////////////////////////////////////////////
// InterpFunction adjoint-Hessian tests: finiteness on exact tables, analytic
// second derivatives for every interpolation method, and the fixed-size
// scratch guard.
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <vector>

using namespace tycho;
using namespace TychoTest;

TEST(InterpFunctionHessian, NonLGL3AdjointHessianIsFinite) {
    auto tab = make_exact_lgl_table(TranscriptionModes::LGL5);
    ASSERT_DOUBLE_EQ(tab->delta_t_, 0.0)
        << "test precondition: load_exact_data leaves delta_t_ == 0";

    InterpFunction<-1> ifn(tab, all_state_vars(tab));

    Eigen::VectorXd x(1);
    x << 0.5 * tab->total_t_; // interior query time

    const int or_ = ifn.output_rows();
    Eigen::VectorXd fx(or_);
    Eigen::MatrixXd jx(or_, 1);
    Eigen::VectorXd adjgrad(1);
    Eigen::MatrixXd adjhess(1, 1);
    Eigen::VectorXd adjvars = Eigen::VectorXd::Ones(or_);
    fx.setZero();
    jx.setZero();
    adjgrad.setZero();
    adjhess.setZero();

    ifn.compute_jacobian_adjointgradient_adjointhessian(x, fx, jx, adjgrad, adjhess, adjvars);

    EXPECT_TRUE(std::isfinite(adjhess(0, 0)))
        << "adjoint Hessian must be finite for an exact-data table";
}

///////////////////////////////////////////////////////////////////////////////
// InterpFunction<OR> fixed-size scratch guard: a control-bearing table whose
// xtu_vars_ exceeds OR + 1 must be rejected by the constructor.
///////////////////////////////////////////////////////////////////////////////

TEST(InterpFunctionHessian, FixedORScratchGuardThrowsOnControlTable) {
    // x_vars=3, u_vars=2 -> xtu_vars_ = 6, exceeding InterpFunction<3>'s
    // TempSize == 3 + 1 == 4.
    auto tab = make_exact_lgl_table_with_controls(TranscriptionModes::LGL3, /*x_vars=*/3,
                                                  /*u_vars=*/2);
    Eigen::VectorXi vars = all_state_vars(tab);
    ASSERT_EQ(vars.size(), 3);
    EXPECT_THROW((InterpFunction<3>(tab, vars)), std::invalid_argument);
}

TEST(InterpFunctionHessian, FixedORScratchGuardAllowsFittingControlTable) {
    // x_vars=2, u_vars=1 -> xtu_vars_ = 4, exactly matching InterpFunction<3>'s
    // TempSize == 3 + 1 == 4 -- must still construct (no false positive).
    auto tab = make_exact_lgl_table_with_controls(TranscriptionModes::LGL3, /*x_vars=*/2,
                                                  /*u_vars=*/1);
    ASSERT_EQ(tab->xtu_vars_, 4);

    // Layout is [x0, x1, t, u0] (axis_ == x_vars == 2); select the two state
    // vars plus the control var (index 3), skipping the time column.
    Eigen::VectorXi vars(3);
    vars << 0, 1, 3;

    EXPECT_NO_THROW((InterpFunction<3>(tab, vars)));
}

namespace {

// Returns [p(t), p'(t), p''(t)] for coefficients in ascending powers of t.
Eigen::Vector3d eval_polynomial_derivatives(const Eigen::VectorXd &coeffs, double t) {
    Eigen::Vector3d out;
    out.setZero();
    double power = 1.0;
    for (Eigen::Index k = 0; k < coeffs.size(); ++k) {
        out[0] += coeffs[k] * power;
        power *= t;
    }
    power = 1.0;
    for (Eigen::Index k = 1; k < coeffs.size(); ++k) {
        out[1] += coeffs[k] * static_cast<double>(k) * power;
        power *= t;
    }
    power = 1.0;
    for (Eigen::Index k = 2; k < coeffs.size(); ++k) {
        out[2] += coeffs[k] * static_cast<double>(k * (k - 1)) * power;
        power *= t;
    }
    return out;
}

const std::vector<TranscriptionModes> &interp_function_hessian_methods() {
    static const std::vector<TranscriptionModes> methods = {
        TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7,
        TranscriptionModes::Trapezoidal, TranscriptionModes::CentralShooting};
    return methods;
}

struct InterpFunctionHessianPolynomialData {
    std::shared_ptr<LGLInterpTable> table;
    std::vector<Eigen::VectorXd> state_coeffs;
    std::vector<Eigen::VectorXd> control_coeffs;
    std::vector<double> block_edges;
};

InterpFunctionHessianPolynomialData
make_interp_function_hessian_polynomial_data(TranscriptionModes method) {
    constexpr int x_vars = 2;
    constexpr int u_vars = 2;
    auto table = std::make_shared<LGLInterpTable>(x_vars, u_vars, method);
    const int state_degree = static_cast<int>(table->order_);
    const int control_degree = static_cast<int>(table->u_weights_.rows()) - 1;

    InterpFunctionHessianPolynomialData data;
    data.table = table;
    data.state_coeffs.resize(x_vars);
    data.control_coeffs.resize(u_vars);
    for (int j = 0; j < x_vars; ++j) {
        data.state_coeffs[j].resize(state_degree + 1);
        for (int k = 0; k <= state_degree; ++k)
            data.state_coeffs[j][k] =
                0.1 * static_cast<double>(j + 1) * (1.0 + 0.2 * k) / static_cast<double>(k + 1);
    }
    for (int j = 0; j < u_vars; ++j) {
        data.control_coeffs[j].resize(control_degree + 1);
        for (int k = 0; k <= control_degree; ++k)
            data.control_coeffs[j][k] =
                0.05 * static_cast<double>(j + 1) * (1.0 + 0.3 * k) / static_cast<double>(k + 1);
    }
    data.block_edges = {0.0, 0.7, 2.1, 2.9};
    const int num_blocks = static_cast<int>(data.block_edges.size()) - 1;

    std::vector<Eigen::VectorXd> xtudat;
    std::vector<Eigen::VectorXd> xdotdat;
    for (int b = 0; b < num_blocks; ++b) {
        const double t_left = data.block_edges[b];
        const double width = data.block_edges[b + 1] - t_left;
        for (int k = 0; k < table->block_size_; ++k) {
            if (b > 0 && k == 0)
                continue;
            const double t = t_left + table->t_spacing_[k] * width;
            Eigen::VectorXd node(x_vars + u_vars + 1);
            Eigen::VectorXd xdot(x_vars);
            for (int j = 0; j < x_vars; ++j) {
                const Eigen::VectorXd vals = eval_polynomial_derivatives(data.state_coeffs[j], t);
                node[j] = vals[0];
                xdot[j] = vals[1];
            }
            node[table->axis_] = t;
            for (int j = 0; j < u_vars; ++j)
                node[table->axis_ + 1 + j] =
                    eval_polynomial_derivatives(data.control_coeffs[j], t)[0];
            xtudat.push_back(node);
            xdotdat.push_back(xdot);
        }
    }
    table->load_exact_data(xtudat, xdotdat);
    return data;
}

Eigen::VectorXi interp_function_hessian_state_control_vars(const LGLInterpTable &table) {
    Eigen::VectorXi vars(table.x_vars_ + table.u_vars_);
    for (int j = 0; j < table.x_vars_; ++j)
        vars[j] = j;
    for (int j = 0; j < table.u_vars_; ++j)
        vars[table.x_vars_ + j] = table.axis_ + 1 + j;
    return vars;
}

Eigen::Vector3d polynomial_data_derivatives(const InterpFunctionHessianPolynomialData &data,
                                            int var, double t) {
    const LGLInterpTable &table = *data.table;
    if (var < table.x_vars_)
        return eval_polynomial_derivatives(data.state_coeffs[var], t);
    if (var == table.axis_)
        return Eigen::Vector3d(t, 1.0, 0.0);
    const int u = var - table.axis_ - 1;
    if (u >= 0 && u < table.u_vars_)
        return eval_polynomial_derivatives(data.control_coeffs[u], t);
    return Eigen::Vector3d::Zero();
}

struct InterpFunctionHessian1DPoint {
    Eigen::VectorXd fx;
    Eigen::MatrixXd jx;
    double hess = 0.0;
};

InterpFunctionHessian1DPoint interp_function_hessian_1d(const InterpFunction<-1> &ifn, double t,
                                                        const Eigen::VectorXd &adjvars) {
    Eigen::VectorXd x(1);
    x << t;
    const int or_ = ifn.output_rows();
    Eigen::VectorXd fx(or_);
    Eigen::MatrixXd jx(or_, 1);
    Eigen::VectorXd adjgrad(1);
    Eigen::MatrixXd adjhess(1, 1);
    fx.setZero();
    jx.setZero();
    adjgrad.setZero();
    adjhess.setZero();
    ifn.compute_jacobian_adjointgradient_adjointhessian(x, fx, jx, adjgrad, adjhess, adjvars);
    return {fx, jx, adjhess(0, 0)};
}

void check_interp_function_hessian_superscalar(const InterpFunction<-1> &ifn,
                                               const Eigen::VectorXd &adjvars,
                                               const std::vector<double> &times,
                                               const std::vector<double> &expected) {
    using SuperScalar = tycho::DefaultSuperScalar;
    constexpr int kWidth = SuperScalar::SizeAtCompileTime;
    const int or_ = ifn.output_rows();
    const int count = static_cast<int>(times.size());
    for (int start = 0; start < count; start += kWidth) {
        Eigen::Matrix<SuperScalar, 1, 1> x_ss;
        Eigen::Matrix<SuperScalar, Eigen::Dynamic, 1> fx_ss(or_);
        Eigen::Matrix<SuperScalar, Eigen::Dynamic, Eigen::Dynamic> jx_ss(or_, 1);
        Eigen::Matrix<SuperScalar, Eigen::Dynamic, 1> gx_ss(1);
        Eigen::Matrix<SuperScalar, Eigen::Dynamic, Eigen::Dynamic> hx_ss(1, 1);
        Eigen::Matrix<SuperScalar, Eigen::Dynamic, 1> lm_ss(or_);
        x_ss[0] = SuperScalar::Zero();
        fx_ss.setZero();
        jx_ss.setZero();
        gx_ss.setZero();
        hx_ss.setZero();
        lm_ss.setZero();
        for (int lane = 0; lane < kWidth; ++lane) {
            const int index = std::min(start + lane, count - 1);
            x_ss[0][lane] = times[index];
            for (int i = 0; i < or_; ++i)
                lm_ss[i][lane] = adjvars[i];
        }
        ifn.compute_jacobian_adjointgradient_adjointhessian(x_ss, fx_ss, jx_ss, gx_ss, hx_ss,
                                                            lm_ss);
        for (int lane = 0; lane < kWidth; ++lane) {
            const int index = std::min(start + lane, count - 1);
            const double expected_hess = expected[index];
            EXPECT_NEAR(hx_ss(0, 0)[lane], expected_hess,
                        1e-9 * std::max(1.0, std::abs(expected_hess)))
                << "lane " << lane << " t " << times[index];
        }
    }
}

struct InterpFunctionHessianBlockedControlOde
    : VectorFunction<InterpFunctionHessianBlockedControlOde, 4, 2, DenseDerivativeMode::FDiffFwd,
                     DenseDerivativeMode::FDiffFwd> {
    using Base = VectorFunction<InterpFunctionHessianBlockedControlOde, 4, 2,
                                DenseDerivativeMode::FDiffFwd, DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        VecRef<OutType> fx = fx_.const_cast_derived();
        fx[0] = x[1];
        fx[1] = x[3];
    }
};

struct InterpFunctionHessianBlockedControlData {
    std::shared_ptr<LGLInterpTable> table;
    std::vector<double> block_edges;
    std::vector<double> block_controls;
};

InterpFunctionHessianBlockedControlData
make_interp_function_hessian_blocked_control_data(TranscriptionModes method) {
    constexpr int x_vars = 2;
    constexpr int u_vars = 1;
    auto table = std::make_shared<LGLInterpTable>(
        GenericFunction<-1, -1>(InterpFunctionHessianBlockedControlOde()), x_vars, u_vars, method);
    table->set_blocked_controls(true);

    InterpFunctionHessianBlockedControlData data;
    data.table = table;
    data.block_edges = {0.0, 0.7, 2.1, 2.9};
    data.block_controls = {1.0, -0.5, 2.0};
    const int num_blocks = static_cast<int>(data.block_controls.size());
    const int stride = table->block_size_ - 1;
    const int num_nodes = num_blocks * stride + 1;

    std::vector<double> x_left(num_blocks + 1, 0.0);
    std::vector<double> v_left(num_blocks + 1, 0.0);
    x_left[0] = 0.25;
    v_left[0] = -0.4;
    for (int b = 0; b < num_blocks; ++b) {
        const double width = data.block_edges[b + 1] - data.block_edges[b];
        const double u = data.block_controls[b];
        v_left[b + 1] = v_left[b] + u * width;
        x_left[b + 1] = x_left[b] + v_left[b] * width + 0.5 * u * width * width;
    }

    std::vector<Eigen::VectorXd> nodes;
    nodes.reserve(num_nodes);
    for (int id = 0; id < num_nodes; ++id) {
        int block = num_blocks - 1;
        int local = stride;
        if (id < num_nodes - 1) {
            block = id / stride;
            local = id % stride;
        }
        const double t_left = data.block_edges[block];
        const double width = data.block_edges[block + 1] - t_left;
        const double t = t_left + table->t_spacing_[local] * width;
        const double dt = t - t_left;
        const double u = data.block_controls[block];
        Eigen::VectorXd node(x_vars + u_vars + 1);
        node[0] = x_left[block] + v_left[block] * dt + 0.5 * u * dt * dt;
        node[1] = v_left[block] + u * dt;
        node[table->axis_] = t;
        node[table->axis_ + 1] = u;
        nodes.push_back(node);
    }
    table->load_exact_data(nodes);
    return data;
}

} // namespace

TEST(InterpFunctionHessian, AnalyticHessianMatchesExactPolynomial) {
    for (auto method : interp_function_hessian_methods()) {
        SCOPED_TRACE("method " + std::to_string(static_cast<int>(method)));
        const auto data = make_interp_function_hessian_polynomial_data(method);
        const auto table = data.table;
        Eigen::VectorXi vars = interp_function_hessian_state_control_vars(*table);
        vars.conservativeResize(vars.size() + 1);
        vars[vars.size() - 1] = table->axis_;
        InterpFunction<-1> ifn(table, vars);
        const int or_ = ifn.output_rows();
        Eigen::VectorXd adjvars(or_);
        for (int i = 0; i < or_; ++i)
            adjvars[i] = 0.7 * static_cast<double>(i + 1) * ((i % 2 == 0) ? 1.0 : -1.0);

        for (int b = 0; b < table->num_blocks_; ++b) {
            const double t_left = data.block_edges[b];
            const double width = data.block_edges[b + 1] - t_left;
            for (double frac : {0.0, 0.5, 0.95}) {
                SCOPED_TRACE("block " + std::to_string(b) + " frac " + std::to_string(frac));
                const double t = t_left + frac * width;
                double expected = 0.0;
                for (int i = 0; i < or_; ++i)
                    expected += adjvars[i] * polynomial_data_derivatives(data, vars[i], t)[2];
                const auto point = interp_function_hessian_1d(ifn, t, adjvars);
                EXPECT_NEAR(point.hess, expected, 1e-9 * std::abs(expected));
                for (int i = 0; i < or_; ++i) {
                    const Eigen::Vector3d derivs = polynomial_data_derivatives(data, vars[i], t);
                    EXPECT_NEAR(point.fx[i], derivs[0], 1e-11 * std::max(1.0, std::abs(derivs[0])));
                    EXPECT_NEAR(point.jx(i, 0), derivs[1],
                                1e-10 * std::max(1.0, std::abs(derivs[1])));
                }
                Eigen::MatrixXd second(table->xtu_vars_, 3);
                second.setZero();
                table->interpolate_2nd_deriv_ref(t, second);
                Eigen::MatrixXd first(table->xtu_vars_, 2);
                first.setZero();
                table->interpolate_deriv_ref(t, first);
                for (int r = 0; r < table->xtu_vars_; ++r)
                    for (int c = 0; c < 2; ++c)
                        EXPECT_NEAR(second(r, c), first(r, c),
                                    1e-13 * std::max(1.0, std::abs(first(r, c))));
            }
        }
    }
}

TEST(InterpFunctionHessian, BlockConstantControlJumpHasAnalyticSecondDerivative) {
    for (auto method : interp_function_hessian_methods()) {
        SCOPED_TRACE("method " + std::to_string(static_cast<int>(method)));
        const auto data = make_interp_function_hessian_blocked_control_data(method);
        const auto table = data.table;
        Eigen::VectorXi vars(3);
        vars << 0, 1, table->axis_ + 1;
        InterpFunction<-1> ifn(table, vars);

        Eigen::VectorXd state_adjvars(3);
        state_adjvars << 1.3, -0.7, 0.0;
        Eigen::VectorXd control_adjvars(3);
        control_adjvars << 0.0, 0.0, 2.5;

        for (int b = 0; b < table->num_blocks_; ++b) {
            SCOPED_TRACE("block " + std::to_string(b));
            const double t_left = data.block_edges[b];
            const double width = data.block_edges[b + 1] - t_left;
            const double t = t_left + 0.95 * width;
            const double u = data.block_controls[b];

            const double state_hess = interp_function_hessian_1d(ifn, t, state_adjvars).hess;
            EXPECT_NEAR(state_hess, 1.3 * u, 1e-9 * std::max(1.0, std::abs(1.3 * u)));

            const double control_hess = interp_function_hessian_1d(ifn, t, control_adjvars).hess;
            EXPECT_NEAR(control_hess, 0.0, 1e-9 * std::max(1.0, std::abs(2.5 * u)));
        }
    }
}

TEST(InterpFunctionHessian, VectorizedAnalyticHessianMatchesExactPolynomial) {
    for (auto method : interp_function_hessian_methods()) {
        SCOPED_TRACE("method " + std::to_string(static_cast<int>(method)));
        const auto data = make_interp_function_hessian_polynomial_data(method);
        const auto table = data.table;
        const Eigen::VectorXi vars = interp_function_hessian_state_control_vars(*table);
        InterpFunction<-1> ifn(table, vars);
        const int or_ = ifn.output_rows();
        Eigen::VectorXd adjvars(or_);
        for (int i = 0; i < or_; ++i)
            adjvars[i] = 0.7 * static_cast<double>(i + 1) * ((i % 2 == 0) ? 1.0 : -1.0);

        std::vector<double> times;
        std::vector<double> expected;
        for (int b = 0; b < table->num_blocks_; ++b) {
            const double t_left = data.block_edges[b];
            const double width = data.block_edges[b + 1] - t_left;
            for (double frac : {0.0, 0.5, 0.95}) {
                const double t = t_left + frac * width;
                double value = 0.0;
                for (int i = 0; i < or_; ++i)
                    value += adjvars[i] * polynomial_data_derivatives(data, vars[i], t)[2];
                times.push_back(t);
                expected.push_back(value);
            }
        }
        check_interp_function_hessian_superscalar(ifn, adjvars, times, expected);
    }
}

TEST(InterpFunctionHessian, VectorizedBlockConstantControlHessian) {
    for (auto method : interp_function_hessian_methods()) {
        SCOPED_TRACE("method " + std::to_string(static_cast<int>(method)));
        const auto data = make_interp_function_hessian_blocked_control_data(method);
        const auto table = data.table;
        Eigen::VectorXi vars(3);
        vars << 0, 1, table->axis_ + 1;
        InterpFunction<-1> ifn(table, vars);

        Eigen::VectorXd state_adjvars(3);
        state_adjvars << 1.3, -0.7, 0.0;
        Eigen::VectorXd control_adjvars(3);
        control_adjvars << 0.0, 0.0, 2.5;

        std::vector<double> times;
        std::vector<double> state_expected;
        std::vector<double> control_expected;
        for (int b = 0; b < table->num_blocks_; ++b) {
            const double t_left = data.block_edges[b];
            const double width = data.block_edges[b + 1] - t_left;
            times.push_back(t_left + 0.95 * width);
            state_expected.push_back(1.3 * data.block_controls[b]);
            control_expected.push_back(0.0);
        }
        check_interp_function_hessian_superscalar(ifn, state_adjvars, times, state_expected);
        check_interp_function_hessian_superscalar(ifn, control_adjvars, times, control_expected);
    }
}
