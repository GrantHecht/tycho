///////////////////////////////////////////////////////////////////////////////
// get_defect tests
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

using namespace tycho;
using namespace TychoTest;

namespace {

struct GetDefectLinearODE_Impl : ODESize<2, 1, 0> {
    static auto Definition() {
        auto args = Arguments<4>(); // [x, v, t, u]
        auto v = args.coeff<1>();
        auto u = args.coeff<3>();
        return StackedOutputs{v, u};
    }
};
BUILD_ODE_FROM_EXPRESSION(GetDefectLinearODE, GetDefectLinearODE_Impl);
struct GetDefectNonlinearODE_Impl : ODESize<2, 0, 0> {
    static auto Definition() {
        auto args = Arguments<3>(); // [x, v, t]
        auto x = args.coeff<0>();
        auto v = args.coeff<1>();
        return StackedOutputs{v, -9.0 * sin(x) - 0.1 * v};
    }
};
BUILD_ODE_FROM_EXPRESSION(GetDefectNonlinearODE, GetDefectNonlinearODE_Impl);
struct GetDefectControlParamODE_Impl : ODESize<1, 2, 1> {
    static auto Definition() {
        auto args = Arguments<5>(); // [x, t, u0, u1, p]
        return 2.0 * args.coeff<2>() + 3.0 * args.coeff<3>() + 5.0 * args.coeff<4>();
    }
};
BUILD_ODE_FROM_EXPRESSION(GetDefectControlParamODE, GetDefectControlParamODE_Impl);

using GetDefectLinearPhase = ODEPhase<GetDefectLinearODE>;
using GetDefectVecFunction = GenericFunction<-1, -1>;

class GetDefectTest : public OptimalControlTest {};

std::shared_ptr<GetDefectLinearPhase>
get_defect_make_phase(const GetDefectLinearODE &ode, TranscriptionModes tmode, ControlModes cmode) {
    auto phase = std::make_shared<GetDefectLinearPhase>(ode, tmode);
    phase->set_control_mode(cmode);
    return phase;
}

template <class Fn> Eigen::VectorXd get_defect_eval(const Fn &f, const Eigen::VectorXd &x) {
    Eigen::VectorXd fx(f.output_rows());
    fx.setZero();
    f.compute(x, fx);
    return fx;
}

Eigen::VectorXd get_defect_lgl_input(ControlModes cmode, int CS, unsigned seed) {
    const bool blocked = cmode == ControlModes::BlockConstant;
    const int stride = blocked ? 3 : 4;
    Eigen::VectorXd x =
        deterministic_random_vector(CS * stride + (blocked ? 1 : 0), seed, -1.0, 1.0);
    for (int j = 0; j < CS; ++j) {
        x[j * stride + 2] = 0.2 + 0.6 * static_cast<double>(j) / (CS - 1);
    }
    return x;
}

Eigen::VectorXd get_defect_shooting_input(unsigned seed) {
    Eigen::VectorXd x = deterministic_random_vector(8, seed, -1.0, 1.0);
    x[2] = 0.2;
    x[6] = 0.8;
    return x;
}

template <class Want>
void get_defect_expect_same(const GetDefectVecFunction &got, Want &want, const Eigen::VectorXd &x) {
    ASSERT_EQ(got.input_rows(), want.input_rows());
    ASSERT_EQ(got.output_rows(), want.output_rows());
    const int in = got.input_rows(), out = got.output_rows();
    const Eigen::VectorXd lm = Eigen::VectorXd::LinSpaced(out, 0.5, 1.5);
    Eigen::VectorXd fg(out), fw(out), gg(in), gw(in);
    Eigen::MatrixXd jg(out, in), jw(out, in), hg(in, in), hw(in, in);
    got.compute_jacobian_adjointgradient_adjointhessian(x, fg, jg, gg, hg, lm);
    want.compute_jacobian_adjointgradient_adjointhessian(x, fw, jw, gw, hw, lm);
    for (int i = 0; i < out; ++i)
        EXPECT_NEAR(fg[i], fw[i], 1e-12 * std::max(1.0, std::abs(fw[i]))) << "component " << i;
    auto check_mat = [](const Eigen::MatrixXd &a, const Eigen::MatrixXd &b, const char *label) {
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < a.cols(); ++j)
                EXPECT_NEAR(a(i, j), b(i, j), 1e-10 * std::max(1.0, std::abs(b(i, j))))
                    << label << " (" << i << "," << j << ")";
    };
    check_mat(jg, jw, "Jacobian");
    for (int i = 0; i < in; ++i)
        EXPECT_NEAR(gg[i], gw[i], 1e-10 * std::max(1.0, std::abs(gw[i])))
            << "adjoint gradient " << i;
    check_mat(hg, hw, "adjoint Hessian");
}

template <class DODE>
void get_defect_check_shooter(const DODE &ode, const GetDefectVecFunction &got,
                              const Integrator<DODE> &settings, const Eigen::VectorXd &x) {
    Integrator<DODE> integ(ode, settings.def_step_size_);
    integ.copy_settings_from(settings);
    integ.enable_vectorization_ = true;
    CentralShootingDefect<DODE, Integrator<DODE>> want(ode, integ);
    want.enable_vectorization_ = true;
    get_defect_expect_same(got, want, x);
}

template <int CS>
void get_defect_check_lgl(const GetDefectLinearODE &ode, ControlModes cmode,
                          TranscriptionModes tmode, unsigned seed) {
    auto phase = get_defect_make_phase(ode, tmode, cmode);
    auto got = phase->get_defect();
    const bool blocked = cmode == ControlModes::BlockConstant;
    ASSERT_EQ(got.input_rows(), CS * (blocked ? 3 : 4) + (blocked ? 1 : 0));
    ASSERT_EQ(got.output_rows(), (CS - 1) * 2);
    Eigen::VectorXd x = get_defect_lgl_input(cmode, CS, seed);
    if (blocked) {
        Blocked_ODE_Wrapper<GetDefectLinearODE> wrapped(ode);
        LGLDefects<Blocked_ODE_Wrapper<GetDefectLinearODE>, CS> want(wrapped);
        want.enable_vectorization_ = true;
        get_defect_expect_same(got, want, x);
    } else {
        LGLDefects<GetDefectLinearODE, CS> want(ode);
        want.enable_vectorization_ = true;
        get_defect_expect_same(got, want, x);
    }
}

void get_defect_check_trap(const GetDefectLinearODE &ode, ControlModes cmode, unsigned seed) {
    auto phase = get_defect_make_phase(ode, TranscriptionModes::Trapezoidal, cmode);
    auto got = phase->get_defect();
    ASSERT_EQ(got.input_rows(), cmode == ControlModes::BlockConstant ? 7 : 8);
    ASSERT_EQ(got.output_rows(), 2);
    Eigen::VectorXd x = get_defect_lgl_input(cmode, 2, seed);
    auto check = [&](auto &want) {
        want.enable_vectorization_ = true;
        want.enable_hessian_sparsity_ = phase->enable_hessian_sparsity_;
        get_defect_expect_same(got, want, x);
    };
    if (cmode == ControlModes::BlockConstant) {
        Blocked_ODE_Wrapper<GetDefectLinearODE> wrapped(ode);
        TrapezoidalDefects<Blocked_ODE_Wrapper<GetDefectLinearODE>> want(wrapped);
        check(want);
    } else {
        TrapezoidalDefects<GetDefectLinearODE> want(ode);
        check(want);
    }
}

void get_defect_check_shooting(const GetDefectLinearODE &ode, ControlModes cmode, unsigned seed,
                               bool old) {
    auto phase = get_defect_make_phase(ode, TranscriptionModes::CentralShooting, cmode);
    phase->old_shooting_defect_ = old;
    auto got = phase->get_defect();
    ASSERT_EQ(got.input_rows(), 8);
    ASSERT_EQ(got.output_rows(), 2);
    Eigen::VectorXd x = get_defect_shooting_input(seed);
    if (old) {
        Integrator<GetDefectLinearODE> integ(ode, phase->integrator_.def_step_size_);
        integ.copy_settings_from(phase->integrator_);
        ShootingDefect<GetDefectLinearODE, Integrator<GetDefectLinearODE>> want(ode, integ);
        want.enable_hessian_sparsity_ = phase->enable_hessian_sparsity_;
        get_defect_expect_same(got, want, x);
    } else {
        get_defect_check_shooter(ode, got, phase->integrator_, x);
    }
}

struct GetDefectExactState {
    double x;
    double v;
};

GetDefectExactState get_defect_exact_state(double t, double t0, double x0, double v0, double u) {
    const double dt = t - t0;
    return {x0 + v0 * dt + 0.5 * u * dt * dt, v0 + u * dt};
}

template <int CS>
Eigen::VectorXd get_defect_exact_lgl_input(ControlModes cmode, double t0, double h, double x0,
                                           double v0, double u) {
    const auto &spacings = LGLCoeffs<CS>::CardinalSpacings;
    const bool blocked = cmode == ControlModes::BlockConstant;
    const int stride = blocked ? 3 : 4;
    Eigen::VectorXd x(stride * CS + (blocked ? 1 : 0));
    for (int j = 0; j < CS; ++j) {
        const double t = t0 + h * spacings[j];
        const auto s = get_defect_exact_state(t, t0, x0, v0, u);
        x.segment<3>(stride * j) << s.x, s.v, t;
        if (!blocked)
            x[stride * j + 3] = u;
    }
    if (blocked) {
        x[stride * CS] = u;
    }
    return x;
}

Eigen::VectorXd get_defect_exact_shooting_input(double t0, double t1, double x0, double v0,
                                                double u) {
    const auto s0 = get_defect_exact_state(t0, t0, x0, v0, u);
    const auto s1 = get_defect_exact_state(t1, t0, x0, v0, u);
    Eigen::VectorXd x(8);
    x << s0.x, s0.v, t0, u, s1.x, s1.v, t1, u;
    return x;
}

void get_defect_expect_zero(const GetDefectVecFunction &defect, const Eigen::VectorXd &x,
                            const std::string &label) {
    ASSERT_EQ(defect.input_rows(), static_cast<int>(x.size()));
    const auto fx = get_defect_eval(defect, x);
    EXPECT_LE(fx.cwiseAbs().maxCoeff(), 1e-12) << label << " defect: " << fx.transpose();
}

template <int CS>
void get_defect_check_no_control_lgl(const LinearODE &ode, TranscriptionModes tmode,
                                     unsigned seed) {
    ODEPhase<LinearODE> phase(ode, tmode);
    phase.set_control_mode(ControlModes::BlockConstant);
    auto got = phase.get_defect();
    ASSERT_EQ(got.input_rows(), CS * 3);
    ASSERT_EQ(got.output_rows(), (CS - 1) * 2);
    Eigen::VectorXd x = deterministic_random_vector(CS * 3, seed, -1.0, 1.0);
    for (int j = 0; j < CS; ++j) {
        x[j * 3 + 2] = 0.2 + 0.6 * static_cast<double>(j) / (CS - 1);
    }
    LGLDefects<LinearODE, CS> want(ode);
    want.enable_vectorization_ = true;
    get_defect_expect_same(got, want, x);
}

Eigen::VectorXd get_defect_kepler_input() {
    Eigen::VectorXd x(14);
    x << 1.05, 0.02, 0.0, -0.03, 0.98, 0.01, 0.0, 0.9 * std::cos(0.4), 0.9 * std::sin(0.4), 0.05,
        -0.95 * std::sin(0.4), 0.95 * std::cos(0.4), -0.02, 0.4;
    return x;
}

template <bool Blocked, bool Lgl>
void get_defect_check_control_param(const GetDefectControlParamODE &ode) {
    constexpr int CS = Lgl ? 3 : 2;
    constexpr int stride = Blocked ? 2 : 4;
    ODEPhase<GetDefectControlParamODE> phase(ode, Lgl ? TranscriptionModes::LGL5
                                                      : TranscriptionModes::Trapezoidal);
    phase.set_control_mode(Blocked ? ControlModes::BlockConstant : ControlModes::FirstOrderSpline);
    auto got = phase.get_defect();
    Eigen::VectorXd x = Eigen::VectorXd::Zero(CS * stride + (Blocked ? 3 : 1));
    for (int j = 0; j < CS; ++j) {
        x[j * stride + 1] = static_cast<double>(j) / (CS - 1);
        if constexpr (!Blocked)
            x.segment<2>(j * stride + 2) << 1.0, 2.0;
    }
    if constexpr (Blocked) {
        x.tail(3) << 1.0, 2.0, 3.0;
    } else {
        x[CS * stride] = 3.0;
    }
    using ODET = std::conditional_t<Blocked, Blocked_ODE_Wrapper<GetDefectControlParamODE>,
                                    GetDefectControlParamODE>;
    ODET odet = [&] {
        if constexpr (Blocked)
            return Blocked_ODE_Wrapper<GetDefectControlParamODE>(ode);
        else
            return ode;
    }();
    auto check = [&](auto &want) {
        want.enable_vectorization_ = true;
        get_defect_expect_same(got, want, x);
    };
    if constexpr (Lgl) {
        LGLDefects<ODET, 3> want(odet);
        check(want);
    } else {
        TrapezoidalDefects<ODET> want(odet);
        check(want);
    }
    // x_dot = 2*1 + 3*2 + 5*3 = 23 on a unit interval with zero states.
    const auto fx = get_defect_eval(got, x);
    if constexpr (Lgl) {
        for (int i = 0; i < fx.size(); ++i)
            EXPECT_NEAR(fx[i], 11.5, 1e-12);
    } else {
        EXPECT_NEAR(fx[0], 23.0, 1e-12);
    }
}

void get_defect_check_control_param_shooting(const GetDefectControlParamODE &ode, bool old) {
    auto phase = std::make_shared<ODEPhase<GetDefectControlParamODE>>(
        ode, TranscriptionModes::CentralShooting);
    phase->old_shooting_defect_ = old;
    auto got = phase->get_defect();
    ASSERT_EQ(got.input_rows(), 9);
    ASSERT_EQ(got.output_rows(), 1);
    Eigen::VectorXd x(9);
    x << 0.3, 0.1, 1.2, -0.4, 0.7, 0.9, 0.8, 0.5, 3.0;
    Integrator<GetDefectControlParamODE> integ(ode, phase->integrator_.def_step_size_);
    integ.copy_settings_from(phase->integrator_);
    integ.enable_vectorization_ = true;
    if (old) {
        ShootingDefect<GetDefectControlParamODE, Integrator<GetDefectControlParamODE>> want(ode,
                                                                                            integ);
        want.enable_hessian_sparsity_ = phase->enable_hessian_sparsity_;
        get_defect_expect_same(got, want, x);
    } else {
        CentralShootingDefect<GetDefectControlParamODE, Integrator<GetDefectControlParamODE>> want(
            ode, integ);
        want.enable_hessian_sparsity_ = phase->enable_hessian_sparsity_;
        want.enable_vectorization_ = true;
        get_defect_expect_same(got, want, x);
    }
}

} // namespace

TEST_F(GetDefectTest, MatchesDirectClassForEveryMode) {
    GetDefectLinearODE ode;
    const std::vector<ControlModes> control_modes = {
        ControlModes::HighestOrderSpline, ControlModes::FirstOrderSpline, ControlModes::NoSpline,
        ControlModes::BlockConstant};
    for (ControlModes cmode : control_modes) {
        SCOPED_TRACE(static_cast<int>(cmode));
        get_defect_check_lgl<4>(ode, cmode, TranscriptionModes::LGL7, 11);
        get_defect_check_lgl<3>(ode, cmode, TranscriptionModes::LGL5, 12);
        get_defect_check_lgl<2>(ode, cmode, TranscriptionModes::LGL3, 13);
        get_defect_check_trap(ode, cmode, 14);
        get_defect_check_shooting(ode, cmode, 15, false);
        get_defect_check_shooting(ode, cmode, 16, true);
    }
}

TEST_F(GetDefectTest, ExactSolutionHasZeroDefect) {
    GetDefectLinearODE ode;
    const double t0 = 0.1, t1 = 0.8, h = t1 - t0;
    const double x0 = 0.3, v0 = -0.4, u = 1.25;
    const std::vector<ControlModes> control_modes = {
        ControlModes::HighestOrderSpline, ControlModes::FirstOrderSpline, ControlModes::NoSpline,
        ControlModes::BlockConstant};
    for (ControlModes cmode : control_modes) {
        SCOPED_TRACE(static_cast<int>(cmode));
        auto check_lgl = [&](auto cs, TranscriptionModes tmode, const char *label) {
            constexpr int CS = decltype(cs)::value;
            auto defect = get_defect_make_phase(ode, tmode, cmode)->get_defect();
            auto x = get_defect_exact_lgl_input<CS>(cmode, t0, h, x0, v0, u);
            get_defect_expect_zero(defect, x, label);
        };
        check_lgl(std::integral_constant<int, 4>{}, TranscriptionModes::LGL7, "LGL7");
        check_lgl(std::integral_constant<int, 3>{}, TranscriptionModes::LGL5, "LGL5");
        check_lgl(std::integral_constant<int, 2>{}, TranscriptionModes::LGL3, "LGL3");
        check_lgl(std::integral_constant<int, 2>{}, TranscriptionModes::Trapezoidal, "Trapezoidal");
        for (bool old : {false, true}) {
            auto phase = get_defect_make_phase(ode, TranscriptionModes::CentralShooting, cmode);
            phase->old_shooting_defect_ = old;
            auto defect = phase->get_defect();
            auto x = get_defect_exact_shooting_input(t0, t1, x0, v0, u);
            get_defect_expect_zero(defect, x, old ? "ShootingDefect" : "CentralShootingDefect");
        }
    }
}

TEST_F(GetDefectTest, TrapezoidalLinearControlDefectMatchesKnownError) {
    GetDefectLinearODE ode;
    auto trap_phase =
        get_defect_make_phase(ode, TranscriptionModes::Trapezoidal, ControlModes::FirstOrderSpline);
    auto lgl3_phase =
        get_defect_make_phase(ode, TranscriptionModes::LGL3, ControlModes::FirstOrderSpline);
    auto trap = trap_phase->get_defect();
    auto lgl3 = lgl3_phase->get_defect();
    // u(t) = t on [0, 1] gives v(t) = t^2 / 2 and x(t) = t^3 / 6 at the endpoints.
    Eigen::VectorXd x(8);
    x << 0.0, 0.0, 0.0, 0.0, 1.0 / 6.0, 0.5, 1.0, 1.0;
    const auto ft = get_defect_eval(trap, x);
    const auto fl = get_defect_eval(lgl3, x);
    // LGL3 is exact; the trapezoidal rule errs by 1/4 - 1/6 = 1/12.
    EXPECT_NEAR(fl[0], 0.0, 1e-12);
    EXPECT_NEAR(fl[1], 0.0, 1e-12);
    EXPECT_NEAR(ft[1], 0.0, 1e-12);
    EXPECT_NEAR(ft[0] - fl[0], 1.0 / 12.0, 1e-12);
}

TEST_F(GetDefectTest, AutoScalingUsesUserUnits) {
    GetDefectLinearODE ode;
    GetDefectLinearPhase phase(ode, TranscriptionModes::Trapezoidal);
    Eigen::VectorXd units(4);
    units << 2.0, 3.0, 5.0, 7.0;
    phase.set_units(units);
    phase.set_auto_scaling(true);
    auto got = phase.get_defect();
    auto x = get_defect_lgl_input(ControlModes::FirstOrderSpline, 2, 21);
    TrapezoidalDefects<GetDefectLinearODE> want(ode);
    want.enable_vectorization_ = true;
    get_defect_expect_same(got, want, x);
}

TEST_F(GetDefectTest, KeplerPhaseAnalyticDefect) {
    const tycho::astro::Kepler kepler(1.0);
    tycho::astro::KeplerPhase phase(kepler, TranscriptionModes::CentralShooting);
    auto got = phase.get_defect();
    ASSERT_EQ(got.input_rows(), 14);
    ASSERT_EQ(got.output_rows(), 6);

    auto build_want = [] {
        auto kprop = KeplerPropagator(1.0);
        auto args = Arguments<14>();
        auto x1 = args.head<6>();
        auto x2 = args.segment<6, 7>();
        auto t1 = args.coeff<6>();
        auto t2 = args.coeff<13>();
        auto xk1 = StackedOutputs{x1, (t2 - t1) / 2.0};
        auto xk2 = StackedOutputs{x2, (t1 - t2) / 2.0};
        return GetDefectVecFunction(kprop.eval(xk1) - kprop.eval(xk2));
    };
    auto want = build_want();
    Eigen::VectorXd x = get_defect_kepler_input();
    get_defect_expect_same(got, want, x);

    Eigen::VectorXd circular(14);
    circular << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, std::cos(1.0), std::sin(1.0), 0.0,
        -std::sin(1.0), std::cos(1.0), 0.0, 1.0;
    const auto fc = get_defect_eval(got, circular);
    EXPECT_LE(fc.cwiseAbs().maxCoeff(), 1e-10) << "circular defect: " << fc.transpose();
}

TEST_F(GetDefectTest, KeplerPhaseWithoutPropagatorUsesIntegrator) {
    const tycho::astro::Kepler kepler(1.0);
    tycho::astro::KeplerPhase phase(kepler, TranscriptionModes::CentralShooting);
    phase.use_kepler_propagator_ = false;
    auto got = phase.get_defect();
    ASSERT_EQ(got.input_rows(), 14);
    ASSERT_EQ(got.output_rows(), 6);
    Eigen::VectorXd x = get_defect_kepler_input();
    get_defect_check_shooter(kepler, got, phase.integrator_, x);
}

TEST_F(GetDefectTest, BlockConstantWithoutControlsUsesPlainDefect) {
    LinearODE ode;
    get_defect_check_no_control_lgl<4>(ode, TranscriptionModes::LGL7, 31);
    get_defect_check_no_control_lgl<3>(ode, TranscriptionModes::LGL5, 32);
    get_defect_check_no_control_lgl<2>(ode, TranscriptionModes::LGL3, 33);

    ODEPhase<LinearODE> phase(ode, TranscriptionModes::Trapezoidal);
    phase.set_control_mode(ControlModes::BlockConstant);
    auto got = phase.get_defect();
    ASSERT_EQ(got.input_rows(), 6);
    ASSERT_EQ(got.output_rows(), 2);
    Eigen::VectorXd x = deterministic_random_vector(6, 34, -1.0, 1.0);
    x[2] = 0.2;
    x[5] = 0.8;
    TrapezoidalDefects<LinearODE> want(ode);
    want.enable_vectorization_ = true;
    get_defect_expect_same(got, want, x);
}

TEST_F(GetDefectTest, IntegratorSettingsChangeShootingDefect) {
    GetDefectNonlinearODE ode;
    ODEPhase<GetDefectNonlinearODE> phase(ode, TranscriptionModes::CentralShooting);
    // One fixed step of a lower-order method per half: the error is about 0.05.
    phase.integrator_ = Integrator<GetDefectNonlinearODE>(ode, IVPAlg::DOPRI54, 1.0);
    phase.integrator_.adaptive_ = false;
    auto got = phase.get_defect();
    Eigen::VectorXd x(6);
    x << 0.8, 0.1, 0.2, 0.4, -0.3, 1.4;
    get_defect_check_shooter(ode, got, phase.integrator_, x);
    ODEPhase<GetDefectNonlinearODE> default_phase(ode, TranscriptionModes::CentralShooting);
    auto baseline = default_phase.get_defect();
    Eigen::VectorXd diff = get_defect_eval(got, x) - get_defect_eval(baseline, x);
    EXPECT_GT(diff.cwiseAbs().maxCoeff(), 1e-4);
}

TEST_F(GetDefectTest, ControlParameterOrderMatchesDirectClass) {
    GetDefectControlParamODE ode;
    get_defect_check_control_param<false, true>(ode);
    get_defect_check_control_param<false, false>(ode);
    get_defect_check_control_param<true, true>(ode);
    get_defect_check_control_param<true, false>(ode);
    get_defect_check_control_param_shooting(ode, false);
    get_defect_check_control_param_shooting(ode, true);
}
