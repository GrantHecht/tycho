// =============================================================================
// Originally from ASSET (AlabamaASRL/asset_asrl)
// Copyright 2020-present The University of Alabama-Astrodynamics and Space
//   Research Lab. Licensed under the Apache License, Version 2.0
// License: notices/asset-apache2.txt.
// Source: https://github.com/AlabamaASRL/asset_asrl
// Original Developer: James B. Pezent
//
// Modifications in Tycho (Copyright 2026-present Grant R. Hecht,
//   Apache 2.0 — see LICENSE.txt):
//   - Namespace renamed: asset -> tycho (with sub-namespaces tycho::vf, tycho::oc, etc.)
//   - Python binding methods moved to src/bindings/ (nanobind)
// =============================================================================

#pragma once
#include <sstream>

#include "tycho/detail/integrators/adaptive_driver.h"
#include "tycho/detail/integrators/error_norm.h"
#include "tycho/detail/integrators/event_handler.h"
#include "tycho/detail/integrators/initial_dt.h"
#include "tycho/detail/integrators/parallel_driver.h"
#include "tycho/detail/integrators/rk_steppers.h"
#include "tycho/detail/integrators/step_controller.h"
#include "tycho/detail/integrators/stepper.h"
#include "tycho/detail/integrators/stm_driver.h"
#include "tycho/detail/optimal_control/transcription/lgl_interp_functions.h"
#include "tycho/detail/optimal_control/transcription/lgl_interp_table.h"
#include "tycho/detail/vf/type_erasure/generic_conditional.h"
#include "tycho/detail/vf/type_erasure/generic_function.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <variant>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Sparse>

#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/typedefs/eigen_types.h"
#include "tycho/detail/utils/evaluation_error.h"
#include "tycho/detail/utils/exception_what.h"
#include "tycho/detail/utils/flat_map.h"
#include "tycho/detail/utils/function_return_type.h"
#include "tycho/detail/utils/get_core_count.h"
#include "tycho/detail/utils/math_functions.h"
#include "tycho/detail/utils/sizing_helpers.h"
#include "tycho/detail/utils/std_extensions.h"
#include "tycho/detail/utils/thread_pool.h"
#include "tycho/detail/utils/type_name.h"
#include "tycho/detail/utils/type_storage.h"

#include "tycho/detail/utils/memory_management.h"

#include <fmt/format.h>

// Forward-declare GenericODE in its home namespace (tycho::oc) so that
// the integrators namespace can reference it before ode_.h is included.
namespace tycho::oc {
template <class BaseType, int _XV, int _UV, int _PV> struct GenericODE;
template <class DODE, class Integrator> struct CentralShootingDefect;
} // namespace tycho::oc

namespace tycho::integrators {

// Import cross-namespace types from vf, utils, and oc.
using oc::GenericODE;
using oc::InterpFunction;
using oc::LGLInterpTable;
using utils::BumpAllocator;
using utils::SZ_SUM;
using utils::TempSpec;
using vf::Arguments;
using vf::CDiagRef;
using vf::CEigRef;
using vf::CMatRef;
using vf::Constant;
using vf::CVecRef;
using vf::DiagRef;
using vf::EigRef;
using vf::GenericConditional;
using vf::GenericFunction;
using vf::MatRef;
using vf::NestedFunction;
using vf::ParsedInput;
using vf::StackedOutputs;
using vf::VecRef;
using vf::VectorFunction;

/// @brief Dispatch @p fn with a compile-time IVPAlg tag matching the runtime @p alg,
/// so a runtime rk_method_ selector can drive templated code that needs a
/// compile-time Alg parameter (AdaptiveDriver<Alg,...>, ParallelDriver<Alg,...>).
/// Throws std::logic_error for internal tags that should never reach this
/// dispatch (RK4Classic, DOPRI5, *Trans). Public-selectable methods map
/// to their own std::integral_constant<IVPAlg, ...> tag.
/// @tparam Fn Callable type accepting a std::integral_constant<IVPAlg, Alg> argument.
/// @param alg Runtime IVPAlg selector.
/// @param fn Callable invoked with a compile-time IVPAlg tag.
/// @return Return value of fn(tag).
template <class Fn> inline auto with_public_ivp_alg(IVPAlg alg, Fn &&fn) {
    switch (alg) {
    case IVPAlg::DOPRI54:
        return fn(std::integral_constant<IVPAlg, IVPAlg::DOPRI54>{});
    case IVPAlg::DOPRI87:
        return fn(std::integral_constant<IVPAlg, IVPAlg::DOPRI87>{});
    case IVPAlg::Tsit5:
        return fn(std::integral_constant<IVPAlg, IVPAlg::Tsit5>{});
    case IVPAlg::BS3:
        return fn(std::integral_constant<IVPAlg, IVPAlg::BS3>{});
    case IVPAlg::BS5:
        return fn(std::integral_constant<IVPAlg, IVPAlg::BS5>{});
    case IVPAlg::Vern7:
        return fn(std::integral_constant<IVPAlg, IVPAlg::Vern7>{});
    case IVPAlg::Vern8:
        return fn(std::integral_constant<IVPAlg, IVPAlg::Vern8>{});
    case IVPAlg::Vern9:
        return fn(std::integral_constant<IVPAlg, IVPAlg::Vern9>{});
    default:
        throw std::logic_error(
            "with_public_ivp_alg: unsupported IVPAlg for adaptive stepping (internal "
            "transcription tag passed where a public method was expected).");
    }
}

/// @brief User-settable integrator configuration, independent of the ODE type.
struct IntegratorSettings {
    IVPAlg method = IVPAlg::DOPRI87;      ///< Active RK method.
    double def_step_size = 0.1;           ///< Initial/fixed step size.
    bool adaptive = true;                 ///< Whether adaptive stepping is active.
    Eigen::VectorXd abs_tols;             ///< Per-component absolute tolerances.
    Eigen::VectorXd rel_tols;             ///< Per-component relative tolerances.
    int max_steps = 1'000'000;            ///< Hard cap on total steps.
    bool enable_vectorization = true;     ///< Whether SuperScalar evaluation is enabled.
    bool vectorize_batch_calls = true;    ///< Whether batch calls use the vectorized driver.
    ControllerVariant controller_variant; ///< Prototype step-size controller.
    ErrorNormType error_norm_type = ErrorNormType::RMS; ///< Error norm variant.
    double max_step_change = 10.0;                      ///< Max per-step growth ratio.
    double event_residual_tol = 1.0e-6;                 ///< Event residual tolerance.
    double event_abscissa_tol = 1.0e-6;                 ///< Event abscissa tolerance.
    int max_event_iters = 10;             ///< Max Newton iterations per event refinement.
    bool use_hairer_wanner_initdt = true; ///< Whether Hairer-Wanner auto-initdt is active.
};

/// @brief Adaptive Runge-Kutta integrator with dense output, event detection, and STM computation.
///
/// Wraps a user-supplied ODE VectorFunction and provides single-trajectory and parallel-batch
/// integration variants, all using the adaptive-step driver infrastructure. Also implements
/// the VectorFunction interface so it can be composed into optimal-control problem graphs.
///
/// @tparam DODE ODE VectorFunction type defining dynamics (IRC, XV, UV, PV, etc.).
template <class DODE>
struct Integrator : VectorFunction<Integrator<DODE>, SZ_SUM<DODE::IRC, 1>::value, DODE::IRC> {

    /// CRTP base type.
    using Base = VectorFunction<Integrator<DODE>, SZ_SUM<DODE::IRC, 1>::value, DODE::IRC>;
    VF_TYPE_ALIASES(Base);

    /// ODE state vector type.
    template <class Scalar> using ODEState = typename DODE::template Input<Scalar>;
    /// ODE derivative vector type.
    template <class Scalar> using ODEDeriv = typename DODE::template Output<Scalar>;

    using EventPack = tycho::integrators::EventPack; ///< Alias for the event specification type.
    /// Refined event crossing locations (1:1 with eventtimes).
    using EventLocsType = std::vector<std::vector<std::optional<ODEState<double>>>>;

    /// Differentiable stepper type: RK stepper over (ODE ∘ control) composed function.
    template <class PseudoODE, IVPAlg RKOp> using StepperType = RKStepper<PseudoODE, RKOp>;

    /// Type-erased single-step propagator.
    using StepperWrapperType = GenericFunction<SZ_SUM<DODE::IRC, 1>::value, DODE::IRC>;
    using ControllerType = GenericFunction<-1, -1>; ///< Type-erased control law function.
    using StopFuncType = GenericConditional<-1>;    ///< Type-erased stop-condition predicate.

    /// Return type of scalar integrate: final state.
    using IntegRet = ODEState<double>;
    /// Return type of dense integrate: trajectory states.
    using DenseRet = std::vector<ODEState<double>>;
    /// Return type of STM integrate: (final state, STM).
    using STMRet = std::tuple<IntegRet, Jacobian<double>>;

    /// Integrate with events return type.
    using IntegEventRet = std::tuple<IntegRet, EventLocsType>;
    /// Dense integrate with events return type.
    using DenseEventRet = std::tuple<DenseRet, EventLocsType>;
    /// STM integrate with events return type.
    using STMEventRet = std::tuple<IntegRet, Jacobian<double>, EventLocsType>;

    /// Control variable locator: index, index vector, or name(s).
    using ControlIndexType =
        std::variant<int, Eigen::VectorXi, std::string, std::vector<std::string>>;

    friend oc::CentralShootingDefect<DODE, Integrator>;

  protected:
    DODE ode_;                    ///< @internal The wrapped ODE.
    bool use_controller_ = false; ///< @internal Whether a user control law is active.
    ControllerType controller_;   ///< @internal Type-erased controller function.
    // User-provided controller specification: the GenericFunction for the
    // control law and the input-variable locations it reads. Empty when
    // the integrator has no user controller. std::optional encodes the
    // "no controller" branch structurally, so the copy-ctor only touches
    // a populated GenericFunction (its default-state copy throws).
    /// @internal
    /// @brief User control-law spec (function + input-variable locations); empty when no
    /// controller.
    std::optional<std::pair<ControllerType, Eigen::VectorXi>> controller_spec_;
    StepperWrapperType stepper_;         ///< @internal Type-erased RK stepper.
    IVPAlg rk_method_ = IVPAlg::DOPRI87; ///< @internal Active RK method.

  public:
    Integrator() { this->enable_vectorization_ = true; }

    /// @brief Constructs an Integrator over `dode` with the given RK method and initial step.
    Integrator(const DODE &dode, IVPAlg meth, double defstep) : Integrator() {
        // Use in_place_type to sidestep MSVC variant overload-resolution
        // ambiguity between the int and Eigen::VectorXi alternatives.
        ControlIndexType empty_ci{std::in_place_type<Eigen::VectorXi>};
        this->set_method(meth, dode, defstep, false, ControllerType{}, empty_ci);
        this->set_abs_tol(1.0e-12);
        this->set_rel_tol(0);
    }
    /// @brief Constructs an Integrator over `dode` (default DOPRI87 method) with the given step.
    Integrator(const DODE &dode, double defstep) : Integrator(dode, IVPAlg::DOPRI87, defstep) {}
    /// @brief Constructs an Integrator with a user control law and control-variable locations.
    Integrator(const DODE &dode, IVPAlg meth, double defstep, const ControllerType &ucon,
               const ControlIndexType &varlocs_t)
        : Integrator() {

        this->set_method(meth, dode, defstep, true, ucon, varlocs_t);
        this->set_abs_tol(1.0e-12);
        this->set_rel_tol(0);
    }
    // VectorXi overloads: explicitly wrap into ControlIndexType to avoid MSVC
    // variant implicit-conversion ambiguity (int vs VectorXi alternatives).
    /// @brief Constructs an Integrator with a user control law and explicit variable-location
    /// vector.
    Integrator(const DODE &dode, IVPAlg meth, double defstep, const ControllerType &ucon,
               const Eigen::VectorXi &varlocs)
        : Integrator(dode, meth, defstep, ucon,
                     ControlIndexType{std::in_place_type<Eigen::VectorXi>, varlocs}) {}
    /// @brief Constructs an Integrator with a user control law (default DOPRI87 method).
    Integrator(const DODE &dode, double defstep, const ControllerType &ucon,
               const ControlIndexType &varlocs_t)
        : Integrator(dode, IVPAlg::DOPRI87, defstep, ucon, varlocs_t) {}
    /// @brief Constructs an Integrator with a user control law and variable-location vector
    /// (default DOPRI87).
    Integrator(const DODE &dode, double defstep, const ControllerType &ucon,
               const Eigen::VectorXi &varlocs)
        : Integrator(dode, IVPAlg::DOPRI87, defstep, ucon,
                     ControlIndexType{std::in_place_type<Eigen::VectorXi>, varlocs}) {}
    /// @brief Constructs an Integrator with a constant control vector `v`.
    Integrator(const DODE &dode, IVPAlg meth, double defstep, const Eigen::VectorXd &v)
        : Integrator() {

        Eigen::VectorXi tloc(1);
        tloc[0] = dode.t_var();
        GenericFunction<-1, -1> ucon = Constant<-1, -1>(1, v);
        this->set_method(meth, dode, defstep, true, ucon, tloc);
        this->set_abs_tol(1.0e-12);
        this->set_rel_tol(0);
    }
    /// @brief Constructs an Integrator with a constant control vector `v` (default DOPRI87 method).
    Integrator(const DODE &dode, double defstep, const Eigen::VectorXd &v)
        : Integrator(dode, IVPAlg::DOPRI87, defstep, v) {}
    /// @brief Constructs an Integrator with a control law interpolated from an LGL table.
    Integrator(const DODE &dode, IVPAlg meth, double defstep, std::shared_ptr<LGLInterpTable> tab,
               const Eigen::VectorXi &ulocs)
        : Integrator() {

        Eigen::VectorXi varlocs(1);
        varlocs[0] = dode.t_var();
        ControllerType ucon = InterpFunction<-1>(tab, ulocs);
        this->set_method(meth, dode, defstep, true, ucon, varlocs);
        this->set_abs_tol(1.0e-12);
        this->set_rel_tol(0);
    }
    /// @brief Constructs an Integrator with an LGL-table control law (default DOPRI87 method).
    Integrator(const DODE &dode, double defstep, std::shared_ptr<LGLInterpTable> tab,
               const Eigen::VectorXi &ulocs)
        : Integrator(dode, IVPAlg::DOPRI87, defstep, tab, ulocs) {}

    /// @brief Constructs an Integrator with an LGL-table control law, inferring control locations
    /// from the ODE.
    Integrator(const DODE &dode, IVPAlg meth, double defstep, std::shared_ptr<LGLInterpTable> tab)
        : Integrator() {

        if (dode.input_rows() != tab->xtu_vars_ || dode.x_vars() != tab->x_vars_) {
            throw std::invalid_argument("Table data does not match expected dimension of ODE."
                                        " Please provide the indices variables in the table you "
                                        "want to interpret as controls.\n");
        }
        Eigen::VectorXi ulocs;
        ulocs.setLinSpaced(dode.u_vars(), dode.t_var() + 1, dode.t_var() + dode.u_vars());

        Eigen::VectorXi varlocs(1);
        varlocs[0] = dode.t_var();
        ControllerType ucon = InterpFunction<-1>(tab, ulocs);
        this->set_method(meth, dode, defstep, true, ucon, varlocs);
        this->set_abs_tol(1.0e-12);
        this->set_rel_tol(0);
    }
    /// @brief Constructs an Integrator with an LGL-table control law (default DOPRI87 method).
    Integrator(const DODE &dode, double defstep, std::shared_ptr<LGLInterpTable> tab)
        : Integrator(dode, IVPAlg::DOPRI87, defstep, tab) {}

    /// Reconfigures the stepper for a new RK method.
    ///
    /// Note: selecting a new method unconditionally resets the controller to
    /// that method's default kind (see `default_controller_for`). If you
    /// want a non-default controller, call `set_controller()` *after*
    /// `set_method()`. `get_controller()` can be used to inspect the
    /// current choice.
    void set_method(IVPAlg alg, const DODE &dode, double defstep, bool usecontrol,
                    const GenericFunction<-1, -1> &ucon, const ControlIndexType &varlocs_t) {

        if (!std::isfinite(defstep) || defstep <= 0.0) {
            throw ::std::invalid_argument(kInitialStepPositiveMsg);
        }
        this->def_step_size_ = defstep;
        // HW auto-initdt stays enabled — user can opt out via
        // set_initial_step_size() or set_auto_initial_dt(false).
        this->use_hairer_wanner_initdt_ = true;

        switch (alg) {
        case IVPAlg::DOPRI54:
            this->rk_method_ = IVPAlg::DOPRI54;
            this->error_order_ = 4;
            // DOPRI5 is the transcription-side tableau tag; DOPRI54 is the
            // runtime user-facing name.
            this->init_stepper_and_controller<IVPAlg::DOPRI5>(dode, usecontrol, ucon, varlocs_t);
            break;
        case IVPAlg::DOPRI87:
            this->rk_method_ = IVPAlg::DOPRI87;
            this->error_order_ = 7;
            this->init_stepper_and_controller<IVPAlg::DOPRI87>(dode, usecontrol, ucon, varlocs_t);
            break;
        case IVPAlg::Tsit5:
            this->rk_method_ = IVPAlg::Tsit5;
            this->error_order_ = 4;
            this->init_stepper_and_controller<IVPAlg::Tsit5Trans>(dode, usecontrol, ucon,
                                                                  varlocs_t);
            break;
        case IVPAlg::BS3:
            this->rk_method_ = IVPAlg::BS3;
            this->error_order_ = 2;
            this->init_stepper_and_controller<IVPAlg::BS3Trans>(dode, usecontrol, ucon, varlocs_t);
            break;
        case IVPAlg::BS5:
            this->rk_method_ = IVPAlg::BS5;
            this->error_order_ = 4;
            this->init_stepper_and_controller<IVPAlg::BS5Trans>(dode, usecontrol, ucon, varlocs_t);
            break;
        case IVPAlg::Vern7:
            this->rk_method_ = IVPAlg::Vern7;
            this->error_order_ = 6;
            this->init_stepper_and_controller<IVPAlg::Vern7Trans>(dode, usecontrol, ucon,
                                                                  varlocs_t);
            break;
        case IVPAlg::Vern8:
            this->rk_method_ = IVPAlg::Vern8;
            this->error_order_ = 7;
            this->init_stepper_and_controller<IVPAlg::Vern8Trans>(dode, usecontrol, ucon,
                                                                  varlocs_t);
            break;
        case IVPAlg::Vern9:
            this->rk_method_ = IVPAlg::Vern9;
            this->error_order_ = 8;
            this->init_stepper_and_controller<IVPAlg::Vern9Trans>(dode, usecontrol, ucon,
                                                                  varlocs_t);
            break;
        case IVPAlg::RK4Classic:
        case IVPAlg::DOPRI5:
        case IVPAlg::Tsit5Trans:
        case IVPAlg::BS3Trans:
        case IVPAlg::BS5Trans:
        case IVPAlg::Vern7Trans:
        case IVPAlg::Vern8Trans:
        case IVPAlg::Vern9Trans:
            throw std::invalid_argument(
                "Internal template-dispatch tags (RK4Classic, DOPRI5, Tsit5Trans, BS3Trans, "
                "BS5Trans, Vern7Trans, Vern8Trans, Vern9Trans) are not runtime-selectable. Use "
                "IVPAlg::DOPRI54, IVPAlg::DOPRI87, IVPAlg::Tsit5, IVPAlg::BS3, IVPAlg::BS5, "
                "IVPAlg::Vern7, IVPAlg::Vern8, or IVPAlg::Vern9.");
        default:
            throw std::logic_error("Integrator::set_method: unhandled IVPAlg enum value");
        }

        // default_controller_for returns a default-constructed controller —
        // its Params are known-valid by construction, so skip the redundant
        // validate_controller std::visit. If a future overload admits a
        // user-supplied controller, validate it at that call site instead.
        this->controller_variant_ = default_controller_for(alg);
        reset_controller(this->controller_variant_);
    }

    /// @internal
    /// @brief Wires up the RKStepper and optional controller for the selected RKOp tableau.
    template <IVPAlg RKOp>
    void init_stepper_and_controller(const DODE &odet, bool usecontrol,
                                     const GenericFunction<-1, -1> &ucon,
                                     const ControlIndexType &varlocs_t) {

        this->ode_ = odet;
        Eigen::VectorXi varlocs = this->get_var_locs(varlocs_t);
        this->set_io_rows(this->ode_.input_rows() + 1, this->ode_.input_rows());

        this->use_controller_ = usecontrol;
        if (this->use_controller_) {
            this->controller_spec_.emplace(ucon, varlocs);
        } else {
            // No user controller — leave the optional empty. std::optional
            // copies cleanly without invoking GenericFunction's null-throw,
            // so the Integrator stays copyable.
            this->controller_spec_.reset();
        }

        auto Stepper = StepperType<DODE, RKOp>(ode_);
        constexpr int IRC = decltype(Stepper)::IRC;
        constexpr int DUV = (DODE::UV == 1) ? -1 : DODE::UV;
        if constexpr (DODE::UV == 0) {
            this->stepper_ = StepperWrapperType(Stepper);
            this->controller_ = Arguments<-1>(ode_.u_vars());
        } else {
            if (!this->use_controller_) {
                this->stepper_ = StepperWrapperType(Stepper);
                this->controller_ = Arguments<-1>(ode_.u_vars());

            } else {

                if (ucon.output_rows() != ode_.u_vars()) {
                    throw std::invalid_argument(
                        "Controller output size does not match number of ode control variables");
                }

                if (ucon.input_rows() != varlocs.size()) {
                    throw std::invalid_argument("Controller input size is inconsistent with "
                                                "specified number of input state variables");
                }

                Arguments<DODE::IRC> odeargs(ode_.input_rows());
                ParsedInput<GenericFunction<-1, -1>, DODE::IRC, DUV> controllerfunc(
                    ucon, varlocs, ode_.input_rows());
                this->controller_ = controllerfunc;

                if constexpr (DODE::PV == 0) {

                    auto ode_args = StackedOutputs{odeargs.template head<DODE::XtV>(ode_.xt_vars()),
                                                   controllerfunc};
                    auto ode_expr = NestedFunction<DODE, decltype(ode_args)>(ode_, ode_args);
                    auto gen_ode =
                        GenericODE<GenericFunction<-1, -1>, DODE::XV, DODE::UV, DODE::PV>(
                            ode_expr, ode_.x_vars(), ode_.u_vars(), ode_.p_vars());
                    auto stepper_u = ode_args.eval(StepperType<decltype(gen_ode), RKOp>(gen_ode));
                    this->stepper_ = StepperWrapperType(stepper_u);
                } else {

                    auto ode_args =
                        StackedOutputs{odeargs.template head<DODE::XtV>(ode_.xt_vars()),
                                       controllerfunc, odeargs.template tail<-1>(ode_.p_vars())};
                    auto ode_expr = NestedFunction<DODE, decltype(ode_args)>(ode_, ode_args);
                    auto gen_ode =
                        GenericODE<GenericFunction<-1, -1>, DODE::XV, DODE::UV, DODE::PV>(
                            ode_expr, ode_.x_vars(), ode_.u_vars(), ode_.p_vars());
                    auto stepper_up = ode_args.eval(StepperType<decltype(gen_ode), RKOp>(gen_ode));
                    this->stepper_ = StepperWrapperType(stepper_up);
                }
            }
        }
    }

    /////////////////////////////////////////////////////////////////////////////////////

    /// @internal
    /// @brief Returns the type-erased stepper function.
    GenericFunction<-1, -1> get_stepper() { return this->stepper_; }

    /// @internal
    /// @brief Resolves a control-variable index spec to concrete variable locations.
    Eigen::VectorXi get_var_locs(const ControlIndexType &varlocs_t) {

        Eigen::VectorXi varlocs;

        /////////////////////////////////////////////////
        if (std::holds_alternative<int>(varlocs_t)) {
            varlocs.resize(1);
            varlocs[0] = std::get<int>(varlocs_t);
        } else if (std::holds_alternative<Eigen::VectorXi>(varlocs_t)) {
            varlocs = std::get<Eigen::VectorXi>(varlocs_t);
        } else if (std::holds_alternative<std::string>(varlocs_t)) {
            varlocs = this->ode_.idx(std::get<std::string>(varlocs_t));
        } else if (std::holds_alternative<std::vector<std::string>>(varlocs_t)) {

            std::vector<Eigen::VectorXi> varvec;
            int size = 0;
            auto tmpvars = std::get<std::vector<std::string>>(varlocs_t);

            for (auto tmpv : tmpvars) {
                varvec.push_back(this->ode_.idx(tmpv));
                size += varvec.back().size();
            }
            varlocs.resize(size);
            int next = 0;
            for (auto varv : varvec) {
                for (int i = 0; i < varv.size(); i++) {
                    varlocs[next] = varv[i];
                    next++;
                }
            }
        }
        return varlocs;
    }

    /// @internal Embedded error-estimator order p; the step-size exponent is 1/(p+1).
    int error_order_ = 7;
    double def_step_size_ = 0.1;    ///< @internal Initial/fixed step size.
    double max_step_change_ = 10.0; ///< @internal Max per-step growth ratio |dt_new/dt_old|.
    // Julia-style maxiters cap — safety net against runaway rejection loops or
    // pathological dynamics. The adaptive controller handles step-size control;
    // there is no hard min/max on dt, only a hard cap on iterations.
    int max_steps_ = 1'000'000; ///< @internal Hard cap on total steps before throwing.
    bool adaptive_ = true;      ///< @internal Whether adaptive step-size control is active.
    double event_residual_tol_ = 1.0e-6; ///< @internal Event residual tol (units of f).
    double event_abscissa_tol_ = 1.0e-6; ///< @internal Event abscissa tol (units of t).
    int max_event_iters_ = 10;           ///< @internal Max Newton iterations per event refinement.
    /// @internal
    /// @brief Whether batch calls use the vectorized driver.
    bool vectorize_batch_calls_ = true;

    // Prototype controller. Read-only during integrate — workers clone via
    // make_worker_controller(). Mutated only by set_method / set_controller,
    // neither of which is concurrent-safe with an in-flight integrate.
    /// @internal
    /// @brief Prototype controller; cloned per worker via make_worker_controller().
    ControllerVariant controller_variant_;
    ErrorNormType error_norm_type_ = ErrorNormType::RMS; ///< @internal Error norm variant.

    /// Validate that every state in a batch has the ODE's input length.
    template <class StateVec>
    void check_state_rows(const std::vector<StateVec> &xs, const char *func) const {
        const int expected = this->ode_.input_rows();
        for (int i = 0; i < static_cast<int>(xs.size()); i++) {
            if (xs[i].size() != expected) {
                throw std::invalid_argument(
                    fmt::format("Integrator::{0}: row {1} has length {2}, expected {3}.", func, i,
                                xs[i].size(), expected));
            }
        }
    }

    /// Build a per-call controller for a worker (or main thread): clone the
    /// prototype and reset internal state so it starts from first-step
    /// semantics. Centralizing avoids the "forgot the reset()" class of
    /// bug in per-lane controller construction.
    ControllerVariant make_worker_controller() const {
        ControllerVariant c = this->controller_variant_;
        reset_controller(c);
        return c;
    }

    /// Batch variant of make_worker_controller for SIMD/vectorized-batch paths
    /// that need one reset controller per trajectory.
    std::vector<ControllerVariant> make_worker_controllers(int n) const {
        std::vector<ControllerVariant> ctrls;
        ctrls.reserve(n);
        for (int i = 0; i < n; ++i)
            ctrls.push_back(this->make_worker_controller());
        return ctrls;
    }

    /// Compose and throw the aggregated segment-failure diagnostic.
    /// `primary_tag` identifies which side raised the primary failure
    /// (main-thread vs. worker segment); `extras` holds the drained-future
    /// what() strings. Caps at kMaxExtras to keep the composite message
    /// bounded under large n_parts. `unevaluable` says that every failure was
    /// an hven::EvaluationError; the composite is then one too, so a solver
    /// still sees a point it can step back from.
    [[noreturn]] static void
    throw_aggregated_segment_failure(const char *primary_tag, const char *extras_tag,
                                     const std::string &primary_msg,
                                     const std::vector<std::string> &extras, bool unevaluable) {
        constexpr std::size_t kMaxExtras = 5;
        std::string joined = std::string("integrate_stm_parallel: ") + primary_tag + ": " +
                             primary_msg + "; " + extras_tag + " (" +
                             std::to_string(extras.size()) + "): ";
        std::size_t shown = std::min(extras.size(), kMaxExtras);
        for (std::size_t k = 0; k < shown; ++k) {
            if (k)
                joined += " | ";
            joined += extras[k];
        }
        if (extras.size() > kMaxExtras) {
            joined += " | ... and " + std::to_string(extras.size() - kMaxExtras) + " more";
        }
        if (unevaluable) {
            throw hven::EvaluationError(joined);
        }
        throw std::runtime_error(joined);
    }

    /// Shared message for the two setter paths that reject a non-positive
    /// initial step (constructor path via set_method and the explicit
    /// set_initial_step_size). Kept in one place so they can't drift.
    static constexpr const char *kInitialStepPositiveMsg =
        "Initial step size must be strictly positive (backward integration is driven by tf < t0, "
        "not by sign of h; zero would divide-by-zero in the fixed-step path).";

    /// Wrap `f()` so an hven::EvaluationError it raises names its trajectory.
    /// Every other exception passes unchanged: a batch runs inside a solve,
    /// and a solver hands the caller the exception as it was thrown.
    template <class F> static auto name_unevaluable_trajectory(int i, F &&f) {
        try {
            return std::forward<F>(f)();
        } catch (const hven::EvaluationError &e) {
            throw hven::EvaluationError("trajectory " + std::to_string(i) + ": " + e.what());
        }
    }

    /// Wrap `f()` so any std::exception it raises is rethrown with a
    /// `"trajectory i: "` prefix; preserves hven::EvaluationError (a solver
    /// steps back from it) and the four std::exception subclasses nanobind
    /// maps specifically (invalid_argument, out_of_range, domain_error,
    /// logic_error); anything else collapses to std::runtime_error.
    template <class F> static auto decorate_trajectory(int i, F &&f) {
        auto decorate = [i](const char *w) { return "trajectory " + std::to_string(i) + ": " + w; };
        try {
            return std::forward<F>(f)();
        } catch (const hven::EvaluationError &e) {
            throw hven::EvaluationError(decorate(e.what()));
        } catch (const std::invalid_argument &e) {
            throw std::invalid_argument(decorate(e.what()));
        } catch (const std::out_of_range &e) {
            throw std::out_of_range(decorate(e.what()));
        } catch (const std::domain_error &e) {
            throw std::domain_error(decorate(e.what()));
        } catch (const std::logic_error &e) {
            throw std::logic_error(decorate(e.what()));
        } catch (const std::exception &e) {
            throw std::runtime_error(decorate(e.what()));
        }
    }

    // `mutable` so const-qualified public wrappers can write back post-call
    // (VectorFunction::compute contract forces compute_impl to be const).
    // Parallel paths that can't safely write back document that via
    // get_naccept/get_nreject docstrings.
    // int64_t so batch aggregation across thousands of trajectories ×
    // millions of steps cannot silently wrap (the per-trajectory `int`
    // locals threaded through driver loops are bounded by `max_steps`,
    // but their sum on the BatchCounterWriteback writeback path is not).
    mutable int64_t naccept_ = 0; ///< @internal Accepted-step count from the most recent call.
    mutable int64_t nreject_ = 0; ///< @internal Rejected-step count from the most recent call.

    // Writes local na/nr into the member counters on scope exit (success
    // OR exception unwind). Without this, a failed integrate() would leave
    // `get_naccept()` returning the previous call's value — misleading when
    // debugging where a long run blew up. Mutable members allow a
    // const-Integrator reference to write through.
    /// @internal
    /// @brief RAII guard that writes per-call naccept/nreject back into the Integrator on scope
    /// exit.
    struct CounterWriteback {
        const Integrator &integ; ///< @internal Target integrator.
        int &na;                 ///< @internal Local accepted-step counter.
        int &nr;                 ///< @internal Local rejected-step counter.
        ~CounterWriteback() noexcept {
            integ.naccept_ = na;
            integ.nreject_ = nr;
        }
    };

    // Vector analogue of CounterWriteback: sums per-trajectory counters
    // into the member counters on scope exit. On exception the members
    // reflect only trajectories that completed before the first failure;
    // unstarted lanes contribute zero.
    /// @internal
    /// @brief RAII guard that sums per-trajectory naccept/nreject vectors into Integrator
    /// counters.
    struct BatchCounterWriteback {
        const Integrator &integ;      ///< @internal Target integrator.
        const std::vector<int> &nacc; ///< @internal Per-trajectory accepted-step counters.
        const std::vector<int> &nrej; ///< @internal Per-trajectory rejected-step counters.
        ~BatchCounterWriteback() noexcept {
            integ.naccept_ = std::accumulate(nacc.begin(), nacc.end(), int64_t{0});
            integ.nreject_ = std::accumulate(nrej.begin(), nrej.end(), int64_t{0});
        }
    };

    /// @internal
    /// @brief RAII guard that writes the event refinement failure count into the Integrator on
    /// scope exit.
    struct EventCounterWriteback {
        const Integrator &integ; ///< @internal Target integrator.
        int &nfailed;            ///< @internal Local event-refinement failure counter.
        // Counter is exposed via get_failed_event_count(); callers that
        // care about silent nullopt slots should poll that instead.
        ~EventCounterWriteback() noexcept {
            integ.n_failed_event_refinements_.store(static_cast<int64_t>(nfailed));
        }
    };

    /// @internal
    /// @brief RAII guard that sums per-trajectory event failure counts into the Integrator
    /// counter.
    struct BatchEventCounterWriteback {
        const Integrator &integ; ///< @internal Target integrator.
        /// @internal
        /// @brief Per-trajectory event-refinement failure counters.
        const std::vector<int> &nfailed;
        ~BatchEventCounterWriteback() noexcept {
            integ.n_failed_event_refinements_.store(
                std::accumulate(nfailed.begin(), nfailed.end(), int64_t{0}));
        }
    };

    // Copyable wrapper around std::atomic<int64_t>. The atomic itself is
    // non-copyable, but Integrator must remain copyable (control laws and
    // ode_phase clone integrators by value). Copy/move performs an
    // acquire-load + release-store; the resulting object holds an
    // observationally-identical snapshot, with the same per-load atomicity
    // guarantees as the source. The acquire/release ordering is baked into
    // the load()/store() members so all call sites use a single, file-wide
    // ordering convention — direct access to the atomic is intentionally
    // forbidden to prevent a future call site from quietly weakening the
    // ordering.
    /// @internal
    /// @brief Copyable wrapper around std::atomic<int64_t>; lets Integrator remain copyable.
    class AtomicInt64 {
      public:
        AtomicInt64() = default; ///< @internal Default-constructs to zero.
        /// @internal
        /// @brief Copy-constructs via acquire-load of the source.
        AtomicInt64(const AtomicInt64 &o) noexcept : value_(o.load()) {}
        /// @internal
        /// @brief Copy-assigns via acquire-load + release-store.
        AtomicInt64 &operator=(const AtomicInt64 &o) noexcept {
            if (this != &o)
                store(o.load());
            return *this;
        }
        /// @internal
        /// @brief Move-constructs via acquire-load of the source.
        AtomicInt64(AtomicInt64 &&o) noexcept : value_(o.load()) {}
        /// @internal
        /// @brief Move-assigns via acquire-load + release-store.
        AtomicInt64 &operator=(AtomicInt64 &&o) noexcept {
            if (this != &o)
                store(o.load());
            return *this;
        }
        /// @internal
        /// @brief Acquire-loads the stored value.
        int64_t load() const noexcept { return value_.load(std::memory_order_acquire); }
        /// @internal
        /// @brief Release-stores `v`.
        void store(int64_t v) noexcept { value_.store(v, std::memory_order_release); }

      private:
        std::atomic<int64_t> value_{0}; ///< @internal Underlying atomic counter.
    };

    // Count of event refinements that failed both bisect+Newton passes.
    // Such crossings occupy std::nullopt slots in the returned eventstates
    // vector (1:1 with eventtimes); the counter is a cheap aggregate for
    // callers that only want to know "did anything drop?". Published by
    // EventCounterWriteback / BatchEventCounterWriteback on scope exit
    // (success or unwind), so the value is always current after any
    // public find_events / integrate call. atomic so concurrent reads via
    // get_failed_event_count() do not race the writeback store on x86;
    // release-store + acquire-load is one mov each on the single-threaded
    // path.
    /// @internal
    /// @brief Count of event crossings that failed both refinement passes.
    mutable AtomicInt64 n_failed_event_refinements_{};

    // Flipped off by set_initial_step_size() so a caller-supplied initial
    // step is respected (principle of least surprise).
    /// @internal
    /// @brief Whether Hairer-Wanner auto-initdt is active.
    bool use_hairer_wanner_initdt_ = true;

    ODEDeriv<double> abs_tols_; ///< @internal Per-component absolute tolerances.
    ODEDeriv<double> rel_tols_; ///< @internal Per-component relative tolerances.

    // Tolerance setters size themselves from `ode_.x_vars()`, which is
    // populated by `set_method`. Constructors call `set_method` before any
    // tolerance setter for that reason.
    /// @brief Sets a scalar absolute tolerance applied to every state component.
    void set_abs_tol(double tol) {
        if (!std::isfinite(tol) || tol < 0.0) {
            throw std::invalid_argument("abs_tol must be finite and >= 0; got " +
                                        std::to_string(tol));
        }
        this->abs_tols_.setConstant(this->ode_.x_vars(), tol);
    }
    /// @brief Sets a scalar relative tolerance applied to every state component.
    void set_rel_tol(double tol) {
        if (!std::isfinite(tol) || tol < 0.0) {
            throw std::invalid_argument("rel_tol must be finite and >= 0; got " +
                                        std::to_string(tol));
        }
        this->rel_tols_.setConstant(this->ode_.x_vars(), tol);
    }

    /// @brief Sets per-component absolute tolerances (sized to the ODE's x_vars).
    void set_abs_tols(ODEDeriv<double> tol) {
        if (tol.size() != this->ode_.x_vars()) {
            throw std::invalid_argument("Incorrectly sized tolerance vector.");
        }
        for (Eigen::Index i = 0; i < tol.size(); ++i) {
            if (!std::isfinite(tol[i]) || tol[i] < 0.0) {
                throw std::invalid_argument("abs_tols[" + std::to_string(i) +
                                            "] must be finite and >= 0; got " +
                                            std::to_string(tol[i]));
            }
        }
        this->abs_tols_ = tol;
    }
    /// @brief Sets per-component relative tolerances (sized to the ODE's x_vars).
    void set_rel_tols(ODEDeriv<double> tol) {
        if (tol.size() != this->ode_.x_vars()) {
            throw std::invalid_argument("Incorrectly sized tolerance vector.");
        }
        for (Eigen::Index i = 0; i < tol.size(); ++i) {
            if (!std::isfinite(tol[i]) || tol[i] < 0.0) {
                throw std::invalid_argument("rel_tols[" + std::to_string(i) +
                                            "] must be finite and >= 0; got " +
                                            std::to_string(tol[i]));
            }
        }
        this->rel_tols_ = tol;
    }

    /// @brief Returns the per-component absolute tolerances.
    ODEDeriv<double> get_abs_tols() const { return this->abs_tols_; }
    /// @brief Returns the per-component relative tolerances.
    ODEDeriv<double> get_rel_tols() const { return this->rel_tols_; }

    /// @brief Selects the adaptive step-size controller kind (I, PI, or PID).
    void set_controller(IVPController kind) {
        // Same reasoning as set_method: controller_defaults_for returns a
        // default-constructed controller whose Params are valid by design.
        // Skip validate_controller to avoid the extra std::visit per call.
        this->controller_variant_ = controller_defaults_for(this->rk_method_, kind);
        reset_controller(this->controller_variant_);
    }

    /// @brief Returns the active controller kind (I, PI, or PID).
    IVPController get_controller() const {
        if (std::holds_alternative<IController>(this->controller_variant_))
            return IVPController::I;
        if (std::holds_alternative<PIController>(this->controller_variant_))
            return IVPController::PI;
        return IVPController::PID;
    }

    /// @brief Sets the error norm variant used by the adaptive controller.
    void set_error_norm(ErrorNormType t) { this->error_norm_type_ = t; }
    /// @brief Returns the active error norm variant.
    ErrorNormType get_error_norm() const { return this->error_norm_type_; }

    /// @brief Returns the accepted-step count from the most recent integration.
    int64_t get_naccept() const { return this->naccept_; }
    /// @brief Returns the rejected-step count from the most recent integration.
    int64_t get_nreject() const { return this->nreject_; }

    /// Number of event crossings whose bisect+Newton refinement failed
    /// (both passes) during the most recent `integrate*` call that took
    /// events. `eventstates` from `find_events` keeps 1:1 alignment with
    /// `eventtimes` and marks each such crossing with `std::nullopt`; this
    /// counter is a cheap summary of how many nullopts are present. Reset
    /// to 0 at the start of every `find_events` invocation.
    [[nodiscard]] int64_t get_failed_event_count() const {
        return this->n_failed_event_refinements_.load();
    }

    /// @brief Enables or disables Hairer-Wanner automatic initial-step estimation.
    void set_auto_initial_dt(bool on) { this->use_hairer_wanner_initdt_ = on; }
    /// @brief Returns whether Hairer-Wanner automatic initial-step estimation is active.
    bool get_auto_initial_dt() const { return this->use_hairer_wanner_initdt_; }

    /// Set the initial step size used when Hairer-Wanner auto-initdt is off
    /// (and as the fixed step when adaptive_ is false). Calling this flips HW
    /// auto-initdt off so the caller's value is respected — re-enable with
    /// set_auto_initial_dt(true) if desired.
    void set_initial_step_size(double h) {
        if (!std::isfinite(h) || h <= 0.0) {
            throw ::std::invalid_argument(kInitialStepPositiveMsg);
        }
        this->def_step_size_ = h;
        this->use_hairer_wanner_initdt_ = false;
    }

    /// Julia-style maxiters cap. Integration throws std::runtime_error if the
    /// adaptive loop takes more than `n` steps (accepted + rejected). Default
    /// is 1'000'000 — large enough to be invisible in normal use, small
    /// enough to bound a runaway rejection loop.
    void set_max_steps(int n) {
        if (n <= 0) {
            throw ::std::invalid_argument("max_steps must be positive.");
        }
        this->max_steps_ = n;
    }

    /// @brief Returns the maximum step count cap.
    int get_max_steps() const { return this->max_steps_; }

    /// Upper bound on per-step growth (dt_next / dt_current). Must be
    /// strictly greater than 1 — at or below 1 degenerates the clamp into
    /// a divide-or-shrink that drives dt to zero.
    void set_max_step_change(double v) {
        if (!(v > 1.0) || !std::isfinite(v)) {
            throw std::invalid_argument("max_step_change must be finite and > 1; got " +
                                        std::to_string(v));
        }
        this->max_step_change_ = v;
    }
    /// @brief Returns the maximum per-step growth ratio.
    double get_max_step_change() const { return this->max_step_change_; }

    /// Residual (f-units) tolerance for event-crossing refinement: Newton
    /// accepts a root when |f(tevent)| <= event_residual_tol. Scale it to the
    /// magnitude of your event function — a large-scale event (|f| ~ 1e8) needs
    /// a correspondingly larger residual tol to refine at all. Must be > 0.
    void set_event_residual_tol(double v) {
        if (!(std::isfinite(v) && v > 0.0)) {
            throw std::invalid_argument("event_residual_tol must be finite and > 0; got " +
                                        std::to_string(v));
        }
        this->event_residual_tol_ = v;
    }
    /// @brief Returns the event residual (f-units) refinement tolerance.
    double get_event_residual_tol() const { return this->event_residual_tol_; }

    /// Abscissa (t-units) tolerance for event-crossing refinement: bisection
    /// narrows the [tlow, thigh] bracket until its half-width is below this (or
    /// the machine-precision floor). Governs located-time precision. Must be > 0.
    void set_event_abscissa_tol(double v) {
        if (!(std::isfinite(v) && v > 0.0)) {
            throw std::invalid_argument("event_abscissa_tol must be finite and > 0; got " +
                                        std::to_string(v));
        }
        this->event_abscissa_tol_ = v;
    }
    /// @brief Returns the event abscissa (t-units) refinement tolerance.
    double get_event_abscissa_tol() const { return this->event_abscissa_tol_; }

    /// Max Newton iterations for event refinement. Must be >= 1 — zero
    /// silently skips the Newton polish, leaving only the two-iter
    /// bisect bracket and degrading refinement quality without any
    /// surface signal.
    void set_max_event_iters(int n) {
        if (n < 1) {
            throw std::invalid_argument("max_event_iters must be >= 1; got " + std::to_string(n));
        }
        this->max_event_iters_ = n;
    }
    /// @brief Returns the maximum Newton iterations per event refinement.
    int get_max_event_iters() const { return this->max_event_iters_; }

    /// Active RK method. Exposed so other Integrator instantiations can copy
    /// settings across different DODE template parameters without needing to
    /// be declared a friend.
    IVPAlg get_method() const { return this->rk_method_; }

    /// @brief Returns the user-settable integrator configuration.
    IntegratorSettings get_settings() const {
        IntegratorSettings s;
        s.method = this->rk_method_;
        s.def_step_size = this->def_step_size_;
        s.adaptive = this->adaptive_;
        s.abs_tols = this->abs_tols_;
        s.rel_tols = this->rel_tols_;
        s.max_steps = this->max_steps_;
        s.enable_vectorization = this->enable_vectorization_;
        s.vectorize_batch_calls = this->vectorize_batch_calls_;
        s.controller_variant = this->controller_variant_;
        s.error_norm_type = this->error_norm_type_;
        s.max_step_change = this->max_step_change_;
        s.event_residual_tol = this->event_residual_tol_;
        s.event_abscissa_tol = this->event_abscissa_tol_;
        s.max_event_iters = this->max_event_iters_;
        s.use_hairer_wanner_initdt = this->use_hairer_wanner_initdt_;
        return s;
    }

    /// @brief Apply a user-settable configuration; ODE-structure state and
    /// per-call output counters are not changed.
    /// @param s  Settings, for example from get_settings() of another integrator.
    /// @throws std::invalid_argument if a tolerance vector does not have x_vars() entries.
    void apply_settings(const IntegratorSettings &s) {
        const bool target_uses_controller = this->use_controller_;
        // The target keeps its own controller wiring —
        // varlocs and the user-controller function are ODE-structure state,
        // not user config, so they don't carry across from src. When the
        // target uses a controller, controller_spec_ has_value (invariant
        // tied to use_controller_); the no-controller branch ignores
        // ucon/varlocs entirely so the default-constructed placeholders
        // are never copied by set_method (which takes by const&).
        ControllerType target_controller_source;
        Eigen::VectorXi target_controller_varlocs;
        if (target_uses_controller) {
            target_controller_source = this->controller_spec_->first;
            target_controller_varlocs = this->controller_spec_->second;
        }

        this->set_method(s.method, this->ode_, s.def_step_size, target_uses_controller,
                         target_controller_source, target_controller_varlocs);

        // Tolerances are sized to the source ODE's x_vars().  set_abs_tols /
        // set_rel_tols enforce dimension agreement with the target's
        // ode_.x_vars(); apply_settings must enforce the same invariant
        // because the settings record admits arbitrary source
        // and target dimensions, and downstream consumers
        // (driver.integrate, initial-step estimation, residual scaling)
        // index abs_tols_ / rel_tols_ by the target's x_vars().  A silent
        // size mismatch would surface as Eigen dimension assertions in
        // debug builds and as out-of-bounds reads in release.
        if (s.abs_tols.size() != this->ode_.x_vars()) {
            throw std::invalid_argument("copy_settings_from: src abs_tols size (" +
                                        std::to_string(s.abs_tols.size()) +
                                        ") does not match target ode_.x_vars() (" +
                                        std::to_string(this->ode_.x_vars()) + ")");
        }
        if (s.rel_tols.size() != this->ode_.x_vars()) {
            throw std::invalid_argument("copy_settings_from: src rel_tols size (" +
                                        std::to_string(s.rel_tols.size()) +
                                        ") does not match target ode_.x_vars() (" +
                                        std::to_string(this->ode_.x_vars()) + ")");
        }

        this->adaptive_ = s.adaptive;
        this->abs_tols_ = s.abs_tols;
        this->rel_tols_ = s.rel_tols;
        this->max_steps_ = s.max_steps;
        this->enable_vectorization_ = s.enable_vectorization;
        this->vectorize_batch_calls_ = s.vectorize_batch_calls;
        this->controller_variant_ = s.controller_variant;
        this->error_norm_type_ = s.error_norm_type;
        this->max_step_change_ = s.max_step_change;
        this->event_residual_tol_ = s.event_residual_tol;
        this->event_abscissa_tol_ = s.event_abscissa_tol;
        this->max_event_iters_ = s.max_event_iters;
        this->use_hairer_wanner_initdt_ = s.use_hairer_wanner_initdt;
        this->def_step_size_ = s.def_step_size;
    }

    /// Shallow-copy user-settable config from a source Integrator (possibly
    /// over a different DODE template parameter); ODE-structure state and
    /// per-call output counters are not copied.
    template <class OtherDODE> void copy_settings_from(const Integrator<OtherDODE> &src) {
        this->apply_settings(src.get_settings());
    }

    /////////////////////////////////////////////////////////////////////////////////////

  protected:
    /// @internal
    /// @brief Method order p for a user-selectable algorithm (p = ErrorOrder + 1;
    /// see the per-alg error_order assignments in set_method).
    static int method_order_for(IVPAlg alg) {
        switch (alg) {
        case IVPAlg::DOPRI54:
            return 5;
        case IVPAlg::DOPRI87:
            return 8;
        case IVPAlg::Tsit5:
            return 5;
        case IVPAlg::BS3:
            return 3;
        case IVPAlg::BS5:
            return 5;
        case IVPAlg::Vern7:
            return 7;
        case IVPAlg::Vern8:
            return 8;
        case IVPAlg::Vern9:
            return 9;
        default:
            throw std::logic_error("method_order_for: algorithm not user-selectable");
        }
    }

    /// @internal
    /// @brief Per-method Lund PI/PID gains (β1, β2), matching OrdinaryDiffEq's
    /// `beta2_default(alg)` and `beta1_default(alg, β2)`. Generic: β2 = 2/(5·order),
    /// β1 = 1/order − 3·β2/4 (which equals 7/(10·order)). DOPRI54 (DP5) overrides
    /// β2 = 4/100, giving β1 = 17/100. Used for off-preference PI and for PID
    /// defaults so both track the method order rather than the struct-default
    /// order-5 values.
    static void default_lund_betas_for(IVPAlg alg, double &beta1, double &beta2) {
        if (alg == IVPAlg::DOPRI54) {
            beta1 = 17.0 / 100.0;
            beta2 = 4.0 / 100.0;
            return;
        }
        const double order = static_cast<double>(method_order_for(alg));
        beta2 = 2.0 / (5.0 * order);
        beta1 = 1.0 / order - 3.0 * beta2 / 4.0;
    }

    /// @internal
    /// @brief Returns the default step-size controller variant with per-method tuned parameters.
    static ControllerVariant default_controller_for(IVPAlg alg) {
        switch (alg) {
        case IVPAlg::DOPRI54: {
            PIController c;
            c.beta1_ = 17.0 / 100.0; // DOPRI54 override: 1/order - 3·β₂/4 = 17/100
            c.beta2_ = 4.0 / 100.0;
            c.gamma_ = 0.9;
            c.qmin_ = 1.0 / 5.0;
            c.qmax_ = 10.0;
            return c;
        }
        case IVPAlg::DOPRI87: {
            IController c;
            c.gamma_ = 0.9;
            c.qmin_ = 1.0 / 3.0; // DP8 override
            c.qmax_ = 6.0;
            return c;
        }
        case IVPAlg::Tsit5: {
            PIController c;
            c.beta1_ = 7.0 / 50.0; // Julia generic: 7/(10·order), order=5
            c.beta2_ = 2.0 / 25.0; // Julia generic: 2/(5·order),  order=5
            return c;
        }
        case IVPAlg::BS3: {
            PIController c;
            c.beta1_ = 7.0 / 30.0; // order=3
            c.beta2_ = 2.0 / 15.0;
            return c;
        }
        case IVPAlg::BS5: {
            PIController c;
            c.beta1_ = 7.0 / 50.0; // order=5
            c.beta2_ = 2.0 / 25.0;
            return c;
        }
        case IVPAlg::Vern7: {
            PIController c;
            c.beta1_ = 1.0 / 10.0; // 7/(10·7)
            c.beta2_ = 2.0 / 35.0; // 2/(5·7)
            return c;
        }
        case IVPAlg::Vern8: {
            PIController c;
            c.beta1_ = 7.0 / 80.0; // order=8
            c.beta2_ = 1.0 / 20.0; // 2/(5·8)
            return c;
        }
        case IVPAlg::Vern9: {
            PIController c;
            c.beta1_ = 7.0 / 90.0; // order=9
            c.beta2_ = 2.0 / 45.0; // 2/(5·9)
            return c;
        }
        default:
            throw std::logic_error("default_controller_for: algorithm not user-selectable");
        }
    }

    /// @internal
    /// @brief Returns a controller of the requested kind with per-method tuned parameters
    /// when available; falls back to generic defaults for off-preference combinations.
    static ControllerVariant controller_defaults_for(IVPAlg alg, IVPController kind) {
        auto preferred = default_controller_for(alg);
        switch (kind) {
        case IVPController::I:
            if (std::holds_alternative<IController>(preferred))
                return preferred;
            return IController{};
        case IVPController::PI: {
            if (std::holds_alternative<PIController>(preferred))
                return preferred;
            // Off-preference PI (e.g. DOPRI87, whose default is I): use the
            // order-scaled Lund gains for THIS method's order, not the
            // struct-default order-5 betas.
            PIController c;
            default_lund_betas_for(alg, c.beta1_, c.beta2_);
            return c;
        }
        case IVPController::PID: {
            // OrdinaryDiffEq's PID defaults reuse beta1_default/beta2_default —
            // the same order-scaled Lund pair as PI — with β3 = 0, NOT the
            // pure-integral (1, 0, 0) struct default.
            PIDController c;
            default_lund_betas_for(alg, c.beta1_, c.beta2_);
            c.beta3_ = 0.0;
            return c;
        }
        }
        // Unreachable — switch is exhaustive over IVPController.
        throw std::logic_error("controller_defaults_for: unknown IVPController kind");
    }

    /// @internal
    /// @brief Applies the user controller to the state tuple, filling the control variables
    /// in-place.
    template <class State> void update_control(State &xtup) const {
        if constexpr (DODE::UV != 0) {
            if (this->use_controller_) {
                this->controller_.compute(xtup, xtup.template segment<DODE::UV>(
                                                    this->ode_.t_var() + 1, this->ode_.u_vars()));
            }
        }
    }

    /// @internal
    /// @brief Scalar adaptive integration worker with full state/deriv storage control.
    ///
    /// Per-call state lives in three caller-owned references:
    ///   - `controller`: seeded (and pre-reset) by the caller from
    ///     `this->controller_variant_`; mutated during the run.
    ///   - `naccept`, `nreject`: caller-owned counters; incremented by
    ///     this function. Caller zero-initializes before the call.
    /// The function never reads or writes the member-side
    /// `naccept_`, `nreject_`, or `controller_variant_` fields. This
    /// makes concurrent calls on the same `Integrator` instance safe
    /// from member-state races.
    Output<double> integrate_impl(const ODEState<double> &x, double tf,
                                  const std::vector<EventPack> &events,
                                  std::vector<std::vector<Eigen::Vector2d>> &eventtimes,
                                  bool storestates, bool storederivs, bool storemidpoints,
                                  std::vector<ODEState<double>> &states,
                                  std::vector<ODEDeriv<double>> &derivs,
                                  ControllerVariant &controller, int &naccept, int &nreject) const {

        integrators::AdaptiveConfig cfg{this->error_order_,
                                        this->error_norm_type_,
                                        this->def_step_size_,
                                        this->max_step_change_,
                                        this->max_steps_,
                                        this->adaptive_,
                                        this->use_hairer_wanner_initdt_};

        auto update_control_fn = [this](auto &s) { this->update_control(s); };

        return with_public_ivp_alg(this->rk_method_, [&](auto alg_tag) -> Output<double> {
            constexpr IVPAlg Alg = alg_tag.value;
            using Driver = integrators::AdaptiveDriver<Alg, DODE, double>;
            Driver driver;
            typename Driver::IO io{naccept,     nreject,        events, eventtimes, storestates,
                                   storederivs, storemidpoints, states, derivs};
            return driver.integrate(this->ode_, x, tf, cfg, this->abs_tols_, this->rel_tols_,
                                    controller, io, update_control_fn);
        });
    }

    /// @internal
    /// @brief Vectorized (multi-trajectory) integration worker; same contract as integrate_impl
    /// but with per-trajectory controllers and counters. Drives a SIMD/batched AdaptiveDriver.
    std::vector<Output<double>>
    integrate_impl_vectorized(const std::vector<ODEState<double>> &xs, const Eigen::VectorXd &tfs,
                              const std::vector<EventPack> &events,
                              std::vector<std::vector<std::vector<Eigen::Vector2d>>> &eventtimes_s,
                              bool storestates, bool storederivs, bool storemidpoints,
                              std::vector<std::vector<ODEState<double>>> &states_s,
                              std::vector<std::vector<ODEDeriv<double>>> &derivs_s,
                              std::vector<ControllerVariant> &controllers, std::vector<int> &nacc,
                              std::vector<int> &nrej) const {

        integrators::AdaptiveConfig cfg{this->error_order_,
                                        this->error_norm_type_,
                                        this->def_step_size_,
                                        this->max_step_change_,
                                        this->max_steps_,
                                        this->adaptive_,
                                        this->use_hairer_wanner_initdt_};

        auto update_control_fn = [this](auto &s) { this->update_control(s); };

        return with_public_ivp_alg(
            this->rk_method_, [&](auto alg_tag) -> std::vector<Output<double>> {
                constexpr IVPAlg Alg = alg_tag.value;
                using Driver = integrators::ParallelDriver<Alg, DODE>;
                Driver driver;
                typename Driver::IO io{nacc,           nrej,        events,
                                       eventtimes_s,   storestates, storederivs,
                                       storemidpoints, states_s,    derivs_s};
                return driver.integrate(this->ode_, xs, tfs, cfg, this->abs_tols_, this->rel_tols_,
                                        controllers, io, update_control_fn);
            });
    }

    /// \name Thread-safe `_core` helpers
    /// Caller owns controller + counters by reference; function never
    /// touches `this->controller_variant_` / `naccept_` / `nreject_` —
    /// this is what makes concurrent worker invocations race-free.
    /// @{

    /// @internal
    /// @brief Scalar integrate (no events, no dense output).
    IntegRet integrate_core(const ODEState<double> &x0, double tf, ControllerVariant &controller,
                            int &naccept, int &nreject) const {
        ODEState<double> xf;
        std::vector<EventPack> events;
        std::vector<std::vector<Eigen::Vector2d>> eventtimes;
        bool storestates = false;
        bool storederivs = false;
        bool storemidpoints = false;
        std::vector<ODEState<double>> xs;
        std::vector<ODEDeriv<double>> d_xs;
        xf = this->integrate_impl(x0, tf, events, eventtimes, storestates, storederivs,
                                  storemidpoints, xs, d_xs, controller, naccept, nreject);
        return xf;
    }

    /// @internal
    /// @brief Scalar integrate with events, forwarding nfailed = 0.
    IntegEventRet integrate_core(const ODEState<double> &x0, double tf,
                                 const std::vector<EventPack> &events,
                                 ControllerVariant &controller, int &naccept, int &nreject) const {
        int nfailed = 0;
        return this->integrate_core(x0, tf, events, controller, naccept, nreject, nfailed);
    }

    /// @internal
    /// @brief Scalar integrate with events, storing all states/derivs and refining event
    /// crossings.
    IntegEventRet integrate_core(const ODEState<double> &x0, double tf,
                                 const std::vector<EventPack> &events,
                                 ControllerVariant &controller, int &naccept, int &nreject,
                                 int &nfailed_event_refinements) const {
        nfailed_event_refinements = 0;
        ODEState<double> xf;
        std::vector<std::vector<Eigen::Vector2d>> eventtimes;
        bool storestates = true;
        bool storederivs = true;
        bool storemidpoints = true;
        std::vector<ODEState<double>> xs;
        std::vector<ODEDeriv<double>> d_xs;
        xf = this->integrate_impl(x0, tf, events, eventtimes, storestates, storederivs,
                                  storemidpoints, xs, d_xs, controller, naccept, nreject);
        EventLocsType eventlocs(events.size());
        for (const auto &etimes : eventtimes) {
            if (etimes.size() > 0) {
                auto tab = this->make_table(xs, d_xs, false);
                eventlocs =
                    this->find_events_counted(tab, events, eventtimes, nfailed_event_refinements);
                break;
            }
        }
        return std::tuple{xf, eventlocs};
    }

    /// @internal
    /// @brief Dense integrate (no events); returns trajectory state vector.
    DenseRet integrate_dense_core(const ODEState<double> &x0, double tf,
                                  ControllerVariant &controller, int &naccept, int &nreject) const {
        ODEState<double> xf;
        std::vector<EventPack> events;
        std::vector<std::vector<Eigen::Vector2d>> eventtimes;
        bool storestates = true;
        bool storederivs = false;
        bool storemidpoints = false;
        std::vector<ODEState<double>> xs;
        std::vector<ODEDeriv<double>> d_xs;
        xf = this->integrate_impl(x0, tf, events, eventtimes, storestates, storederivs,
                                  storemidpoints, xs, d_xs, controller, naccept, nreject);
        return xs;
    }

    /// @internal
    /// @brief Dense integrate with events, forwarding nfailed = 0.
    DenseEventRet integrate_dense_core(const ODEState<double> &x0, double tf,
                                       const std::vector<EventPack> &events, bool alloutput,
                                       ControllerVariant &controller, int &naccept,
                                       int &nreject) const {
        int nfailed = 0;
        return this->integrate_dense_core(x0, tf, events, alloutput, controller, naccept, nreject,
                                          nfailed);
    }

    /// @internal
    /// @brief Dense integrate with events; builds interpolation table and refines crossings.
    DenseEventRet integrate_dense_core(const ODEState<double> &x0, double tf,
                                       const std::vector<EventPack> &events, bool alloutput,
                                       ControllerVariant &controller, int &naccept, int &nreject,
                                       int &nfailed_event_refinements) const {
        nfailed_event_refinements = 0;
        ODEState<double> xf;
        std::vector<std::vector<Eigen::Vector2d>> eventtimes;
        bool storestates = true;
        bool storederivs = true;
        bool storemidpoints = true;
        std::vector<ODEState<double>> xs;
        std::vector<ODEDeriv<double>> d_xs;
        xf = this->integrate_impl(x0, tf, events, eventtimes, storestates, storederivs,
                                  storemidpoints, xs, d_xs, controller, naccept, nreject);
        EventLocsType eventlocs(events.size());
        for (const auto &etimes : eventtimes) {
            if (etimes.size() > 0) {
                auto tab = this->make_table(xs, d_xs, false);
                eventlocs =
                    this->find_events_counted(tab, events, eventtimes, nfailed_event_refinements);
                break;
            }
        }
        if (alloutput)
            return std::tuple{xs, eventlocs};
        else
            return std::tuple{midpoints_removed(xs), eventlocs};
    }

    /// @internal
    /// @brief Dense integrate with events and n interpolation points, forwarding nfailed = 0.
    DenseEventRet integrate_dense_core(const ODEState<double> &x0, double tf, int n,
                                       const std::vector<EventPack> &events,
                                       ControllerVariant &controller, int &naccept,
                                       int &nreject) const {
        int nfailed = 0;
        return this->integrate_dense_core(x0, tf, n, events, controller, naccept, nreject, nfailed);
    }

    /// @internal
    /// @brief Dense integrate with events; interpolates to n evenly-spaced output states.
    DenseEventRet integrate_dense_core(const ODEState<double> &x0, double tf, int n,
                                       const std::vector<EventPack> &events,
                                       ControllerVariant &controller, int &naccept, int &nreject,
                                       int &nfailed_event_refinements) const {
        nfailed_event_refinements = 0;
        ODEState<double> xf;
        std::vector<std::vector<Eigen::Vector2d>> eventtimes;
        bool storestates = true;
        bool storederivs = true;
        bool storemidpoints = true;
        std::vector<ODEState<double>> xs;
        std::vector<ODEDeriv<double>> d_xs;
        xf = this->integrate_impl(x0, tf, events, eventtimes, storestates, storederivs,
                                  storemidpoints, xs, d_xs, controller, naccept, nreject);
        auto tab = this->make_table(xs, d_xs, true);
        EventLocsType eventlocs =
            this->find_events_counted(tab, events, eventtimes, nfailed_event_refinements);
        Eigen::VectorXd ts;
        ts.setLinSpaced(n, xs[0][this->ode_.t_var()], xs.back()[this->ode_.t_var()]);
        std::vector<ODEState<double>> x_interp(n);
        for (int i = 0; i < n; i++) {
            x_interp[i].resize(this->ode_.input_rows());
            tab->interpolate_ref(ts[i], x_interp[i]);
        }
        return std::tuple{x_interp, eventlocs};
    }

    /// @internal
    /// @brief Dense integrate (no events); interpolates to n evenly-spaced output states.
    DenseRet integrate_dense_core(const ODEState<double> &x0, double tf, int n,
                                  ControllerVariant &controller, int &naccept, int &nreject) const {
        ODEState<double> xf;
        std::vector<std::vector<Eigen::Vector2d>> eventtimes;
        bool storestates = true;
        bool storederivs = true;
        bool storemidpoints = true;
        std::vector<ODEState<double>> xs;
        std::vector<ODEDeriv<double>> d_xs;
        std::vector<EventPack> events;
        xf = this->integrate_impl(x0, tf, events, eventtimes, storestates, storederivs,
                                  storemidpoints, xs, d_xs, controller, naccept, nreject);
        auto tab = this->make_table(xs, d_xs, true);
        Eigen::VectorXd ts;
        ts.setLinSpaced(n, xs[0][this->ode_.t_var()], xs.back()[this->ode_.t_var()]);
        std::vector<ODEState<double>> x_interp(n);
        for (int i = 0; i < n; i++) {
            x_interp[i].resize(this->ode_.input_rows());
            tab->interpolate_ref(ts[i], x_interp[i]);
        }
        return x_interp;
    }

    /// @internal
    /// @brief STM integrate (no events); computes final state and state transition matrix.
    STMRet integrate_stm_core(const ODEState<double> &x0, double tf, ControllerVariant &controller,
                              int &naccept, int &nreject) const {
        auto xs = this->integrate_dense_core(x0, tf, controller, naccept, nreject);
        Jacobian<double> jx = this->calculate_jacobian(xs);
        return std::tuple{xs.back(), jx};
    }

    /// @internal
    /// @brief STM integrate with events; computes final state, STM, and refined event locs.
    STMEventRet integrate_stm_core(const ODEState<double> &x0, double tf,
                                   const std::vector<EventPack> &events,
                                   ControllerVariant &controller, int &naccept, int &nreject,
                                   int &nfailed_event_refinements) const {
        auto [xs, eventlocs] = this->integrate_dense_core(
            x0, tf, events, false, controller, naccept, nreject, nfailed_event_refinements);
        Jacobian<double> jx = this->calculate_jacobian(xs);
        return std::tuple{xs.back(), jx, eventlocs};
    }
    /// @}

  public:
    /// Refine bracketed event crossings in `eventtimes` against an
    /// interpolation table. Returns a vector aligned 1:1 with `eventtimes`:
    /// each entry holds the refined ODEState, or std::nullopt when neither
    /// the fast bisect+Newton pass nor the wider-bracket retry resolves the
    /// crossing. `n_failed_event_refinements` increments once per nullopt.
    /// Does NOT touch `n_failed_event_refinements_` on the integrator — pair
    /// with `EventCounterWriteback` (or use the sibling `find_events()`
    /// shorthand) when member-state publication into get_failed_event_count()
    /// is required.
    EventLocsType find_events_counted(std::shared_ptr<LGLInterpTable> tab,
                                      const std::vector<EventPack> &events,
                                      const std::vector<std::vector<Eigen::Vector2d>> &eventtimes,
                                      int &n_failed_event_refinements) const {
        n_failed_event_refinements = 0;
        return EventHandler::refine_events<ODEState<double>>(
            tab, events, eventtimes, this->ode_.input_rows(), this->max_event_iters_,
            this->event_residual_tol_, this->event_abscissa_tol_, n_failed_event_refinements);
    }

    /// Refine bracketed event crossings and publish the failure count to
    /// get_failed_event_count(). Parallel event paths use find_events_counted()
    /// with per-worker counters instead of this shared-member wrapper.
    EventLocsType find_events(std::shared_ptr<LGLInterpTable> tab,
                              const std::vector<EventPack> &events,
                              const std::vector<std::vector<Eigen::Vector2d>> &eventtimes) const {
        int nfailed = 0;
        EventCounterWriteback _writeback{*this, nfailed};
        return this->find_events_counted(tab, events, eventtimes, nfailed);
    }

    /// @internal
    /// @brief Build an LGLInterpTable from a dense state sequence for use with
    /// find_events without re-running a dense integrate.
    std::shared_ptr<LGLInterpTable> make_table(const std::vector<ODEState<double>> &xs,
                                               bool fifthorder) const {
        GenericFunction<-1, -1> odetemp;
        if constexpr (DODE::IsGenericODE) {
            odetemp = this->ode_.func_;
        } else {
            odetemp = this->ode_;
        }
        TranscriptionModes m = fifthorder ? TranscriptionModes::LGL5 : TranscriptionModes::LGL3;
        std::shared_ptr<LGLInterpTable> tab = std::make_shared<LGLInterpTable>(
            odetemp, this->ode_.x_vars(), this->ode_.u_vars() + this->ode_.p_vars(), m);

        // load_exact_data requires vector<Eigen::VectorXd>. When ODEState<double>
        // already IS Eigen::VectorXd (dynamic-size DODE), xs can be passed
        // directly -- the intermediate xs_in was a pure deep copy of an
        // already-compatible trajectory (INTEGRATORS §2.6). Fixed-size DODEs
        // still need the genuine per-element type conversion.
        if constexpr (std::is_same_v<ODEState<double>, Eigen::VectorXd>) {
            tab->load_exact_data(xs);
        } else {
            std::vector<Eigen::VectorXd> xs_in;
            xs_in.reserve(xs.size());
            for (auto &X : xs) {
                xs_in.push_back(X);
            }
            tab->load_exact_data(xs_in);
        }

        return tab;
    }

    /// @internal
    /// @brief Builds an LGLInterpTable from a state+derivative sequence for event refinement.
    std::shared_ptr<LGLInterpTable> make_table(const std::vector<ODEState<double>> &xs,
                                               const std::vector<ODEDeriv<double>> &d_xs,
                                               bool fifthorder) const {

        GenericFunction<-1, -1> odetemp;
        if constexpr (DODE::IsGenericODE) {
            odetemp = this->ode_.func_;
        } else {
            odetemp = this->ode_;
        }
        TranscriptionModes m = fifthorder ? TranscriptionModes::LGL5 : TranscriptionModes::LGL3;
        std::shared_ptr<LGLInterpTable> tab = std::make_shared<LGLInterpTable>(
            odetemp, this->ode_.x_vars(), this->ode_.u_vars() + this->ode_.p_vars(), m);

        tab->load_exact_data(xs, d_xs);

        return tab;
    }

  protected:
    /// @internal
    /// @brief Returns `xs` with every other element dropped (removes stored midpoints).
    std::vector<ODEState<double>> midpoints_removed(const std::vector<ODEState<double>> &xs) const {
        std::vector<ODEState<double>> x_new;
        x_new.reserve((xs.size() + 1) / 2);
        for (std::size_t i = 0; i < xs.size(); i += 2) {
            x_new.push_back(xs[i]);
        }
        return x_new;
    }

    /// @internal
    /// @brief Batch state-transition-matrix computation via STMDriver.
    std::vector<Jacobian<double>>
    calculate_jacobians(const std::vector<std::vector<ODEState<double>>> &xs_s) const {
        auto tmp = STMDriver::calculate_jacobians(this->stepper_, this->ode_, xs_s,
                                                  this->input_rows(), this->output_rows());
        std::vector<Jacobian<double>> out(tmp.size());
        for (std::size_t i = 0; i < tmp.size(); ++i)
            out[i] = tmp[i];
        return out;
    }

    /// @internal
    /// @brief Single-trajectory state-transition-matrix computation via STMDriver.
    Jacobian<double> calculate_jacobian(const std::vector<ODEState<double>> &xs) const {
        Jacobian<double> out;
        out = STMDriver::calculate_jacobian(this->stepper_, this->ode_, xs, this->input_rows(),
                                            this->output_rows(), this->enable_vectorization_);
        return out;
    }

    /// @internal
    /// @brief Single-trajectory STM + adjoint-Hessian computation via STMDriver.
    std::tuple<Jacobian<double>, Hessian<double>>
    calculate_jacobian_hessian(const std::vector<ODEState<double>> &xs,
                               const ODEState<double> &lf) const {
        if (xs.size() < 2) {
            throw std::invalid_argument(
                "calculate_jacobian_hessian requires at least 2 states (start + end of one "
                "integrator step); got xs.size() == " +
                std::to_string(xs.size()) + ".");
        }
        auto [jx_dyn, hx_dyn] = STMDriver::calculate_jacobian_hessian(
            this->stepper_, this->ode_, xs, lf, this->input_rows(), this->output_rows());
        Jacobian<double> jx;
        Hessian<double> hx;
        jx = jx_dyn;
        hx = hx_dyn;
        return {jx, hx};
    }

    /// @internal
    /// @brief Batch STM + adjoint-Hessian computation via STMDriver.
    std::tuple<std::vector<Jacobian<double>>, std::vector<Hessian<double>>>
    calculate_jacobians_hessians(const std::vector<std::vector<ODEState<double>>> &xs_s,
                                 const std::vector<ODEState<double>> &lf_s) const {
        auto [jxs_dyn, hxs_dyn] = STMDriver::calculate_jacobians_hessians(
            this->stepper_, this->ode_, xs_s, lf_s, this->input_rows(), this->output_rows());
        std::vector<Jacobian<double>> jxs(jxs_dyn.size());
        std::vector<Hessian<double>> hxs(hxs_dyn.size());
        for (std::size_t i = 0; i < jxs_dyn.size(); ++i) {
            jxs[i] = jxs_dyn[i];
            hxs[i] = hxs_dyn[i];
        }
        return {jxs, hxs};
    }

  public:
    ////////////////////////////////////////////////////////////////////////////////////

    /// @brief Integrate a single trajectory from x0 to tf; returns final ODE state.
    IntegRet integrate(const ODEState<double> &x0, double tf) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        CounterWriteback _writeback{*this, na, nr};
        return this->integrate_core(x0, tf, ctrl, na, nr);
    }

    /// @brief Integrate a batch of trajectories; returns vector of final states.
    std::vector<ODEState<double>> integrate(const std::vector<ODEState<double>> &x0s,
                                            const Eigen::VectorXd &tfs) const {
        this->check_state_rows(x0s, "integrate");
        // Validate size agreement first, so an empty x0s paired with a
        // non-empty tfs still throws rather than being masked by the empty
        // short-circuit below.
        if (static_cast<Eigen::Index>(x0s.size()) != tfs.size()) {
            throw std::invalid_argument(
                "Integrator::integrate: x0s and tfs must have the same size; got " +
                std::to_string(x0s.size()) + " states and " + std::to_string(tfs.size()) +
                " final times.");
        }
        // Empty-batch input is a no-op. Without this short-circuit the
        // vectorized branch routes to ParallelDriver, which rejects empty
        // input — making the API behavior depend on vectorize_batch_calls_.
        if (x0s.empty()) {
            return {};
        }
        const int n = static_cast<int>(x0s.size());
        std::vector<ControllerVariant> ctrls = this->make_worker_controllers(n);
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};

        if (!vectorize_batch_calls_) {
            std::vector<ODEState<double>> xfs(n);
            for (int i = 0; i < n; i++) {
                xfs[i] = name_unevaluable_trajectory(i, [&] {
                    return this->integrate_core(x0s[i], tfs[i], ctrls[i], nacc[i], nrej[i]);
                });
            }
            return xfs;
        }
        std::vector<EventPack> events;
        std::vector<std::vector<std::vector<Eigen::Vector2d>>> eventtimes;
        bool storestates = false;
        bool storederivs = false;
        bool storemidpoints = false;
        std::vector<std::vector<ODEState<double>>> xs;
        std::vector<std::vector<ODEDeriv<double>>> d_xs;
        return integrate_impl_vectorized(x0s, tfs, events, eventtimes, storestates, storederivs,
                                         storemidpoints, xs, d_xs, ctrls, nacc, nrej);
    }

    /// @brief Integrate a batch of trajectories with state transition matrices.
    std::vector<STMRet> integrate_stm(const std::vector<ODEState<double>> &x0s,
                                      const Eigen::VectorXd &tfs) const {
        this->check_state_rows(x0s, "integrate_stm");
        if (static_cast<Eigen::Index>(x0s.size()) != tfs.size()) {
            throw std::invalid_argument(
                "Integrator::integrate_stm: x0s and tfs must have the same size; got " +
                std::to_string(x0s.size()) + " states and " + std::to_string(tfs.size()) +
                " final times.");
        }
        if (x0s.empty()) {
            return {};
        }
        const int n = static_cast<int>(x0s.size());
        std::vector<ControllerVariant> ctrls = this->make_worker_controllers(n);
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};

        std::vector<STMRet> rets(n);
        if (!vectorize_batch_calls_) {
            for (int i = 0; i < n; i++) {
                rets[i] = name_unevaluable_trajectory(i, [&] {
                    return this->integrate_stm_core(x0s[i], tfs[i], ctrls[i], nacc[i], nrej[i]);
                });
            }
        } else {
            std::vector<EventPack> events;
            std::vector<std::vector<std::vector<Eigen::Vector2d>>> eventtimes;
            bool storestates = true;
            bool storederivs = false;
            bool storemidpoints = false;
            std::vector<std::vector<ODEState<double>>> xs(n);
            std::vector<std::vector<ODEDeriv<double>>> d_xs(n);

            auto x_finals =
                integrate_impl_vectorized(x0s, tfs, events, eventtimes, storestates, storederivs,
                                          storemidpoints, xs, d_xs, ctrls, nacc, nrej);

            auto jacs = this->calculate_jacobians(xs);
            for (int i = 0; i < n; i++) {
                rets[i] = std::tuple{x_finals[i], jacs[i]};
            }
        }
        return rets;
    }

    /// @brief Integrate batch with Jacobian and Hessian (adjoint-vector product lfs).
    std::vector<std::tuple<ODEState<double>, Jacobian<double>, Hessian<double>>>
    integrate_stm2(const std::vector<ODEState<double>> &x0s, const Eigen::VectorXd &tfs,
                   const std::vector<ODEState<double>> &lfs) const {
        this->check_state_rows(x0s, "integrate_stm2");
        this->check_state_rows(lfs, "integrate_stm2");
        if (static_cast<Eigen::Index>(x0s.size()) != tfs.size()) {
            throw std::invalid_argument(
                "Integrator::integrate_stm2: x0s and tfs must have the same size; got " +
                std::to_string(x0s.size()) + " states and " + std::to_string(tfs.size()) +
                " final times.");
        }
        if (x0s.size() != lfs.size()) {
            throw std::invalid_argument(
                "Integrator::integrate_stm2: x0s and lfs must have the same size; got " +
                std::to_string(x0s.size()) + " states and " + std::to_string(lfs.size()) +
                " adjoint seeds.");
        }
        if (x0s.empty()) {
            return {};
        }
        const int n = static_cast<int>(x0s.size());
        std::vector<ControllerVariant> ctrls = this->make_worker_controllers(n);
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};

        std::vector<std::tuple<ODEState<double>, Jacobian<double>, Hessian<double>>> rets(n);
        if (!vectorize_batch_calls_) {
            for (int i = 0; i < n; i++) {
                rets[i] = name_unevaluable_trajectory(i, [&] {
                    auto xs =
                        this->integrate_dense_core(x0s[i], tfs[i], ctrls[i], nacc[i], nrej[i]);
                    auto [J, H] = this->calculate_jacobian_hessian(xs, lfs[i]);
                    return std::tuple<ODEState<double>, Jacobian<double>, Hessian<double>>{
                        xs.back(), J, H};
                });
            }
        } else {
            std::vector<EventPack> events;
            std::vector<std::vector<std::vector<Eigen::Vector2d>>> eventtimes;
            bool storestates = true;
            bool storederivs = false;
            bool storemidpoints = false;
            std::vector<std::vector<ODEState<double>>> xs(n);
            std::vector<std::vector<ODEDeriv<double>>> d_xs(n);

            auto x_finals =
                integrate_impl_vectorized(x0s, tfs, events, eventtimes, storestates, storederivs,
                                          storemidpoints, xs, d_xs, ctrls, nacc, nrej);

            auto [js, hs_out] = this->calculate_jacobians_hessians(xs, lfs);
            for (int i = 0; i < n; i++) {
                rets[i] = std::tuple{x_finals[i], js[i], hs_out[i]};
            }
        }
        return rets;
    }

    /// @brief Integrate a single trajectory with event detection; returns (final state, event
    /// locs).
    IntegEventRet integrate(const ODEState<double> &x0, double tf,
                            const std::vector<EventPack> &events) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        int nf = 0;
        CounterWriteback _writeback{*this, na, nr};
        EventCounterWriteback _event_writeback{*this, nf};
        return this->integrate_core(x0, tf, events, ctrl, na, nr, nf);
    }

    /// @internal
    /// @brief Generic parallel integrate dispatcher; drives thread pool over integrate
    /// overloads.
    template <class... Args>
    auto integrate_parallel_impl(const std::vector<ODEState<double>> &x0s,
                                 const Eigen::VectorXd &tfs, int n_parts,
                                 std::vector<int> &nacc_out, std::vector<int> &nrej_out,
                                 Args &&...args)
        -> std::vector<decltype(Integrator::integrate(x0s[0], tfs[0], args...))> {

        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }

        using SingleRetType = decltype(Integrator::integrate(x0s[0], tfs[0], args...));
        using RetType = std::vector<SingleRetType>;

        int n = x0s.size();
        RetType results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                results[i] = decorate_trajectory(
                    i, [&] { return this->integrate_core(x0s[i], tfs[i], args..., ctrl, na, nr); });
                nacc_out[i] = na;
                nrej_out[i] = nr;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// @internal
    /// @brief Parallel STM integrate with events; dispatches integrate_stm_core per trajectory.
    std::vector<STMEventRet> integrate_stm_parallel_events_impl(
        const std::vector<ODEState<double>> &x0s, const Eigen::VectorXd &tfs, int n_parts,
        std::vector<int> &nacc_out, std::vector<int> &nrej_out, std::vector<int> &nfailed_out,
        const std::vector<EventPack> &events) {
        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }

        int n = x0s.size();
        std::vector<STMEventRet> results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0, nf = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                nf = 0;
                results[i] = decorate_trajectory(i, [&] {
                    return this->integrate_stm_core(x0s[i], tfs[i], events, ctrl, na, nr, nf);
                });
                nacc_out[i] = na;
                nrej_out[i] = nr;
                nfailed_out[i] = nf;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// @internal
    /// @brief Parallel dense integrate with per-trajectory state counts and events.
    std::vector<DenseEventRet> integrate_dense_parallel_events_impl_n(
        const std::vector<ODEState<double>> &x0s, const Eigen::VectorXd &tfs,
        const std::vector<int> &ns, int n_parts, std::vector<int> &nacc_out,
        std::vector<int> &nrej_out, std::vector<int> &nfailed_out,
        const std::vector<EventPack> &events) {
        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }
        if (x0s.size() != ns.size()) {
            throw std::invalid_argument(
                "List of initial states and state numbers must be the same size");
        }

        int n = x0s.size();
        std::vector<DenseEventRet> results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0, nf = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                nf = 0;
                results[i] = decorate_trajectory(i, [&] {
                    return this->integrate_dense_core(x0s[i], tfs[i], ns[i], events, ctrl, na, nr,
                                                      nf);
                });
                nacc_out[i] = na;
                nrej_out[i] = nr;
                nfailed_out[i] = nf;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// @internal
    /// @brief Parallel dense integrate with events; drives integrate_dense_core per trajectory.
    std::vector<DenseEventRet> integrate_dense_parallel_events_impl(
        const std::vector<ODEState<double>> &x0s, const Eigen::VectorXd &tfs, int n_parts,
        std::vector<int> &nacc_out, std::vector<int> &nrej_out, std::vector<int> &nfailed_out,
        const std::vector<EventPack> &events, bool alloutput) {
        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }

        int n = x0s.size();
        std::vector<DenseEventRet> results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0, nf = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                nf = 0;
                results[i] = decorate_trajectory(i, [&] {
                    return this->integrate_dense_core(x0s[i], tfs[i], events, alloutput, ctrl, na,
                                                      nr, nf);
                });
                nacc_out[i] = na;
                nrej_out[i] = nr;
                nfailed_out[i] = nf;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// @internal
    /// @brief Parallel integrate with events; dispatches integrate_core per trajectory.
    std::vector<IntegEventRet> integrate_parallel_events_impl(
        const std::vector<ODEState<double>> &x0s, const Eigen::VectorXd &tfs, int n_parts,
        std::vector<int> &nacc_out, std::vector<int> &nrej_out, std::vector<int> &nfailed_out,
        const std::vector<EventPack> &events) {
        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }

        int n = x0s.size();
        std::vector<IntegEventRet> results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0, nf = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                nf = 0;
                results[i] = decorate_trajectory(i, [&] {
                    return this->integrate_core(x0s[i], tfs[i], events, ctrl, na, nr, nf);
                });
                nacc_out[i] = na;
                nrej_out[i] = nr;
                nfailed_out[i] = nf;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// Parallel batch integrate. Accept/reject counters are summed across
    /// lanes into `get_naccept()` / `get_nreject()` on scope exit via
    /// BatchCounterWriteback (RAII-safe on unwind).
    ///
    /// @note The parallel dispatch calls the user ODE / control / event
    ///       functions concurrently across worker threads. Those callables must
    ///       be reentrant (thread-safe); there is no thread_safe() gating. Run a
    ///       non-reentrant user function through the serial integrate/
    ///       integrate_stm batch entry points instead (INTEGRATORS_REVIEW §3.5).
    std::vector<IntegRet> integrate_parallel(const std::vector<ODEState<double>> &x0s,
                                             const Eigen::VectorXd &tfs, int n_parts) {
        this->check_state_rows(x0s, "integrate_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        return this->integrate_parallel_impl(x0s, tfs, n_parts, nacc, nrej);
    }
    /// Parallel batch integrate with events. @see integrate_parallel.
    std::vector<IntegEventRet> integrate_parallel(const std::vector<ODEState<double>> &x0s,
                                                  const Eigen::VectorXd &tfs,
                                                  const std::vector<EventPack> &events,
                                                  int n_parts) {
        this->check_state_rows(x0s, "integrate_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        std::vector<int> nfailed(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        BatchEventCounterWriteback _event_writeback{*this, nfailed};
        return this->integrate_parallel_events_impl(x0s, tfs, n_parts, nacc, nrej, nfailed, events);
    }
    /////////////////////////////////////////////////////////////////////////////////////

    /// @brief Dense integrate; returns trajectory states at all adaptive-step points.
    DenseRet integrate_dense(const ODEState<double> &x0, double tf) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        CounterWriteback _writeback{*this, na, nr};
        return this->integrate_dense_core(x0, tf, ctrl, na, nr);
    }

    /// @brief Dense integrate with events; alloutput=true returns all adaptive-step states.
    DenseEventRet integrate_dense(const ODEState<double> &x0, double tf,
                                  const std::vector<EventPack> &events, bool alloutput) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        int nf = 0;
        CounterWriteback _writeback{*this, na, nr};
        EventCounterWriteback _event_writeback{*this, nf};
        return this->integrate_dense_core(x0, tf, events, alloutput, ctrl, na, nr, nf);
    }

    /// @brief Dense integrate with events; interpolates to n evenly-spaced output states.
    DenseEventRet integrate_dense(const ODEState<double> &x0, double tf, int n,
                                  const std::vector<EventPack> &events) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        int nf = 0;
        CounterWriteback _writeback{*this, na, nr};
        EventCounterWriteback _event_writeback{*this, nf};
        return this->integrate_dense_core(x0, tf, n, events, ctrl, na, nr, nf);
    }

    /// @brief Dense integrate (no events); interpolates to n evenly-spaced output states.
    DenseRet integrate_dense(const ODEState<double> &x0, double tf, int n) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        CounterWriteback _writeback{*this, na, nr};
        return this->integrate_dense_core(x0, tf, n, ctrl, na, nr);
    }

    /// @brief Dense integrate with exit predicate; stops early when exitfun returns true.
    DenseRet integrate_dense(const ODEState<double> &x0, double tf, int num_states,
                             std::function<bool(ConstEigenRef<Eigen::VectorXd>)> exitfun) const {
        if (x0.size() != this->ode_.input_rows()) {
            throw std::invalid_argument("Integrator: incorrectly sized input state.");
        }
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        CounterWriteback _writeback{*this, na, nr};

        VectorX<double> ts = VectorX<double>::LinSpaced(num_states, x0[this->ode_.t_var()], tf);
        std::vector<ODEState<double>> xout;
        xout.reserve(num_states);
        xout.push_back(x0);
        for (int i = 1; i < num_states; i++) {
            xout.push_back(this->integrate_core(xout[i - 1], ts[i], ctrl, na, nr));
            if (exitfun(xout.back()))
                break;
        }
        return xout;
    }

    /// @internal
    /// @brief Generic parallel dense integrate dispatcher; drives thread pool over
    /// integrate_dense.
    template <class... Args>
    auto integrate_dense_parallel_impl(const std::vector<ODEState<double>> &x0s,
                                       const Eigen::VectorXd &tfs, int n_parts,
                                       std::vector<int> &nacc_out, std::vector<int> &nrej_out,
                                       Args &&...args)
        -> std::vector<decltype(Integrator::integrate_dense(x0s[0], tfs[0], args...))> {

        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }

        using SingleRetType = decltype(Integrator::integrate_dense(x0s[0], tfs[0], args...));
        using RetType = std::vector<SingleRetType>;

        int n = x0s.size();
        RetType results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                results[i] = decorate_trajectory(i, [&] {
                    return this->integrate_dense_core(x0s[i], tfs[i], args..., ctrl, na, nr);
                });
                nacc_out[i] = na;
                nrej_out[i] = nr;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// Parallel batch dense integrate. @see integrate_parallel for counters.
    std::vector<DenseRet> integrate_dense_parallel(const std::vector<ODEState<double>> &x0s,
                                                   const Eigen::VectorXd &tfs, int n_parts) {
        this->check_state_rows(x0s, "integrate_dense_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        return this->integrate_dense_parallel_impl(x0s, tfs, n_parts, nacc, nrej);
    }
    /// Parallel batch dense integrate with events. @see integrate_parallel.
    std::vector<DenseEventRet> integrate_dense_parallel(const std::vector<ODEState<double>> &x0s,
                                                        const Eigen::VectorXd &tfs,
                                                        const std::vector<EventPack> &events,
                                                        int n_parts) {
        this->check_state_rows(x0s, "integrate_dense_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        std::vector<int> nfailed(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        BatchEventCounterWriteback _event_writeback{*this, nfailed};
        return this->integrate_dense_parallel_events_impl(x0s, tfs, n_parts, nacc, nrej, nfailed,
                                                          events, false);
    }
    /////////////////////////////////////////////////////////////////////////////////////

    /// @internal
    /// @brief Parallel dense integrate dispatcher with per-trajectory state count argument.
    template <class... Args>
    auto integrate_dense_parallel_impl_n(const std::vector<ODEState<double>> &x0s,
                                         const Eigen::VectorXd &tfs, const std::vector<int> &ns,
                                         int n_parts, std::vector<int> &nacc_out,
                                         std::vector<int> &nrej_out, Args &&...args)
        -> std::vector<decltype(Integrator::integrate_dense(x0s[0], tfs[0], ns[0], args...))> {

        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }
        if (x0s.size() != ns.size()) {
            throw std::invalid_argument(
                "List of initial states and state numbers must be the same size");
        }

        using SingleRetType = decltype(Integrator::integrate_dense(x0s[0], tfs[0], ns[0], args...));
        using RetType = std::vector<SingleRetType>;

        int n = x0s.size();
        RetType results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                results[i] = decorate_trajectory(i, [&] {
                    return this->integrate_dense_core(x0s[i], tfs[i], ns[i], args..., ctrl, na, nr);
                });
                nacc_out[i] = na;
                nrej_out[i] = nr;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// Parallel batch dense integrate with per-trajectory state counts.
    /// @see integrate_parallel for counters.
    std::vector<DenseEventRet> integrate_dense_parallel(const std::vector<ODEState<double>> &x0s,
                                                        const Eigen::VectorXd &tfs,
                                                        const std::vector<int> &ns,
                                                        const std::vector<EventPack> &events,
                                                        int n_parts) {
        this->check_state_rows(x0s, "integrate_dense_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        std::vector<int> nfailed(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        BatchEventCounterWriteback _event_writeback{*this, nfailed};
        return this->integrate_dense_parallel_events_impl_n(x0s, tfs, ns, n_parts, nacc, nrej,
                                                            nfailed, events);
    }
    /// Parallel batch dense integrate with per-trajectory state counts (no events).
    std::vector<DenseRet> integrate_dense_parallel(const std::vector<ODEState<double>> &x0s,
                                                   const Eigen::VectorXd &tfs,
                                                   const std::vector<int> &ns, int n_parts) {
        this->check_state_rows(x0s, "integrate_dense_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        return this->integrate_dense_parallel_impl_n(x0s, tfs, ns, n_parts, nacc, nrej);
    }
    /////////////////////////////////////////////////////////////////////////////////////

    /// @brief Integrate a single trajectory and compute the state transition matrix.
    STMRet integrate_stm(const ODEState<double> &x0, double tf) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        CounterWriteback _writeback{*this, na, nr};
        return this->integrate_stm_core(x0, tf, ctrl, na, nr);
    }
    /// @brief Integrate a single trajectory with events and compute the state transition matrix.
    STMEventRet integrate_stm(const ODEState<double> &x0, double tf,
                              const std::vector<EventPack> &events) const {
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        int nf = 0;
        CounterWriteback _writeback{*this, na, nr};
        EventCounterWriteback _event_writeback{*this, nf};
        return this->integrate_stm_core(x0, tf, events, ctrl, na, nr, nf);
    }

    /// @internal
    /// @brief Parallel STM integrate dispatcher; drives integrate_stm_core per trajectory.
    std::vector<STMRet> integrate_stm_parallel_impl(const std::vector<ODEState<double>> &x0s,
                                                    const Eigen::VectorXd &tfs, int n_parts,
                                                    std::vector<int> &nacc_out,
                                                    std::vector<int> &nrej_out) {
        if (x0s.size() != tfs.size()) {
            throw std::invalid_argument(
                "List of initial states and final times must be the same size");
        }

        int n = x0s.size();
        std::vector<STMRet> results(n);

        auto job = [&](int start, int stop) {
            ControllerVariant ctrl;
            int na = 0, nr = 0;
            for (int i = start; i < stop; i++) {
                ctrl = this->make_worker_controller();
                na = 0;
                nr = 0;
                results[i] = decorate_trajectory(
                    i, [&] { return this->integrate_stm_core(x0s[i], tfs[i], ctrl, na, nr); });
                nacc_out[i] = na;
                nrej_out[i] = nr;
            }
        };

        tycho::utils::parallel_blocks(n, job, n_parts);
        return results;
    }

    /// Parallel batch STM integrate. @see integrate_parallel for the
    /// `get_naccept()` / `get_nreject()` contract.
    std::vector<STMRet> integrate_stm_parallel(const std::vector<ODEState<double>> &x0s,
                                               const Eigen::VectorXd &tfs, int n_parts) {
        this->check_state_rows(x0s, "integrate_stm_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        return this->integrate_stm_parallel_impl(x0s, tfs, n_parts, nacc, nrej);
    }
    /// Parallel batch STM integrate with events. Same `get_naccept()` /
    /// `get_nreject()` contract as the no-events overload.
    std::vector<STMEventRet> integrate_stm_parallel(const std::vector<ODEState<double>> &x0s,
                                                    const Eigen::VectorXd &tfs,
                                                    const std::vector<EventPack> &events,
                                                    int n_parts) {
        this->check_state_rows(x0s, "integrate_stm_parallel");
        const int n = static_cast<int>(x0s.size());
        std::vector<int> nacc(n, 0), nrej(n, 0);
        std::vector<int> nfailed(n, 0);
        BatchCounterWriteback _writeback{*this, nacc, nrej};
        BatchEventCounterWriteback _event_writeback{*this, nfailed};
        return this->integrate_stm_parallel_events_impl(x0s, tfs, n_parts, nacc, nrej, nfailed,
                                                        events);
    }

    /// Segmented parallel STM over a single trajectory.
    /// Threadpool branch: `get_naccept()` / `get_nreject()` reflect main-thread
    /// propagation only (the n_parts-1 segments the main thread runs while
    /// dispatching workers); per-worker counters are deliberately not
    /// aggregated to avoid cross-thread member writes. The main-thread
    /// total is published via RAII so it is current after both success
    /// and exception unwind. For exact per-segment counts run sequentially
    /// via `integrate_stm`. Non-threadpool fallback runs single-threaded
    /// and accumulates the full segmented total into the members.
    ///
    /// Called from a pool worker (a Jet generator function, for example), the
    /// segments also run in the non-threadpool fallback, on that worker. A
    /// worker that waits on queued work can block the only thread able to run
    /// it, since an idle worker does not necessarily see work queued elsewhere,
    /// so even a single such call could hang. The returned state and STM are
    /// the same either way.
    STMRet integrate_stm_parallel(const ODEState<double> &x0, double tf, int n_parts) {
        if (x0.size() != this->ode_.input_rows()) {
            throw std::invalid_argument("Integrator: incorrectly sized input state.");
        }
        if (n_parts < 1) {
            throw std::invalid_argument(
                "integrate_stm_parallel: n_parts must be >= 1; got " + std::to_string(n_parts) +
                ". n_parts == 0 would return the initial state with an identity STM without "
                "integrating to tf.");
        }
        VectorX<double> ts = VectorX<double>::LinSpaced(n_parts + 1, x0[this->ode_.t_var()], tf);
        std::vector<ODEState<double>> xs(n_parts + 1);
        xs[0] = x0;

        std::vector<std::future<STMRet>> results(n_parts);

        Eigen::MatrixXd jxall(this->input_rows(), this->input_rows());
        jxall.setIdentity();

        // Each stm_op invocation creates its own controller + counter
        // locals, so concurrent worker invocations are race-free.
        auto stm_op = [&](int i) {
            ControllerVariant ctrl = this->make_worker_controller();
            int na = 0, nr = 0;
            auto xi = xs[i];
            auto tf1 = ts[i + 1];
            return this->integrate_stm_core(xi, tf1, ctrl, na, nr);
        };

        if (n_parts > 1 && tycho::utils::use_thread_pool() && !tycho::utils::is_pool_worker()) {
            // Main-thread propagation runs concurrently with workers; keep
            // per-segment state local (no member writes), then publish the
            // accumulated main-thread totals via RAII so unwind paths leave
            // get_naccept/get_nreject current rather than stale.
            ControllerVariant main_ctrl;
            int main_na = 0, main_nr = 0;
            int total_main_na = 0, total_main_nr = 0;
            CounterWriteback _main_writeback{*this, total_main_na, total_main_nr};
            int submitted = 0;
            try {
                for (int i = 0; i < n_parts; i++) {
                    results[i] =
                        tycho::utils::thread_pool().submit_task([&stm_op, i] { return stm_op(i); });
                    submitted = i + 1;
                    if (i < (n_parts - 1)) {
                        main_ctrl = this->make_worker_controller();
                        main_na = 0;
                        main_nr = 0;
                        // Use integrate_dense_core directly instead of
                        // integrate_stm_core: the main thread only needs
                        // xs[i+1] to hand worker (i+1) a bit-identical start
                        // state, and integrate_stm_core is exactly
                        // integrate_dense_core(...).back() plus a
                        // calculate_jacobian(xs) call whose STM is discarded
                        // here (see integrate_stm_core's definition above) --
                        // that discarded Jacobian is the dominant extra cost
                        // (~IR x the propagation cost), so skipping it removes
                        // nearly the entire redundant main-thread STM workload
                        // this loop was paying for. xs[i+1] becomes worker
                        // (i+1)'s starting state; if it diverged from worker
                        // i's xf in FP, the chain-rule product in jxall would
                        // reflect sensitivity at a mismatched linearization
                        // point. integrate_dense_core is the same propagation
                        // call integrate_stm_core makes internally ⇒
                        // bit-identical xs ⇒ exact chaining, without the
                        // discarded Jacobian.
                        auto dense_result = this->integrate_dense_core(
                            xs[i], ts[i + 1], main_ctrl, main_na, main_nr);
                        xs[i + 1] = dense_result.back();
                        total_main_na += main_na;
                        total_main_nr += main_nr;
                    }
                }
            } catch (...) {
                // If integrate() throws mid-loop, drain submitted futures to
                // prevent use-after-free of stack-captured references (&stm_op).
                // Mirror the good-path drain below: aggregate worker failures as
                // secondary context rather than silently dropping them. The
                // main-thread exception is the primary trigger, but a worker may
                // have faulted first with the real root cause (e.g., NaN on a
                // specific lane).
                const std::string primary_msg =
                    tycho::utils::exception_what(std::current_exception());
                bool unevaluable = tycho::utils::is_evaluation_error(std::current_exception());
                std::vector<std::string> extra_msgs;
                for (int j = 0; j < submitted; j++) {
                    try {
                        results[j].get();
                    } catch (...) {
                        extra_msgs.emplace_back(
                            tycho::utils::exception_what(std::current_exception()));
                        unevaluable &= tycho::utils::is_evaluation_error(std::current_exception());
                    }
                }
                if (extra_msgs.empty()) {
                    throw;
                }
                throw_aggregated_segment_failure("main-thread segment failure", "worker failures",
                                                 primary_msg, extra_msgs, unevaluable);
            }
            // If .get() throws, drain remaining futures before rethrowing to
            // prevent use-after-free of stack-captured references (&stm_op, etc.).
            // Collect *all* failure messages so no root cause is lost; if more
            // than one segment failed, rethrow a composite runtime_error rather
            // than dropping secondaries to stderr.
            std::exception_ptr ex;
            std::string primary_msg;
            std::vector<std::string> extra_msgs;
            bool unevaluable = false;
            for (int i = 0; i < n_parts; i++) {
                try {
                    auto [xf, jx] = results[i].get();
                    jxall.topRows(this->output_rows()) = (jx * jxall).eval();
                    if (i == (n_parts - 1))
                        xs[i + 1] = xf;
                } catch (...) {
                    ex = std::current_exception();
                    primary_msg = tycho::utils::exception_what(ex);
                    unevaluable = tycho::utils::is_evaluation_error(ex);
                    for (int j = i + 1; j < n_parts; j++) {
                        try {
                            results[j].get();
                        } catch (...) {
                            extra_msgs.emplace_back(
                                tycho::utils::exception_what(std::current_exception()));
                            unevaluable &=
                                tycho::utils::is_evaluation_error(std::current_exception());
                        }
                    }
                    break;
                }
            }
            if (ex) {
                if (extra_msgs.empty()) {
                    std::rethrow_exception(ex);
                }
                throw_aggregated_segment_failure("primary segment failure", "additional failures",
                                                 primary_msg, extra_msgs, unevaluable);
            }
        } else {
            // Non-threadpool fallback is single-threaded, so it can safely
            // accumulate counters into the members (no cross-thread writes).
            // No second propagation is needed — each segment's `xf` feeds
            // directly into the next segment's start state.
            int total_na = 0, total_nr = 0;
            CounterWriteback _writeback{*this, total_na, total_nr};
            for (int i = 0; i < n_parts; i++) {
                ControllerVariant seg_ctrl = this->make_worker_controller();
                int seg_na = 0, seg_nr = 0;
                auto [xf, jx] =
                    this->integrate_stm_core(xs[i], ts[i + 1], seg_ctrl, seg_na, seg_nr);
                total_na += seg_na;
                total_nr += seg_nr;

                jxall.topRows(this->output_rows()) = (jx * jxall).eval();
                xs[i + 1] = xf;
            }
        }

        STMRet tup_final;
        std::get<0>(tup_final) = xs.back();
        std::get<1>(tup_final) = jxall.topRows(this->output_rows());
        return tup_final;
    }

    /////////////////////////////////////////////////////////////////////////////////////

    /// @internal
    /// @brief VectorFunction primal: maps (x0, tf) to the integrated final state.
    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        typedef typename InType::Scalar Scalar;
        VecRef<OutType> fx = fx_.const_cast_derived();
        tycho::utils::require_finite_input(x, "Integrator");

        ODEState<Scalar> x0 = x.head(this->ode_.input_rows());
        Scalar tf = x[this->ode_.input_rows()];
        // compute_impl must stay const (VectorFunction::compute contract)
        // and is called from differentiation paths; avoid the member
        // writeback by going directly to the thread-safe core with
        // local state.
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        fx = this->integrate_core(x0, tf, ctrl, na, nr);
    }
    /// @internal
    /// @brief VectorFunction Jacobian: final state plus its state-transition matrix.
    template <class InType, class OutType, class JacType>
    inline void compute_jacobian_impl(CVecRef<InType> x, CVecRef<OutType> fx_,
                                      CMatRef<JacType> jx_) const {
        typedef typename InType::Scalar Scalar;
        VecRef<OutType> fx = fx_.const_cast_derived();
        MatRef<JacType> jx = jx_.const_cast_derived();
        tycho::utils::require_finite_input(x, "Integrator");

        ODEState<Scalar> x0 = x.head(this->ode_.input_rows());
        Scalar tf = x[this->ode_.input_rows()];
        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        auto xs = this->integrate_dense_core(x0, tf, ctrl, na, nr);
        fx = xs.back();
        jx = this->calculate_jacobian(xs);
    }
    /// @internal
    /// @brief VectorFunction adjoint path: Jacobian, adjoint gradient, and adjoint Hessian.
    template <class InType, class OutType, class JacType, class AdjGradType, class AdjHessType,
              class AdjVarType>
    inline void compute_jacobian_adjointgradient_adjointhessian_impl(
        CVecRef<InType> x, CVecRef<OutType> fx_, CMatRef<JacType> jx_,
        CVecRef<AdjGradType> adjgrad_, CMatRef<AdjHessType> adjhess_,
        CVecRef<AdjVarType> adjvars) const {
        typedef typename InType::Scalar Scalar;
        VecRef<OutType> fx = fx_.const_cast_derived();
        MatRef<JacType> jx = jx_.const_cast_derived();
        VecRef<AdjGradType> adjgrad = adjgrad_.const_cast_derived();
        MatRef<AdjHessType> adjhess = adjhess_.const_cast_derived();
        tycho::utils::require_finite_input(x, "Integrator");

        ODEState<Scalar> x0 = x.head(this->ode_.input_rows());
        ODEState<Scalar> lf = adjvars;
        Scalar tf = x[this->ode_.input_rows()];

        ControllerVariant ctrl = this->make_worker_controller();
        int na = 0, nr = 0;
        auto xs = this->integrate_dense_core(x0, tf, ctrl, na, nr);
        fx = xs.back();

        std::tuple<Jacobian<double>, Hessian<double>> res =
            this->calculate_jacobian_hessian(xs, lf);

        jx = std::get<0>(res);
        adjhess = std::get<1>(res);
        // adjgrad doesn't appear on the RHS -- no aliasing hazard, pure
        // drop-in .noalias() (INTEGRATORS §2.6).
        adjgrad.noalias() = jx.transpose() * adjvars;
        // jx and adjhess are guarded inside STMDriver via check_stm_finite_or_throw,
        // but adjgrad = jx^T · adjvars can still be non-finite when the caller
        // supplied non-finite adjvars or the product overflowed. Localize that
        // failure here rather than letting it propagate as a silent bad gradient.
        if (!adjgrad.allFinite()) {
            if (!lf.allFinite()) {
                throw hven::EvaluationError(
                    "Non-finite adjoint gradient in "
                    "compute_jacobian_adjointgradient_adjointhessian_impl; "
                    "the multipliers contained NaN/Inf.");
            }
            throw hven::EvaluationError(
                "Non-finite adjoint gradient in "
                "compute_jacobian_adjointgradient_adjointhessian_impl; "
                "the product of the Jacobian and the multipliers is not finite.");
        }
    }

    /////////////////////////////////////////////////////////////////////////////////////
};

} // namespace tycho::integrators
