// =============================================================================
// Tycho — Type-erased ODE defect construction
//
// Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt
// =============================================================================

#include "tycho/detail/optimal_control/phase/phase_defect.h"

#include "tycho/detail/optimal_control/phase/ode.h"
#include "tycho/detail/optimal_control/transcription/blocked_ode_wrapper.h"
#include "tycho/detail/optimal_control/transcription/lgl_defects.h"
#include "tycho/detail/optimal_control/transcription/shooting_defects.h"
#include "tycho/detail/optimal_control/transcription/trapezoidal_defects.h"

#include <stdexcept>
#include <type_traits>

namespace tycho::oc {

using DefectODE = GenericODE<DefectVectorFunction, -1, -1, -1>;

DefectVectorFunction make_defect_function(const DefectVectorFunction &ode, int x_vars, int u_vars,
                                          int p_vars, const PhaseDefectSettings &settings) {
    DefectODE defect_ode(ode, x_vars, u_vars, p_vars);
    const bool blocked =
        settings.block_constant_controls && (defect_ode.u_vars() + defect_ode.p_vars() > 0);

    auto make_lgl = [&](auto cs) -> DefectVectorFunction {
        constexpr int CS = decltype(cs)::value;
        if (blocked) {
            using BlockedODE = Blocked_ODE_Wrapper<DefectODE>;
            BlockedODE wrapped(defect_ode);
            LGLDefects<BlockedODE, CS> defect(wrapped);
            defect.enable_vectorization_ = settings.enable_vectorization;
            return DefectVectorFunction(defect);
        }
        LGLDefects<DefectODE, CS> defect(defect_ode);
        defect.enable_vectorization_ = settings.enable_vectorization;
        return DefectVectorFunction(defect);
    };

    auto make_trapezoidal = [&]() -> DefectVectorFunction {
        if (blocked) {
            using BlockedODE = Blocked_ODE_Wrapper<DefectODE>;
            BlockedODE wrapped(defect_ode);
            TrapezoidalDefects<BlockedODE> defect(wrapped);
            defect.enable_vectorization_ = settings.enable_vectorization;
            defect.enable_hessian_sparsity_ = settings.enable_hessian_sparsity;
            return DefectVectorFunction(defect);
        }
        TrapezoidalDefects<DefectODE> defect(defect_ode);
        defect.enable_vectorization_ = settings.enable_vectorization;
        defect.enable_hessian_sparsity_ = settings.enable_hessian_sparsity;
        return DefectVectorFunction(defect);
    };

    auto make_shooting = [&]() -> DefectVectorFunction {
        using Integ = integrators::Integrator<DefectODE>;
        Integ integrator(defect_ode, settings.integrator.def_step_size);
        integrator.apply_settings(settings.integrator);
        integrator.enable_vectorization_ = settings.enable_vectorization;
        if (settings.old_shooting_defect) {
            ShootingDefect<DefectODE, Integ> defect(defect_ode, integrator);
            defect.enable_hessian_sparsity_ = settings.enable_hessian_sparsity;
            return DefectVectorFunction(defect);
        }
        CentralShootingDefect<DefectODE, Integ> defect(defect_ode, integrator);
        defect.enable_hessian_sparsity_ = settings.enable_hessian_sparsity;
        defect.enable_vectorization_ = settings.enable_vectorization;
        return DefectVectorFunction(defect);
    };

    switch (settings.transcription_mode) {
    case TranscriptionModes::LGL7:
        return make_lgl(std::integral_constant<int, 4>{});
    case TranscriptionModes::LGL5:
        return make_lgl(std::integral_constant<int, 3>{});
    case TranscriptionModes::LGL3:
        return make_lgl(std::integral_constant<int, 2>{});
    case TranscriptionModes::Trapezoidal:
        return make_trapezoidal();
    case TranscriptionModes::CentralShooting:
        return make_shooting();
    default:
        throw std::invalid_argument("Invalid Transcription Method");
    }
}

} // namespace tycho::oc
