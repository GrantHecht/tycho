// =============================================================================
// Tycho — Type-erased ODE defect construction
//
// Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt
// =============================================================================

#pragma once

#include "tycho/detail/integrators/integrator.h"
#include "tycho/detail/optimal_control/core/optimal_control_flags.h"
#include "tycho/detail/vf/type_erasure/generic_function.h"

namespace tycho::oc {

using DefectVectorFunction = vf::GenericFunction<-1, -1>;

/// @brief Settings for building an ODE defect function on a type-erased ODE.
struct PhaseDefectSettings {
    TranscriptionModes transcription_mode =
        TranscriptionModes::LGL3;         ///< Active transcription mode.
    bool block_constant_controls = false; ///< Whether controls are block-constant.
    bool old_shooting_defect = false;     ///< Use the legacy shooting-defect formulation.
    bool enable_vectorization = true;     ///< Whether SuperScalar evaluation is enabled.
    bool enable_hessian_sparsity = false; ///< Whether to exploit Hessian sparsity in defects.
    integrators::IntegratorSettings integrator; ///< Used by the shooting defects only.
};

/// @brief Build the ODE defect function for the active transcription mode.
/// @param ode         Type-erased ODE dynamics.
/// @param x_vars      Number of state variables.
/// @param u_vars      Number of control variables.
/// @param p_vars      Number of ODE parameter variables.
/// @param settings    Transcription and defect settings.
/// @return A type-erased defect VectorFunction.
/// @throws std::invalid_argument if the transcription mode is invalid.
DefectVectorFunction make_defect_function(const DefectVectorFunction &ode, int x_vars, int u_vars,
                                          int p_vars, const PhaseDefectSettings &settings);

} // namespace tycho::oc
