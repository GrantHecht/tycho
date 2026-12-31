///////////////////////////////////////////////////////////////////////////////
// Shared utilities for solver tests
//
// Provides the SolverTest fixture, a Brachistochrone phase builder for
// solver/Jet tests, and quiet_ipm() to silence an interior-point engine's
// console output.
///////////////////////////////////////////////////////////////////////////////

#pragma once

#include "oc_test_utils.h"
#include "test_utils.h"
#include "tycho/detail/hven_namespaces.h"
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <tycho/detail/solvers/jet.h>
#include <tycho/tycho.h>

namespace TychoTest {

using namespace tycho;
using namespace tycho::solvers;

///////////////////////////////////////////////////////////////////////////////
// Test fixture
///////////////////////////////////////////////////////////////////////////////

class SolverTest : public VectorFunctionFixture {};

///////////////////////////////////////////////////////////////////////////////
// Helper: build a Brachistochrone phase for solver/Jet tests
///////////////////////////////////////////////////////////////////////////////

inline std::shared_ptr<ODEPhase<BrachODE>> make_brach_solver_phase(int n_segs = 16) {
    return make_brach_phase(n_segs * 3 + 1, n_segs);
}

/// @brief Silences an interior-point engine's console output.
inline void quiet_ipm(tycho::solvers::IpmSolver &ipm) {
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
}

} // namespace TychoTest
