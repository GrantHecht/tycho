// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// Python bindings for the engine handle layer: IpmSolver, SqpSolver and IpoptSolver.

#pragma once
#ifdef TYCHO_PYTHON_BINDINGS

#include "function_registry.h"
#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/solvers/engines.h"

namespace tycho {

using namespace tycho::solvers;

template <> struct TychoBind<IpmSolver> {
    static void build(nb::module_ &m);
};

template <> struct TychoBind<SqpSolver> {
    static void build(nb::module_ &m);
};

template <> struct TychoBind<IpoptSolver> {
    static void build(nb::module_ &m);
};

} // namespace tycho

#endif // TYCHO_PYTHON_BINDINGS
