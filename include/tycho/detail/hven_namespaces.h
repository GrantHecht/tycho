// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// Name bridge to hven, the NLP solver library tycho builds on.
//
// hven publishes its interior-point engine in `hven::solvers` and the
// convergence-flag enum that engine reports directly in `hven`. Both lived in
// tycho as `tycho::solvers` / `tycho` before the engine moved out, and tycho's
// own code — public headers, bindings, tests, benchmarks and examples — names
// those entities either qualified as `tycho::…` or unqualified from inside
// `namespace tycho`. What follows keeps those spellings resolving to what they
// did; only the definition's home repository changed.
//
// Both stay real tycho namespaces with content of their own: `tycho::solvers`
// owns OptimizationProblem (the VectorFunction-coupled convenience layer) and
// the NLP-backend seam, and `tycho` owns everything else in the library. A
// tycho declaration always outranks a name imported into the same namespace, so
// nothing tycho declares is displaced, and none of these is an alias.
//
// The Eigen aliases are tycho's own (detail/typedefs/eigen_types.h, included
// here so they arrive with this header). The utilities in `tycho::utils` are
// tycho's own too, apart from the thread pool and TypeStorage, which
// detail/utils/thread_pool.h and detail/utils/type_storage.h forward from hven.

#pragma once

#include <hven/detail/drivers/interior_point_solver_fwd.h>

#include "tycho/detail/typedefs/eigen_types.h"

// Declared so the directive below stands on its own: a using-directive needs
// its target namespace to exist, and the header above does not declare it.
namespace hven::solvers {}

namespace tycho::solvers {
using namespace ::hven::solvers;

// --- Withheld from the import above ----------------------------------------
//
// Two names in hven::solvers mean something different from what the same
// spelling meant in tycho::solvers before the engine moved out, and an import
// that let the old spelling keep compiling would rebind it to the new meaning
// without a word:
//
//   OptimizationProblemBase  Tycho's BackendProblemBase (detail/solvers/
//                            nlp_backend.h) no longer derives from this at
//                            all -- it is its own standalone type, carrying
//                            the staged solve(EngineRef, SolveOptions)
//                            pipeline.
//                            It owns no engine (no optimizer_), no
//                            nlp_solver_/ipopt_options_/last_ipopt_result_,
//                            none of the five mode methods, and no
//                            run_nlp_solver: backend selection is simply
//                            which engine (InteriorPointSolver, SqpSolver,
//                            IpoptSolver) a caller passes to solve(). hven's
//                            OptimizationProblemBase is unchanged -- it still
//                            owns optimizer_ (a shared_ptr<InteriorPointSolver>),
//                            the five virtual mode methods, and the
//                            non-virtual run_nlp_solver(JetJobModes, ...)
//                            they dispatch through. The two types no longer
//                            even share an inheritance relationship, so the
//                            old spelling must keep failing loudly rather
//                            than silently resolving to hven's engine-owning
//                            shape through the using-directive above.
//
//   NLPSolver                Derives from that base, so it lost the same
//                            surface, plus the seeding-versus-foreign-backend
//                            rejection in apply_starting_multipliers. The
//                            solver-neutral NLP interface is hven's alone now:
//                            name it hven::solvers::NLPSolver.
//
// A using-directive imports all or nothing, so the two are withheld by being
// declared here instead — as templates, so that EVERY use fails, not only the
// ones that need a complete type: a pointer, a reference or a smart-pointer
// member spelled the old way would otherwise still compile. The template
// parameter's name is the diagnostic in most forms of use: a reference, a
// by-value parameter, or a smart-pointer member all print "note: template is
// declared here" pointing straight at the `template <class
// RenamedToBackendProblemBase = void> struct ...` line, so the note itself
// tells the reader what to spell instead. The one exception is a bare
// pointer (`OptimizationProblemBase *`) — that form fails with "cannot form
// pointer to deduced class template specialization type" instead, with no
// "declared here" note and therefore no parameter name in the diagnostic.
// Every one of these forms still fails to compile, which is the actual
// tripwire; only the bare-pointer form loses the self-explaining part of it.
//
// Every other name hven::solvers publishes is either unchanged from the
// pre-move surface or changed in a way the compiler catches at the use site.
// The move-time sweep (four differing names between the pre-move surface and
// hven's) found two more beyond the pair withheld above, both left to import
// normally because neither is a silent-rebind hazard:
//
//   InteriorPointSolver     The class named PSIOPT before the move (that
//                           spelling is retired, not renamed-and-aliased, so
//                           old code that wrote `tycho::solvers::PSIOPT`
//                           already fails as an undeclared identifier rather
//                           than silently resolving to something new). Its
//                           kkt_sol_ member's type changed from
//                           Eigen::PardisoLDLT / AccelerateLDLTTPP to
//                           KktFactorization, but every member whose meaning
//                           changed is caught at its own use site.
//
//   KktSolverType           An alias (in solver_context.h) whose target type
//                           changed the same way. The alias always meant
//                           "whatever type factorizes the KKT system", which
//                           is still exactly what it means; a use of the old
//                           target's removed API still fails loudly.
template <class RenamedToBackendProblemBase = void> struct OptimizationProblemBase;
template <class SpellItHvenSolversNLPSolver = void> struct NLPSolver;
} // namespace tycho::solvers

// The enum is imported by name rather than with a using-directive. A directive
// on `hven` would import hven's nested NAMESPACE names too, and `tycho` already
// declares `solvers`, `utils` and `vf` of its own. Inside tycho that is harmless
// — the inner declaration wins — but a consumer that writes `using namespace
// tycho;` at namespace scope, which every C++ example and most binding
// translation units do, would pull tycho's `solvers` and hven's to the SAME
// lookup scope, and `solvers::Jet` would stop compiling.
namespace tycho {

using ::hven::ConvergenceFlags;

} // namespace tycho
