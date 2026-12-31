// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#pragma once

#include <memory>

#include <hven/model/assembly_declaration.h>
#include <hven/model/nlp.h>

namespace tycho::solvers {

/// @brief A view of the declared pieces as one callback problem.
///
/// Rows are the equality rows, then the inequality rows; equality rows have
/// both bounds 0, inequality rows have lower bound minus infinity and upper
/// bound 0. That is the row order hven::Problem reports for the pieces, so
/// multipliers need no reordering between the two.
///
/// The view copies the declaration and owns all its evaluation storage, but the
/// copied pieces share the caller's functions. Views may be evaluated from
/// several threads at once when those functions may; on a thread pool worker,
/// the declaration must have one partition.
std::shared_ptr<hven::Nlp> make_pieces_nlp(const hven::AssemblyDeclaration &declaration);

} // namespace tycho::solvers
