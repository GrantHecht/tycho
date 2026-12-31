// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#pragma once

#include <memory>
#include <optional>

#include <hven/model/assembly_declaration.h>
#include <hven/model/nlp.h>
#include <hven/model/problem.h>

namespace tycho::solvers {

/// @brief The laid problem a transcription owns.
///
/// One TranscribedProblem serves one solve at a time; a refined mesh or a
/// changed problem gets a new TranscribedProblem.
class TranscribedProblem {
  public:
    /// @brief Keeps @p declaration and builds the problems from it on demand.
    /// @param declaration the declaration; moved from.
    explicit TranscribedProblem(hven::AssemblyDeclaration declaration);

    ~TranscribedProblem();

    TranscribedProblem(const TranscribedProblem &) = delete;
    TranscribedProblem &operator=(const TranscribedProblem &) = delete;
    TranscribedProblem(TranscribedProblem &&) = delete;
    TranscribedProblem &operator=(TranscribedProblem &&) = delete;

    /// @brief The declaration this problem was built from.
    /// @return the kept declaration.
    const hven::AssemblyDeclaration &declaration() const;

    /// @brief The declared primal-variable count.
    /// @return the number of variables.
    int num_variables() const;

    /// @brief The declared equality-row count.
    /// @return the number of equality rows.
    int num_equality_rows() const;

    /// @brief The declared inequality-row count.
    /// @return the number of inequality rows.
    int num_inequality_rows() const;

    /// @brief The problem the interior-point solver solves.
    ///
    /// Built on the first call from a copy of the declaration and returned
    /// unchanged on every later call.
    /// @return the problem built from this declaration.
    hven::Problem &pieces();

    /// @brief The problem the SQP engine solves.
    ///
    /// Built on the first call from a view of the declaration and returned
    /// unchanged on every later call.
    /// @return the problem built from this declaration.
    hven::Problem &as_nlp();

    /// @brief A new view of the declaration as an hven::Nlp.
    ///
    /// Every call returns a separate view.
    /// @return the callback problem.
    std::shared_ptr<hven::Nlp> make_nlp() const;

  private:
    hven::AssemblyDeclaration declaration_;
    std::optional<hven::Problem> pieces_;
    std::optional<hven::Problem> nlp_problem_;
};

} // namespace tycho::solvers
