// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#include "tycho/detail/solvers_vf/transcribed_problem.h"

#include <utility>

#include "tycho/detail/solvers_vf/pieces_nlp.h"

namespace tycho::solvers {

TranscribedProblem::TranscribedProblem(hven::AssemblyDeclaration declaration)
    : declaration_(std::move(declaration)) {}

TranscribedProblem::~TranscribedProblem() = default;

const hven::AssemblyDeclaration &TranscribedProblem::declaration() const {
    return this->declaration_;
}

int TranscribedProblem::num_variables() const { return this->declaration_.primal_vars; }

int TranscribedProblem::num_equality_rows() const { return this->declaration_.equality_rows; }

int TranscribedProblem::num_inequality_rows() const { return this->declaration_.inequality_rows; }

hven::Problem &TranscribedProblem::pieces() {
    if (!this->pieces_.has_value()) {
        this->pieces_.emplace(this->declaration_);
    }
    return *this->pieces_;
}

hven::Problem &TranscribedProblem::as_nlp() {
    if (!this->nlp_problem_.has_value()) {
        this->nlp_problem_.emplace(this->make_nlp());
    }
    return *this->nlp_problem_;
}

std::shared_ptr<hven::Nlp> TranscribedProblem::make_nlp() const {
    return make_pieces_nlp(this->declaration_);
}

} // namespace tycho::solvers
