// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#include "tycho/detail/solvers_vf/transcription_declaration.h"

#include <cstdint>
#include <iostream>
#include <limits>

#include "tycho/detail/solvers_vf/transcribed_problem.h"

namespace tycho::solvers {

namespace {

/// One piece's claimed row count, computed from its own dimensions in 64-bit
/// arithmetic. ConstraintFunction::num_con_eles() multiplies output rows by
/// application count in `int`, which is not safe to accumulate from here: a
/// piece with a large output-row count or application count can overflow
/// that product before this function ever sees the result.
/// @throws std::invalid_argument if either dimension is negative.
std::int64_t claimed_rows(const ConstraintFunction &piece) {
    const std::int64_t output_rows = piece.function.output_rows();
    const std::int64_t applications = piece.index_data.num_appl();
    if (output_rows < 0 || applications < 0) {
        throw std::invalid_argument(fmt::format(
            "TranscriptionDeclaration: an equality piece reports {0} output rows over {1} "
            "applications; neither may be negative",
            output_rows, applications));
    }
    return output_rows * applications;
}

/// Prints one piece in the form the transcription's statistics report reads.
template <class Piece> void print_piece_impl(const Piece &piece) {
    using std::cout;
    using std::endl;

    cout << "Name: " << piece.function.name() << endl << endl;
    cout << "Input  Rows:" << piece.function.input_rows() << endl << endl;
    cout << "Output Rows:" << piece.function.output_rows() << endl << endl;
    cout << "Thread Policy:" << static_cast<int>(piece.get_thread_mode()) << endl << endl;

    cout << "v_index_: " << endl << piece.index_data.get_v_index() << endl << endl;
    if (piece.index_data.cindex_init) {
        cout << "c_index_: " << endl << piece.index_data.get_c_index() << endl << endl;
    }
}

} // namespace

void print_piece(const ObjectiveFunction &piece) { print_piece_impl(piece); }

void print_piece(const ConstraintFunction &piece) { print_piece_impl(piece); }

int TranscriptionDeclaration::equality_piece_rows() const {
    std::int64_t rows = 0;
    for (const auto &piece : this->declaration_.equality_constraints) {
        rows += claimed_rows(piece);
    }
    if (rows < 0 || rows > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            fmt::format("TranscriptionDeclaration: the equality pieces claim {0} rows in total, "
                        "outside the [0, {1}] a declaration can state",
                        rows, std::numeric_limits<int>::max()));
    }
    return static_cast<int>(rows);
}

std::shared_ptr<TranscribedProblem>
TranscriptionDeclaration::lay(int primal_vars, int equality_rows, int inequality_rows) {
    this->declaration_.primal_vars = primal_vars;
    this->declaration_.equality_rows = equality_rows;
    this->declaration_.inequality_rows = inequality_rows;

    // No internal fixing row exists yet at transcription time. The fixed-variable
    // treatment derives those from the bounds declared here, after the layout the
    // declaration asks for has run.
    this->declaration_.fixing_rows = 0;

    // An accumulating integrand marks its pieces as sharing rows (see
    // PhaseIndexer::add_accumulation, which clears unique_constraints on both
    // the accumulator piece and the integrand piece it feeds), and only those
    // pieces' claimed row total can run past the declared equality-row count.
    // A transcription that declares no such piece has an equality piece sum
    // that must equal the declared row count exactly, so its overcount is
    // fixed at zero rather than computed as a difference -- that keeps hven's
    // piece-sum conjunct (claimed == declared + overcount) a live check
    // against a drifting piece list for every transcription but the
    // accumulating-integrand one, instead of a tautology for all of them.
    bool shares_rows = false;
    for (const auto &piece : this->declaration_.equality_constraints) {
        shares_rows = shares_rows || !piece.index_data.unique_constraints;
    }

    if (shares_rows) {
        const std::int64_t claimed = this->equality_piece_rows();
        const std::int64_t overcount = claimed - static_cast<std::int64_t>(equality_rows);
        if (overcount < 0 ||
            overcount > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(fmt::format(
                "TranscriptionDeclaration: the equality pieces claim {0} rows in total, but the "
                "declaration states {1} equality rows; a shared-row overcount is how far the "
                "piece sum runs past the declared row count, and it cannot be negative or past "
                "what a declaration can state",
                claimed, equality_rows));
        }
        this->declaration_.equality_shared_row_overcount = static_cast<int>(overcount);
    } else {
        this->declaration_.equality_shared_row_overcount = 0;
    }

    this->declaration_.validate();
    return std::make_shared<TranscribedProblem>(std::move(this->declaration_));
}

} // namespace tycho::solvers
