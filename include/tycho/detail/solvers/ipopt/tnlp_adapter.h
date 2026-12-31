// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// Ipopt::TNLP adapter over an hven::Nlp. This header is compiled only in
// builds configured with Ipopt support and is reachable only from its
// translation unit and build-gated tests.
//
// The adapter hands Ipopt the rows and bounds the other engines solve, in the
// Nlp's order: n variables, m rows, the lower-triangle Hessian and the same
// Jacobian and Hessian (row, col) structures. Objective scaling is left to
// Ipopt's own option.
//
// Exceptions never cross Ipopt's stack. An hven::EvaluationError rejects the
// trial point without latching; any other exception latches its message for
// the backend to raise after Ipopt returns.
//
// One thread: all callbacks run on the solving thread, and the wrapped Nlp
// must not be evaluated concurrently for the duration of a run.

#pragma once

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

// Ipopt's pkg-config Cflags point at the coin-or include directory itself, so
// its headers are included unprefixed (this is also how Ipopt's own headers
// include one another).
#include <IpTNLP.hpp>

#include <hven/model/nlp.h>

namespace tycho::solvers {

/// Ipopt::TNLP view of an hven::Nlp. Construct one per solve; it keeps the
/// problem's dimensions, bounds and sparsity structures and stores the final
/// iterate for the caller.
class TychoTNLP final : public Ipopt::TNLP {
  public:
    using Index = Ipopt::Index;
    using Number = Ipopt::Number;

    /// @param nlp           Problem to wrap (must be non-null).
    /// @param equality_rows Leading rows that are equalities, in [0, m].
    /// @param x0            Starting point, sized n.
    TychoTNLP(std::shared_ptr<hven::Nlp> nlp, int equality_rows, Eigen::VectorXd x0);

    TychoTNLP(const TychoTNLP &) = delete;
    TychoTNLP &operator=(const TychoTNLP &) = delete;

    // --- Ipopt::TNLP interface ---

    bool get_nlp_info(Index &n, Index &m, Index &nnz_jac_g, Index &nnz_h_lag,
                      IndexStyleEnum &index_style) override;

    bool get_bounds_info(Index n, Number *x_l, Number *x_u, Index m, Number *g_l,
                         Number *g_u) override;

    bool get_starting_point(Index n, bool init_x, Number *x, bool init_z, Number *z_L, Number *z_U,
                            Index m, bool init_lambda, Number *lambda) override;

    bool eval_f(Index n, const Number *x, bool new_x, Number &obj_value) override;

    bool eval_grad_f(Index n, const Number *x, bool new_x, Number *grad_f) override;

    bool eval_g(Index n, const Number *x, bool new_x, Index m, Number *g) override;

    bool eval_jac_g(Index n, const Number *x, bool new_x, Index m, Index nele_jac, Index *iRow,
                    Index *jCol, Number *values) override;

    bool eval_h(Index n, const Number *x, bool new_x, Number obj_factor, Index m,
                const Number *lambda, bool new_lambda, Index nele_hess, Index *iRow, Index *jCol,
                Number *values) override;

    void finalize_solution(Ipopt::SolverReturn status, Index n, const Number *x, const Number *z_L,
                           const Number *z_U, Index m, const Number *g, const Number *lambda,
                           Number obj_value, const Ipopt::IpoptData *ip_data,
                           Ipopt::IpoptCalculatedQuantities *ip_cq) override;

    // --- Results and diagnostics ---

    const Eigen::VectorXd &solution() const { return x_final_; }
    const Eigen::VectorXd &eq_lmults() const { return eq_lmults_final_; }
    const Eigen::VectorXd &iq_lmults() const { return iq_lmults_final_; }
    double final_objective() const { return obj_final_; }

    /// False when Ipopt ended without handing over multipliers; eq_lmults() and
    /// iq_lmults() then hold no entries.
    bool multipliers_received() const { return multipliers_received_; }

    /// True once Ipopt has called finalize_solution.
    bool finalize_called() const { return finalize_called_; }

    /// Message of the first evaluation error latched during the run, empty if
    /// no callback failed.
    const std::string &latched_error() const { return latched_error_; }

    /// How often the model reported that it could not be evaluated at a trial
    /// point (hven::EvaluationError), and the last such message. Ipopt shortens
    /// its step after one; it does not end the run by itself.
    int evaluation_errors() const { return evaluation_errors_; }
    const std::string &last_evaluation_error() const { return last_evaluation_error_; }

    /// Largest amount any row value lies outside its bounds, 0 if none, NaN if
    /// a row value is not finite.
    double constraint_violation(const Eigen::VectorXd &x);

    int primal_vars() const { return primal_vars_; }
    int equal_cons() const { return equal_cons_; }
    int inequal_cons() const { return inequal_cons_; }

  private:
    template <class Body> bool guarded(Body &&body) noexcept;

    std::shared_ptr<hven::Nlp> nlp_;

    Eigen::VectorXd x0_;

    int primal_vars_ = 0;
    int equal_cons_ = 0;
    int inequal_cons_ = 0;

    Eigen::VectorXd x_lower_;
    Eigen::VectorXd x_upper_;
    Eigen::VectorXd g_lower_;
    Eigen::VectorXd g_upper_;

    std::vector<Index> jac_rows_;
    std::vector<Index> jac_cols_;
    std::vector<Index> hess_rows_;
    std::vector<Index> hess_cols_;

    // Final iterate, filled by finalize_solution.
    Eigen::VectorXd x_final_;
    Eigen::VectorXd eq_lmults_final_;
    Eigen::VectorXd iq_lmults_final_;
    bool finalize_called_ = false;
    bool multipliers_received_ = false;
    // NaN so a run that never finalizes does not look like a zero-cost result.
    double obj_final_ = std::numeric_limits<double>::quiet_NaN();

    std::string latched_error_;
    int evaluation_errors_ = 0;
    std::string last_evaluation_error_;
};

} // namespace tycho::solvers
