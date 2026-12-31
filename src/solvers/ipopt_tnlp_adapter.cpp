// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// Ipopt backend: the TNLP adapter's implementation plus the backend entry
// points the solve dispatch seam calls. Only compiled in builds configured with
// Ipopt support; the fallback translation unit takes its place otherwise.

#include "tycho/detail/solvers/ipopt/tnlp_adapter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/core.h>
#include <fmt/format.h>

#include <IpIpoptApplication.hpp>
#include <IpRegOptions.hpp>
#include <IpSolveStatistics.hpp>

#include <hven/core/errors.h>

#include "tycho/detail/solvers/nlp_backend.h"

namespace tycho::solvers {

namespace {

/// Ipopt treats bounds at or beyond this magnitude as infinite (its documented
/// nlp_lower_bound_inf / nlp_upper_bound_inf defaults).
constexpr double kIpoptInfinity = 1.0e19;

/// Latched when a TNLP callback is unwound by something that does not derive
/// from std::exception. Every callback below is a C++ boundary Ipopt calls
/// through its own stack, so nothing may escape it -- the catch-all keeps that
/// contract complete and still reports the failure instead of swallowing it.
constexpr const char *kUnknownCallbackError =
    "unknown exception (not derived from std::exception) escaped an NLP evaluation callback";

/// Spelling of an ApplicationReturnStatus, reported verbatim in the run info so
/// an unmapped outcome is still identifiable.
std::string application_status_name(Ipopt::ApplicationReturnStatus status) {
    switch (status) {
    case Ipopt::Solve_Succeeded:
        return "Solve_Succeeded";
    case Ipopt::Solved_To_Acceptable_Level:
        return "Solved_To_Acceptable_Level";
    case Ipopt::Infeasible_Problem_Detected:
        return "Infeasible_Problem_Detected";
    case Ipopt::Search_Direction_Becomes_Too_Small:
        return "Search_Direction_Becomes_Too_Small";
    case Ipopt::Diverging_Iterates:
        return "Diverging_Iterates";
    case Ipopt::User_Requested_Stop:
        return "User_Requested_Stop";
    case Ipopt::Feasible_Point_Found:
        return "Feasible_Point_Found";
    case Ipopt::Maximum_Iterations_Exceeded:
        return "Maximum_Iterations_Exceeded";
    case Ipopt::Restoration_Failed:
        return "Restoration_Failed";
    case Ipopt::Error_In_Step_Computation:
        return "Error_In_Step_Computation";
    case Ipopt::Maximum_CpuTime_Exceeded:
        return "Maximum_CpuTime_Exceeded";
    case Ipopt::Maximum_WallTime_Exceeded:
        return "Maximum_WallTime_Exceeded";
    case Ipopt::Not_Enough_Degrees_Of_Freedom:
        return "Not_Enough_Degrees_Of_Freedom";
    case Ipopt::Invalid_Problem_Definition:
        return "Invalid_Problem_Definition";
    case Ipopt::Invalid_Option:
        return "Invalid_Option";
    case Ipopt::Invalid_Number_Detected:
        return "Invalid_Number_Detected";
    case Ipopt::Unrecoverable_Exception:
        return "Unrecoverable_Exception";
    case Ipopt::NonIpopt_Exception_Thrown:
        return "NonIpopt_Exception_Thrown";
    case Ipopt::Insufficient_Memory:
        return "Insufficient_Memory";
    case Ipopt::Internal_Error:
        return "Internal_Error";
    }
    return "Unknown_Status";
}

/// Normalized outcome name plus the solve status the backend reports.
std::pair<std::string, hven::SolveStatus> normalize_status(Ipopt::ApplicationReturnStatus status) {
    switch (status) {
    case Ipopt::Solve_Succeeded:
    case Ipopt::Feasible_Point_Found:
        return {"converged", hven::SolveStatus::kOptimal};
    case Ipopt::Solved_To_Acceptable_Level:
        return {"acceptable", hven::SolveStatus::kAcceptable};
    case Ipopt::Infeasible_Problem_Detected:
        return {"infeasible", hven::SolveStatus::kInfeasible};
    case Ipopt::Diverging_Iterates:
        return {"diverged", hven::SolveStatus::kDiverging};
    case Ipopt::Maximum_Iterations_Exceeded:
        return {"failed", hven::SolveStatus::kIterationLimit};
    case Ipopt::Maximum_CpuTime_Exceeded:
    case Ipopt::Maximum_WallTime_Exceeded:
        return {"failed", hven::SolveStatus::kTimeLimit};
    case Ipopt::User_Requested_Stop:
        return {"failed", hven::SolveStatus::kInterrupted};
    case Ipopt::Search_Direction_Becomes_Too_Small:
    case Ipopt::Restoration_Failed:
        return {"failed", hven::SolveStatus::kStalled};
    default:
        return {"failed", hven::SolveStatus::kNumericalError};
    }
}

/// Apply one user option, routed by the type the option was registered with
/// (rather than by how the value happens to parse): an integer-typed option
/// goes through the integer setter, a number-typed option through the
/// numeric setter, and everything else (including string-typed options)
/// through the string setter. This avoids the parse-and-retry approach's
/// failure mode, where a valid option still triggers one or two rejected
/// Ipopt::SetIntegerValue/SetNumericValue attempts that Ipopt logs verbosely
/// to stdout before the setter that actually applies the option is tried.
void apply_user_option(Ipopt::IpoptApplication &app, const std::string &key,
                       const std::string &value) {
    Ipopt::SmartPtr<Ipopt::OptionsList> options = app.Options();
    Ipopt::SmartPtr<const Ipopt::RegisteredOption> reg_option = app.RegOptions()->GetOption(key);
    if (Ipopt::IsNull(reg_option)) {
        throw std::runtime_error(fmt::format("no Ipopt option named '{0}'", key));
    }

    bool applied = false;
    switch (reg_option->Type()) {
    case Ipopt::OT_Integer: {
        long long as_int = 0;
        bool parsed = false;
        try {
            std::size_t pos = 0;
            as_int = std::stoll(value, &pos);
            parsed = (pos == value.size());
        } catch (const std::exception &) {
            parsed = false;
        }
        const long long lo = static_cast<long long>(std::numeric_limits<Ipopt::Index>::min());
        const long long hi = static_cast<long long>(std::numeric_limits<Ipopt::Index>::max());
        if (!parsed || as_int < lo || as_int > hi) {
            throw std::runtime_error(
                fmt::format("Ipopt option '{0}' expects an integer value, got '{1}'", key, value));
        }
        applied = options->SetIntegerValue(key, static_cast<Ipopt::Index>(as_int), true, true);
        break;
    }
    case Ipopt::OT_Number: {
        double as_num = 0.0;
        bool parsed = false;
        try {
            std::size_t pos = 0;
            as_num = std::stod(value, &pos);
            parsed = (pos == value.size());
        } catch (const std::exception &) {
            parsed = false;
        }
        if (!parsed) {
            throw std::runtime_error(
                fmt::format("Ipopt option '{0}' expects a numeric value, got '{1}'", key, value));
        }
        applied = options->SetNumericValue(key, as_num, true, true);
        break;
    }
    default:
        applied = options->SetStringValue(key, value, true, true);
        break;
    }

    if (!applied) {
        throw std::runtime_error(fmt::format("Ipopt rejected option '{0}' = '{1}'", key, value));
    }
}

} // namespace

// -----------------------------------------------------------------------------
// TychoTNLP
// -----------------------------------------------------------------------------

template <class Body> bool TychoTNLP::guarded(Body &&body) noexcept {
    try {
        std::forward<Body>(body)();
        return true;
    } catch (const hven::EvaluationError &e) {
        ++evaluation_errors_;
        last_evaluation_error_ = e.what();
        return false;
    } catch (const std::exception &e) {
        if (latched_error_.empty()) {
            latched_error_ = e.what();
        }
        return false;
    } catch (...) {
        if (latched_error_.empty()) {
            latched_error_ = kUnknownCallbackError;
        }
        return false;
    }
}

TychoTNLP::TychoTNLP(std::shared_ptr<hven::Nlp> nlp, int equality_rows, Eigen::VectorXd x0)
    : nlp_(std::move(nlp)), x0_(std::move(x0)) {

    if (!nlp_) {
        throw std::invalid_argument("TychoTNLP: hven::Nlp pointer must not be null");
    }

    const hven::NlpDimensions dims = nlp_->dimensions();

    if (equality_rows < 0 || static_cast<hven::Index>(equality_rows) > dims.m) {
        throw std::invalid_argument(
            fmt::format("TychoTNLP: equality_rows {0} is outside [0, {1}]", equality_rows, dims.m));
    }
    if (x0_.size() != dims.n) {
        throw std::invalid_argument(fmt::format(
            "TychoTNLP: starting point has {0} entries, expected {1} (n)", x0_.size(), dims.n));
    }

    primal_vars_ = static_cast<int>(dims.n);
    equal_cons_ = equality_rows;
    inequal_cons_ = static_cast<int>(dims.m) - equality_rows;

    x_lower_.resize(dims.n);
    x_upper_.resize(dims.n);
    g_lower_.resize(dims.m);
    g_upper_.resize(dims.m);
    nlp_->bounds(x_lower_, x_upper_, g_lower_, g_upper_);

    hven::IndexVec jac_row_buf(dims.jacobian_nonzeros);
    hven::IndexVec jac_col_buf(dims.jacobian_nonzeros);
    nlp_->jacobian_structure(jac_row_buf, jac_col_buf);
    jac_rows_.resize(static_cast<std::size_t>(dims.jacobian_nonzeros));
    jac_cols_.resize(static_cast<std::size_t>(dims.jacobian_nonzeros));
    for (hven::Index i = 0; i < dims.jacobian_nonzeros; ++i) {
        const auto k = static_cast<std::size_t>(i);
        jac_rows_[k] = static_cast<Index>(jac_row_buf[i]);
        jac_cols_[k] = static_cast<Index>(jac_col_buf[i]);
    }

    hven::IndexVec hess_row_buf(dims.hessian_nonzeros);
    hven::IndexVec hess_col_buf(dims.hessian_nonzeros);
    nlp_->hessian_structure(hess_row_buf, hess_col_buf);
    hess_rows_.resize(static_cast<std::size_t>(dims.hessian_nonzeros));
    hess_cols_.resize(static_cast<std::size_t>(dims.hessian_nonzeros));
    for (hven::Index i = 0; i < dims.hessian_nonzeros; ++i) {
        const auto k = static_cast<std::size_t>(i);
        hess_rows_[k] = static_cast<Index>(hess_row_buf[i]);
        hess_cols_[k] = static_cast<Index>(hess_col_buf[i]);
    }

    // A run that never reaches finalize_solution still hands the caller a
    // well-formed iterate: the point it started from. The multiplier vectors
    // stay empty until finalize_solution fills them.
    x_final_ = x0_;
    obj_final_ = std::numeric_limits<double>::quiet_NaN();
}

double TychoTNLP::constraint_violation(const Eigen::VectorXd &x) {
    if (x.size() != primal_vars_) {
        throw std::invalid_argument(
            fmt::format("TychoTNLP::constraint_violation: point has {0} entries, expected {1} (n)",
                        x.size(), primal_vars_));
    }

    const int rows = equal_cons_ + inequal_cons_;
    if (rows == 0) {
        return 0.0;
    }

    Eigen::VectorXd g(rows);
    nlp_->eval_g(x, g);

    double violation = 0.0;
    for (int i = 0; i < rows; ++i) {
        const double v = g[i];
        if (!std::isfinite(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        violation = std::max(violation, g_lower_[i] - v);
        violation = std::max(violation, v - g_upper_[i]);
    }
    return std::max(violation, 0.0);
}

bool TychoTNLP::get_nlp_info(Index &n, Index &m, Index &nnz_jac_g, Index &nnz_h_lag,
                             IndexStyleEnum &index_style) {
    return guarded([&] {
        n = static_cast<Index>(primal_vars_);
        m = static_cast<Index>(equal_cons_ + inequal_cons_);
        nnz_jac_g = static_cast<Index>(jac_rows_.size());
        nnz_h_lag = static_cast<Index>(hess_rows_.size());
        index_style = TNLP::C_STYLE;
    });
}

bool TychoTNLP::get_bounds_info(Index n, Number *x_l, Number *x_u, Index m, Number *g_l,
                                Number *g_u) {
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_) ||
            m != static_cast<Index>(equal_cons_ + inequal_cons_)) {
            throw std::logic_error(
                fmt::format("get_bounds_info called with n={0}, m={1}; expected n={2}, m={3}", n, m,
                            primal_vars_, equal_cons_ + inequal_cons_));
        }

        for (Index i = 0; i < n; ++i) {
            x_l[i] = std::max(x_lower_[i], -kIpoptInfinity);
            x_u[i] = std::min(x_upper_[i], kIpoptInfinity);
        }
        for (Index i = 0; i < m; ++i) {
            g_l[i] = std::max(g_lower_[i], -kIpoptInfinity);
            g_u[i] = std::min(g_upper_[i], kIpoptInfinity);
        }
    });
}

bool TychoTNLP::get_starting_point(Index n, bool init_x, Number *x, bool init_z, Number *z_L,
                                   Number *z_U, Index m, bool init_lambda, Number *lambda) {
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_) ||
            m != static_cast<Index>(equal_cons_ + inequal_cons_)) {
            throw std::logic_error(
                fmt::format("get_starting_point called with n={0}, m={1}; expected n={2}, m={3}", n,
                            m, primal_vars_, equal_cons_ + inequal_cons_));
        }

        if (init_x) {
            Eigen::Map<Eigen::VectorXd>(x, primal_vars_) = x0_;
        }
        // No multiplier estimate is carried across the seam, so a
        // warm-started run gets neutral duals rather than a stale guess.
        if (init_z) {
            std::fill_n(z_L, primal_vars_, 1.0);
            std::fill_n(z_U, primal_vars_, 1.0);
        }
        if (init_lambda) {
            std::fill_n(lambda, equal_cons_ + inequal_cons_, 0.0);
        }
    });
}

bool TychoTNLP::eval_f(Index n, const Number *x, bool new_x, Number &obj_value) {
    (void)new_x;
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_)) {
            throw std::logic_error(
                fmt::format("eval_f called with n={0}, expected {1}", n, primal_vars_));
        }
        Eigen::Map<const Eigen::VectorXd> xv(x, primal_vars_);
        obj_value = nlp_->eval_f(xv);
    });
}

bool TychoTNLP::eval_grad_f(Index n, const Number *x, bool new_x, Number *grad_f) {
    (void)new_x;
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_)) {
            throw std::logic_error(
                fmt::format("eval_grad_f called with n={0}, expected {1}", n, primal_vars_));
        }
        Eigen::Map<const Eigen::VectorXd> xv(x, primal_vars_);
        Eigen::Map<Eigen::VectorXd> out(grad_f, primal_vars_);
        nlp_->eval_grad_f(xv, out);
    });
}

bool TychoTNLP::eval_g(Index n, const Number *x, bool new_x, Index m, Number *g) {
    (void)new_x;
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_) ||
            m != static_cast<Index>(equal_cons_ + inequal_cons_)) {
            throw std::logic_error(fmt::format("eval_g called with n={0}, m={1}; expected n={2}, "
                                               "m={3}",
                                               n, m, primal_vars_, equal_cons_ + inequal_cons_));
        }
        if (m > 0) {
            Eigen::Map<const Eigen::VectorXd> xv(x, primal_vars_);
            Eigen::Map<Eigen::VectorXd> out(g, static_cast<Eigen::Index>(m));
            nlp_->eval_g(xv, out);
        }
    });
}

bool TychoTNLP::eval_jac_g(Index n, const Number *x, bool new_x, Index m, Index nele_jac,
                           Index *iRow, Index *jCol, Number *values) {
    (void)new_x;
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_) ||
            m != static_cast<Index>(equal_cons_ + inequal_cons_) ||
            nele_jac != static_cast<Index>(jac_rows_.size())) {
            throw std::logic_error(fmt::format(
                "eval_jac_g called with n={0}, m={1}, nele_jac={2}; expected n={3}, "
                "m={4}, nele_jac={5}",
                n, m, nele_jac, primal_vars_, equal_cons_ + inequal_cons_, jac_rows_.size()));
        }

        if (values == nullptr) {
            if (!jac_rows_.empty()) {
                std::copy(jac_rows_.begin(), jac_rows_.end(), iRow);
                std::copy(jac_cols_.begin(), jac_cols_.end(), jCol);
            }
            return;
        }
        if (!jac_rows_.empty()) {
            Eigen::Map<const Eigen::VectorXd> xv(x, primal_vars_);
            Eigen::Map<Eigen::VectorXd> out(values, static_cast<Eigen::Index>(jac_rows_.size()));
            nlp_->eval_jacobian(xv, out);
        }
    });
}

bool TychoTNLP::eval_h(Index n, const Number *x, bool new_x, Number obj_factor, Index m,
                       const Number *lambda, bool new_lambda, Index nele_hess, Index *iRow,
                       Index *jCol, Number *values) {
    (void)new_x;
    (void)new_lambda;
    return guarded([&] {
        if (n != static_cast<Index>(primal_vars_) ||
            m != static_cast<Index>(equal_cons_ + inequal_cons_) ||
            nele_hess != static_cast<Index>(hess_rows_.size())) {
            throw std::logic_error(fmt::format(
                "eval_h called with n={0}, m={1}, nele_hess={2}; expected n={3}, "
                "m={4}, nele_hess={5}",
                n, m, nele_hess, primal_vars_, equal_cons_ + inequal_cons_, hess_rows_.size()));
        }

        if (values == nullptr) {
            if (!hess_rows_.empty()) {
                std::copy(hess_rows_.begin(), hess_rows_.end(), iRow);
                std::copy(hess_cols_.begin(), hess_cols_.end(), jCol);
            }
            return;
        }
        if (!hess_rows_.empty()) {
            Eigen::Map<const Eigen::VectorXd> xv(x, primal_vars_);
            Eigen::Map<Eigen::VectorXd> out(values, static_cast<Eigen::Index>(hess_rows_.size()));
            const int rows = equal_cons_ + inequal_cons_;
            if (rows > 0) {
                Eigen::Map<const Eigen::VectorXd> lambdav(lambda, rows);
                nlp_->eval_hessian(xv, obj_factor, lambdav, out);
            } else {
                const Eigen::VectorXd lambdav;
                nlp_->eval_hessian(xv, obj_factor, lambdav, out);
            }
        }
    });
}

void TychoTNLP::finalize_solution(Ipopt::SolverReturn status, Index n, const Number *x,
                                  const Number *z_L, const Number *z_U, Index m, const Number *g,
                                  const Number *lambda, Number obj_value,
                                  const Ipopt::IpoptData *ip_data,
                                  Ipopt::IpoptCalculatedQuantities *ip_cq) {
    (void)status;
    (void)z_L;
    (void)z_U;
    (void)g;
    (void)ip_data;
    (void)ip_cq;

    finalize_called_ = true;
    (void)guarded([&] {
        if (x != nullptr && n == static_cast<Index>(primal_vars_)) {
            x_final_ = Eigen::Map<const Eigen::VectorXd>(x, primal_vars_);
        } else if (x != nullptr) {
            throw std::logic_error(
                fmt::format("finalize_solution called with n={0}, expected {1}", n, primal_vars_));
        }
        if (lambda != nullptr && m == static_cast<Index>(equal_cons_ + inequal_cons_)) {
            multipliers_received_ = true;
            // Same sign mapping as eval_h: no negation between the conventions.
            if (equal_cons_ > 0) {
                eq_lmults_final_ = Eigen::Map<const Eigen::VectorXd>(lambda, equal_cons_);
            }
            if (inequal_cons_ > 0) {
                iq_lmults_final_ =
                    Eigen::Map<const Eigen::VectorXd>(lambda + equal_cons_, inequal_cons_);
            }
        } else if (lambda != nullptr) {
            throw std::logic_error(fmt::format("finalize_solution called with m={0}, expected {1}",
                                               m, equal_cons_ + inequal_cons_));
        }
        obj_final_ = obj_value;
    });
}

// -----------------------------------------------------------------------------
// Backend entry points
// -----------------------------------------------------------------------------

namespace ipopt_backend {

bool available() { return true; }

IpoptSolveOutput solve(const std::shared_ptr<hven::Nlp> &nlp, int equality_rows,
                       const Eigen::VectorXd &x0,
                       const std::map<std::string, std::string> &ipopt_options,
                       const hven::IpmOptions &tolerance_baseline) {
    if (!nlp) {
        throw std::runtime_error(
            "no transcribed NLP; transcribe before dispatching a solve to the ipopt backend");
    }

    Ipopt::SmartPtr<TychoTNLP> adapter = new TychoTNLP(nlp, equality_rows, x0);

    Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
    Ipopt::SmartPtr<Ipopt::OptionsList> options = app->Options();

    // Matched-tolerance baseline: the same termination thresholds the built-in
    // solver would apply to this problem, so a backend comparison differs by
    // algorithm rather than by stopping rule.
    auto set_baseline_numeric = [&](const char *key, double value) {
        if (!options->SetNumericValue(key, value)) {
            throw std::runtime_error(
                fmt::format("Ipopt refused the baseline option '{0}' = {1}", key, value));
        }
    };
    auto set_baseline_integer = [&](const char *key, int value) {
        if (!options->SetIntegerValue(key, value)) {
            throw std::runtime_error(
                fmt::format("Ipopt refused the baseline option '{0}' = {1}", key, value));
        }
    };

    const long long raw_max_iter = static_cast<long long>(tolerance_baseline.common.max_iterations);
    const int max_iter = static_cast<int>(
        std::clamp<long long>(raw_max_iter, static_cast<long long>(std::numeric_limits<int>::min()),
                              static_cast<long long>(std::numeric_limits<int>::max())));

    set_baseline_numeric("tol", tolerance_baseline.common.optimality_tol);
    set_baseline_numeric("constr_viol_tol", tolerance_baseline.common.feasibility_tol);
    set_baseline_numeric("acceptable_tol",
                         tolerance_baseline.termination.acceptable_stationarity_tol);
    set_baseline_numeric("acceptable_constr_viol_tol",
                         std::max(tolerance_baseline.termination.acceptable_equality_tol,
                                  tolerance_baseline.termination.acceptable_inequality_tol));
    set_baseline_integer("max_iter", max_iter);
    set_baseline_integer("print_level", 0);
    // Banner suppression is an advanced Ipopt option; a build that does not
    // register it simply prints its banner.
    (void)options->SetStringValue("sb", "yes", true, true);

    for (const auto &[key, value] : ipopt_options) {
        apply_user_option(*app, key, value);
    }

    const Ipopt::ApplicationReturnStatus init_status = app->Initialize();
    if (init_status != Ipopt::Solve_Succeeded) {
        throw std::runtime_error(
            fmt::format("Ipopt initialization failed ({0}); check the options passed via "
                        "IpoptSolver::options()",
                        application_status_name(init_status)));
    }

    const auto wall_start = std::chrono::steady_clock::now();
    Ipopt::SmartPtr<Ipopt::TNLP> tnlp = Ipopt::GetRawPtr(adapter);
    const Ipopt::ApplicationReturnStatus status = app->OptimizeTNLP(tnlp);
    const double wall_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();

    if (!adapter->latched_error().empty()) {
        throw std::runtime_error(
            fmt::format("Ipopt run aborted by evaluation error: {0}", adapter->latched_error()));
    }

    const auto [normalized, solve_status] = normalize_status(status);
    const bool finalized = adapter->finalize_called();

    IpoptRunInfo info;
    info.ran_ = true;
    info.status_ = application_status_name(status);
    info.normalized_ = normalized;
    info.solve_status_ = solve_status;
    if (!finalized) {
        info.status_ += " (Ipopt delivered no solution)";
        info.normalized_ = "failed";
        info.solve_status_ = hven::SolveStatus::kNumericalError;
    }
    // Ipopt reports objective 0 and zero multipliers after an invalid number.
    info.objective_ = status == Ipopt::Invalid_Number_Detected
                          ? std::numeric_limits<double>::quiet_NaN()
                          : adapter->final_objective();
    info.wall_time_s_ = wall_time;
    info.multipliers_are_prices_ =
        finalized && adapter->multipliers_received() &&
        status != Ipopt::Infeasible_Problem_Detected && status != Ipopt::Restoration_Failed &&
        status != Ipopt::Invalid_Number_Detected;
    info.evaluation_errors_ = adapter->evaluation_errors();
    info.last_evaluation_error_ = adapter->last_evaluation_error();

    Ipopt::SmartPtr<Ipopt::SolveStatistics> stats = app->Statistics();
    if (Ipopt::IsValid(stats)) {
        info.iterations_ = stats->IterationCount();
        Ipopt::Number dual_inf = 0.0;
        Ipopt::Number constr_viol = 0.0;
        Ipopt::Number varbounds_viol = 0.0;
        Ipopt::Number complementarity = 0.0;
        Ipopt::Number kkt = 0.0;
        stats->Infeasibilities(dual_inf, constr_viol, varbounds_viol, complementarity, kkt);
        info.constraint_violation_ = constr_viol;
    } else {
        // An early abort leaves no statistics object; the iteration count keeps
        // its sentinel and the violation is measured directly at the iterate.
        try {
            info.constraint_violation_ = adapter->constraint_violation(adapter->solution());
        } catch (const hven::EvaluationError &) {
            info.constraint_violation_ = std::numeric_limits<double>::quiet_NaN();
        }
    }

    IpoptSolveOutput out;
    out.variables_ = adapter->solution();
    if (finalized) {
        out.eq_lmults_ = adapter->eq_lmults();
        out.iq_lmults_ = adapter->iq_lmults();
    }
    out.status_ = info.solve_status_;
    out.info_ = info;
    return out;
}

} // namespace ipopt_backend
} // namespace tycho::solvers
