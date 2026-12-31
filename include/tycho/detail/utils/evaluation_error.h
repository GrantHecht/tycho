// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// How a function says "I cannot be evaluated at this point". A solver treats
// hven::EvaluationError at a trial point as a rejected step; any other
// exception ends the solve and reaches the caller.

#pragma once

#include <cmath>
#include <exception>
#include <string>
#include <type_traits>

#include <Eigen/Core>
#include <hven/core/errors.h>

namespace tycho::utils {

/// @brief Throws hven::EvaluationError when a function's input holds a NaN or an infinity.
/// @param[in] x     Function input; its elements are doubles or arrays of lanes.
/// @param[in] name  Function name for the message.
template <class Derived>
inline void require_finite_input(const Eigen::MatrixBase<Derived> &x, const char *name) {
    using Scalar = typename Derived::Scalar;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        bool finite;
        if constexpr (std::is_floating_point_v<Scalar>) {
            finite = std::isfinite(x[i]);
        } else {
            finite = Scalar(x[i]).isFinite().all();
        }
        if (!finite) [[unlikely]] {
            throw hven::EvaluationError(std::string(name) + ": input " + std::to_string(i) +
                                        " is not finite");
        }
    }
}

/// @brief True when @p p holds an hven::EvaluationError.
inline bool is_evaluation_error(const std::exception_ptr &p) {
    if (!p) {
        return false;
    }
    try {
        std::rethrow_exception(p);
    } catch (const hven::EvaluationError &) {
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace tycho::utils
