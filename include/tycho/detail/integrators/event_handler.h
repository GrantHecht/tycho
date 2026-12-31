// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <hven/core/errors.h>

#include "tycho/detail/optimal_control/transcription/lgl_interp_functions.h"
#include "tycho/detail/optimal_control/transcription/lgl_interp_table.h"
#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/typedefs/eigen_types.h"
#include "tycho/detail/vf/type_erasure/generic_function.h"

namespace tycho::integrators {

using oc::InterpFunction;
using oc::LGLInterpTable;
using vf::GenericFunction;

/// Machine-precision floor on the event abscissa bracket width, applied on top
/// of the user's abscissa tolerance so bisection always terminates even at
/// abscissa_tol == 0 or at ephemeris-scale |t| (INTEGRATORS_REVIEW §3.2).
inline constexpr double kEventBracketRelTol = 16.0 * std::numeric_limits<double>::epsilon();

/// Named direction constants for EventPack::direction. Left as plain int to
/// preserve brace-init call-site syntax (`{gf, 0, 1}`) across C++ callers and
/// to let the nanobind tuple-based Python API pass through unchanged.
namespace event_direction {
/// @brief Falling-edge direction filter constant (-1).
inline constexpr int Falling = -1;
/// @brief Any-edge direction filter constant (0).
inline constexpr int Any = 0;
/// @brief Rising-edge direction filter constant (+1).
inline constexpr int Rising = 1;
} // namespace event_direction

/// Event spec: an event function, a direction filter, and a stop count.
///
/// `direction`: -1 (falling only), 0 (any crossing), +1 (rising only). See
///    `event_direction::Falling/Any/Rising`.
/// `stop_count`: 0 means "record crossings, never stop"; N > 0 means "stop
///    integration after the Nth recorded crossing".
///
/// The typed fields `direction_` and `stop_count_` are private; mutate via
/// the validating `set_direction` / `set_stop_count` setters or the 3-arg
/// constructor. Out-of-range values would silently coerce inside
/// `check_crossings` (direction sign-product check) and `find_events`
/// (size==stop comparator) — encapsulation closes that misuse path
/// structurally, so no integrate-entry re-validation is needed.
class EventPack {
  public:
    /// @brief The event-function VectorFunction (scalar output, any input size).
    GenericFunction<-1, 1> vf;

    EventPack() = default;
    /// @brief Constructs an EventPack from function, direction filter, and stop count.
    EventPack(GenericFunction<-1, 1> vf_, int direction_arg, int stop_count_arg)
        : vf(std::move(vf_)) {
        this->set_direction(direction_arg);
        this->set_stop_count(stop_count_arg);
    }

    /// @brief Returns the direction filter.
    int direction() const { return direction_; }
    /// @brief Returns the stop count.
    int stop_count() const { return stop_count_; }

    /// Throws std::invalid_argument if `d` is not in {-1, 0, +1}.
    void set_direction(int d) {
        if (!(d == -1 || d == 0 || d == 1)) {
            throw std::invalid_argument("EventPack: direction must be -1, 0, or +1; got " +
                                        std::to_string(d));
        }
        direction_ = d;
    }

    /// Throws std::invalid_argument if `s` is negative.
    void set_stop_count(int s) {
        if (s < 0) {
            throw std::invalid_argument("EventPack: stop_count must be >= 0; got " +
                                        std::to_string(s));
        }
        stop_count_ = s;
    }

  private:
    int direction_ = 0;
    int stop_count_ = 0;
};

/// @brief Internal helper that detects and refines event zero-crossings.
///
/// Provides static methods used by AdaptiveDriver and Integrator to detect
/// zero-crossings in event VectorFunctions during adaptive integration.
///
/// @note Limitations (INTEGRATORS_REVIEW §3.2):
///   - Direction filtering (`event_direction::Rising/Falling`) is applied in
///     integration-traversal order, not physical-time order. Under backward
///     integration (tf < t0) a physically-rising crossing is reported as
///     falling. Interpret the filter relative to traversal direction, or flip
///     it by sign(tf - t0).
///   - Only the endpoint sign product of each accepted step is inspected; an
///     even number of crossings inside a single accepted step is invisible
///     (no dense-output subsampling). Tighten tolerances / cap the step size
///     if sub-step crossings must be resolved.
struct EventHandler {

    /// @brief Alias for the integrators-namespace EventPack type.
    using EventPack = tycho::integrators::EventPack;

    /// Check for zero crossings between prev_vals and next_vals.
    /// Returns true if an event triggered a stop condition.
    template <class XState>
    static bool check_crossings(const std::vector<EventPack> &events,
                                const std::vector<Vector1<double>> &prev_vals,
                                std::vector<Vector1<double>> &next_vals, const XState &xnext,
                                int t_var, std::vector<std::vector<Eigen::Vector2d>> &eventtimes,
                                double t_prev) {
        bool eventbreak = false;
        for (int j = 0; j < static_cast<int>(events.size()); j++) {
            next_vals[j].setZero();
            events[j].vf.compute(xnext, next_vals[j]);

            double vprev = prev_vals[j][0];
            double vnext = next_vals[j][0];
            // Event VF output must be finite on finite states; otherwise
            // the sign comparison below silently drops the crossing under
            // IEEE 754 (NaN < 0 is false). Surface the failure immediately
            // with t/j context so the user can fix the event function.
            if (!std::isfinite(vnext) || !std::isfinite(vprev)) {
                throw hven::EvaluationError(
                    "Event function " + std::to_string(j) + " produced non-finite value at t=" +
                    std::to_string(static_cast<double>(xnext[t_var])) +
                    " (vprev=" + std::to_string(vprev) + ", vnext=" + std::to_string(vnext) +
                    "); event functions must be finite on finite states.");
            }
            int dir = events[j].direction();
            double vprod = vprev * vnext;

            // A crossing is either a strict sign flip across the interior
            // (vprod < 0) OR the next endpoint sitting exactly on zero while
            // the previous value was nonzero (INTEGRATORS_REVIEW §1.2). The
            // vprev != 0 guard means the *following* step (which sees
            // vprev == 0 at this same endpoint) does not double-count.
            bool crossing = (vprod < 0.0) || (vnext == 0.0 && vprev != 0.0);
            if (crossing) {
                // Classify direction by the approach: rising if the value came
                // up to/through zero (vnext > 0, or vnext == 0 from below),
                // falling if it came down. This makes the endpoint-zero case
                // filter correctly under Rising/Falling instead of being
                // silently dropped by the old `vnext > 0` / `vnext < 0` test.
                bool rising = (vnext > 0.0) || (vnext == 0.0 && vprev < 0.0);
                bool falling = (vnext < 0.0) || (vnext == 0.0 && vprev > 0.0);
                if ((dir > 0 && rising) || (dir < 0 && falling) || dir == 0) {
                    Eigen::Vector2d times;
                    times[0] = t_prev;
                    times[1] = xnext[t_var];
                    eventtimes[j].push_back(times);
                    int stop = events[j].stop_count();

                    if (stop != 0) {
                        if (static_cast<int>(eventtimes[j].size()) >= stop) {
                            eventbreak = true;
                        }
                    }
                }
            }
        }
        return eventbreak;
    }

    /// Refine event locations using bisection + Newton on an interpolation table.
    ///
    /// Returns a vector whose shape matches `eventtimes` exactly: for every
    /// crossing in `eventtimes[i]` there is a corresponding entry in
    /// `eventstates[i]`, either `std::optional<ODEState>` holding the refined
    /// state or `std::nullopt` if neither the fast bisect+Newton pass nor the
    /// wider-bracket retry could resolve the crossing. 1:1 alignment makes
    /// zip-iterating `eventtimes` against `eventstates` safe.
    ///
    /// `n_failed_refinements` is incremented once per unresolved crossing
    /// (i.e., per `std::nullopt` produced).
    template <class ODEState>
    static std::vector<std::vector<std::optional<ODEState>>>
    refine_events(std::shared_ptr<LGLInterpTable> tab, const std::vector<EventPack> &events,
                  const std::vector<std::vector<Eigen::Vector2d>> &eventtimes, int input_rows,
                  int max_iters, double residual_tol, double abscissa_tol,
                  int &n_failed_refinements) {

        Eigen::VectorXi vars;
        vars.setLinSpaced(input_rows, 0, input_rows - 1);
        InterpFunction<-1> tabfunc(tab, vars);

        Eigen::Matrix<double, 1, 1> x;
        Eigen::Matrix<double, 1, 1> fx;
        Eigen::Matrix<double, 1, 1> fl;
        Eigen::Matrix<double, 1, 1> jx;

        std::vector<std::vector<std::optional<ODEState>>> eventstates(events.size());

        for (int i = 0; i < static_cast<int>(events.size()); i++) {
            if (eventtimes[i].size() > 0) {
                auto func = events[i].vf.eval(tabfunc);

                auto newton = [&](auto x0) {
                    x[0] = x0;
                    for (int k = 0; k < max_iters; k++) {
                        fx.setZero();
                        jx.setZero();
                        func.compute_jacobian(x, fx, jx);
                        if (std::abs(fx[0]) < std::abs(residual_tol)) {
                            break;
                        }
                        // Guard against singular / non-finite Jacobian. Without
                        // NaN-ing x[0] here, break leaves x[0] at its pre-singular
                        // value — which can land inside the bracket and be
                        // indistinguishable from convergence at the bracket check
                        // below. Setting x[0] = NaN forces the bracket comparison
                        // (NaN > tlow, NaN < thigh both false under IEEE 754) into
                        // the wider-bracket retry deterministically, preserving
                        // the failure-counter contract.
                        if (!std::isfinite(jx[0]) || jx[0] == 0.0) {
                            x[0] = std::numeric_limits<double>::quiet_NaN();
                            break;
                        }
                        x[0] = x[0] - fx[0] / jx[0];
                    }
                    return x[0];
                };

                auto bisect = [&](auto tlow, auto thigh, int iters) {
                    // Mirror the Newton sentinel (see above): a non-finite
                    // event-function value at any sampled point poisons the
                    // sign check (NaN >= 0 and NaN <= 0 both false under IEEE
                    // 754, giving sgn == 0 for both endpoints; the loop then
                    // walks `tlow` up without narrowing and returns an
                    // in-bracket midpoint that can land near a spurious root).
                    // Return a NaN midpoint so the caller's bracket comparison
                    // falls into the wider-retry / std::nullopt path and the
                    // failure-counter contract is preserved.
                    auto nan_result = [&]() {
                        return std::array<double, 3>{std::numeric_limits<double>::quiet_NaN(), tlow,
                                                     thigh};
                    };

                    double tm = (tlow + thigh) / 2.0;
                    x[0] = tlow;
                    fl = func.compute(x);
                    if (!std::isfinite(fl[0])) {
                        return nan_result();
                    }
                    int sgnfl = (fl[0] >= 0) - (fl[0] <= 0);

                    x[0] = tm;
                    fx = func.compute(x);
                    if (!std::isfinite(fx[0])) {
                        return nan_result();
                    }
                    int sgnfx = (fx[0] >= 0) - (fx[0] <= 0);

                    for (int bi = 0; bi < iters; bi++) {
                        if (sgnfx == sgnfl) {
                            tlow = tm;
                            sgnfl = sgnfx;
                        } else {
                            thigh = tm;
                        }

                        tm = (tlow + thigh) / 2.0;
                        if ((thigh - tlow) / 2.0 <
                            std::max(std::abs(abscissa_tol),
                                     kEventBracketRelTol *
                                         std::max({std::abs(tlow), std::abs(thigh), 1.0})))
                            break;

                        x[0] = tm;
                        fx = func.compute(x);
                        if (!std::isfinite(fx[0])) {
                            return nan_result();
                        }
                        sgnfx = (fx[0] >= 0) - (fx[0] <= 0);
                    }

                    return std::array<double, 3>{tm, tlow, thigh};
                };

                // Run Newton from `tig` and accept only if the result is
                // both in-bracket AND satisfies the residual contract
                // |f(tevent)| <= residual_tol. The internal `newton` lambda
                // returns its last iterate on max_iters exhaustion without
                // checking |fx| <= residual_tol, so a slow-converging
                // iterate that happens to land in-bracket would otherwise be
                // silently accepted as the root and evade the
                // n_failed_refinements counter.
                auto refine_one = [&](double tig_candidate, double lo,
                                      double hi) -> std::optional<double> {
                    double tevent = newton(tig_candidate);
                    // Inclusive bracket (>=/<=): a root landing exactly on a
                    // bracket endpoint is legitimate — the §1.2 endpoint-crossing
                    // fix admits crossings whose value is exactly 0 at a step
                    // boundary, so the refined root can sit on lo/hi. The NaN
                    // sentinel still routes to retry (NaN >= lo is false).
                    if (!(tevent >= lo && tevent <= hi)) {
                        return std::nullopt;
                    }
                    x[0] = tevent;
                    auto fv = func.compute(x);
                    if (!std::isfinite(fv[0]) || std::abs(fv[0]) > residual_tol) {
                        return std::nullopt;
                    }
                    return tevent;
                };

                for (auto &eventtime : eventtimes[i]) {
                    double tlow = eventtime[0];
                    double thigh = eventtime[1];

                    if (thigh < tlow) {
                        std::swap(tlow, thigh);
                    }

                    auto res = bisect(tlow, thigh, 2);
                    double tlow2 = res[1];
                    double thigh2 = res[2];

                    auto refined = refine_one(res[0], tlow, thigh);
                    if (!refined) {
                        res = bisect(tlow2, thigh2, max_iters);
                        refined = refine_one(res[0], tlow, thigh);
                    }

                    if (refined) {
                        ODEState ei(input_rows);
                        ei.setZero();
                        tab->interpolate_ref(*refined, ei);
                        eventstates[i].emplace_back(std::move(ei));
                    } else {
                        // Neither the fast nor wide-bracket bisect+Newton
                        // retry could resolve this crossing. The slot is
                        // filled with std::nullopt to preserve 1:1
                        // alignment with eventtimes; the counter also
                        // increments for callers that summarise loss.
                        eventstates[i].emplace_back(std::nullopt);
                        ++n_failed_refinements;
                    }
                }
            }
        }

        return eventstates;
    }
};

} // namespace tycho::integrators
