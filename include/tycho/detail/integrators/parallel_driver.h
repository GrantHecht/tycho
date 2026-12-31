// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#pragma once

#include "tycho/detail/integrators/adaptive_driver.h"
#include "tycho/detail/integrators/error_norm.h"
#include "tycho/detail/integrators/event_handler.h"
#include "tycho/detail/integrators/initial_dt.h"
#include "tycho/detail/integrators/step_controller.h"
#include "tycho/detail/integrators/stepper.h"
#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/typedefs/eigen_types.h"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <hven/core/errors.h>

namespace tycho::integrators {

/// SIMD batch integration driver.
///
/// Mirrors AdaptiveDriver but drives `N` trajectories through a single
/// SuperScalar stepper, packing lanes into a width-`vsize` SIMD register.
/// Each lane carries its own ControllerVariant, accept/reject counters,
/// eventtimes, and storage vectors.
///
/// Template parameters:
///   Alg  — IVPAlg enum selecting the Butcher tableau
///   DODE — ODE type
///
/// Scalar is fixed to tycho::DefaultSuperScalar; the driver extracts per-lane
/// results at the scalar-double level for event detection, controller
/// evaluation, and storage. The internal stepper operates on SuperScalar.
///
/// Per-lane FSAL is threaded through the stepper's FSAL cache: before each
/// step the cache is seeded from xdotis[i] packed into SuperScalar via
/// seed_fsal(); after the step, f(xf) is extracted per-lane via peek_fsal()
/// back to xdotis[i] for accepted lanes only (rejected lanes keep their
/// pre-step xdotis, so the retry sees the correct f(xi)).
template <IVPAlg Alg, class DODE> class ParallelDriver {
  public:
    /// @internal
    /// @brief SIMD packet type for batch propagation.
    using SuperScalar = tycho::DefaultSuperScalar;
    /// @internal
    /// @brief Per-lane scalar ODE state.
    using ScalarState = typename DODE::template Input<double>;
    /// @internal
    /// @brief Per-lane scalar ODE derivative.
    using ScalarDeriv = typename DODE::template Output<double>;
    /// @internal
    /// @brief SIMD-packed ODE state.
    using SSState = typename DODE::template Input<SuperScalar>;
    /// @internal
    /// @brief SIMD-packed ODE derivative.
    using SSDeriv = typename DODE::template Output<SuperScalar>;
    /// @internal
    /// @brief Event specification type.
    using EventPack = typename EventHandler::EventPack;

    /// Per-lane output-side references and per-call storage flags. Groups
    /// the batch analogue of AdaptiveDriver::IO: per-trajectory counters,
    /// per-trajectory event times, and per-trajectory state/deriv
    /// trajectories. Reduces the public batch signature from 17 positional
    /// args to 9. The caller owns every referent.
    struct IO {
        /// @internal
        /// @brief Per-lane accept counters.
        std::vector<int> &nacc;
        /// @internal
        /// @brief Per-lane reject counters.
        std::vector<int> &nrej;
        /// @internal
        /// @brief Event specs (shared across all lanes).
        const std::vector<EventPack> &events;
        /// @internal
        /// @brief Per-lane per-event crossing brackets.
        std::vector<std::vector<std::vector<Eigen::Vector2d>>> &eventtimes_s;
        /// @internal
        /// @brief Whether to record state trajectory per lane.
        bool storestates;
        /// @internal
        /// @brief Whether to record derivative trajectory per lane.
        bool storederivs;
        /// @internal
        /// @brief Whether to record midpoint states per step.
        bool storemidpoints;
        /// @internal
        /// @brief Per-lane state trajectories.
        std::vector<std::vector<ScalarState>> &states_s;
        /// @internal
        /// @brief Per-lane derivative trajectories.
        std::vector<std::vector<ScalarDeriv>> &derivs_s;
    };

    /// Reset the SIMD stepper's FSAL cache. Call before the first integrate()
    /// following a state change that invalidates the cached f(x_prev).
    void reset_fsal() { stepper_.reset_fsal(); }

    /// Perform SIMD batch adaptive integration.
    ///
    /// Contract:
    ///   - `controllers`, `nacc`, `nrej`, `eventtimes_s`, `states_s`,
    ///     `derivs_s` must each have size == xs.size() and be pre-reset
    ///     by the caller.
    ///   - `abs_tols` and `rel_tols` share across all lanes (they apply
    ///     to the ODE state, not per-trajectory).
    ///   - Any lane with H == 0 is skipped (outputs populated up front)
    ///     and marked complete before the SIMD loop starts.
    ///   - NaN/Inf state or err_norm on any lane throws with the
    ///     trajectory index embedded in the diagnostic.
    ///
    /// Exception contract: on throw (NaN/Inf state, ODE callback exception,
    /// max_steps exceeded, etc.) the output containers (`nacc`, `nrej`,
    /// `eventtimes_s`, `states_s`, `derivs_s`) are in an indeterminate
    /// state — partial writes may be present on lanes that were mid-step
    /// when the throw occurred, while other lanes hold whatever the
    /// caller pre-reset them to. Callers must discard these containers on
    /// exception and not rely on lane-level partial output. Counters
    /// aggregated by Integrator::Batch*Writeback reflect the contents of
    /// the lane-counter vectors at unwind time and inherit the same
    /// "indeterminate" status.
    template <class ControlFn>
    std::vector<ScalarState>
    integrate(const DODE &ode, const std::vector<ScalarState> &xs, const Eigen::VectorXd &tfs,
              const AdaptiveConfig &cfg, const ScalarDeriv &abs_tols, const ScalarDeriv &rel_tols,
              std::vector<ControllerVariant> &controllers, IO io, ControlFn &&update_control) {

        std::vector<int> &nacc = io.nacc;
        std::vector<int> &nrej = io.nrej;
        const std::vector<EventPack> &events = io.events;
        std::vector<std::vector<std::vector<Eigen::Vector2d>>> &eventtimes_s = io.eventtimes_s;
        const bool storestates = io.storestates;
        const bool storederivs = io.storederivs;
        const bool storemidpoints = io.storemidpoints;
        std::vector<std::vector<ScalarState>> &states_s = io.states_s;
        std::vector<std::vector<ScalarDeriv>> &derivs_s = io.derivs_s;

        // Validate inputs first so failure paths leave the stepper unchanged.
        cfg.validate();

        if (xs.size() != static_cast<std::size_t>(tfs.size())) {
            throw std::invalid_argument(
                "ParallelDriver: initial-state and final-time vectors must match in size.");
        }
        if (xs.empty()) {
            throw std::invalid_argument("ParallelDriver: must supply at least one initial state.");
        }

        const int ntrajs = static_cast<int>(xs.size());

        if (static_cast<int>(controllers.size()) != ntrajs)
            throw std::invalid_argument(
                "ParallelDriver: controllers vector size must equal number of trajectories.");
        for (std::size_t i = 0; i < controllers.size(); ++i) {
            try {
                validate_controller(controllers[i]);
            } catch (const std::exception &e) {
                throw std::invalid_argument("ParallelDriver: controllers[" + std::to_string(i) +
                                            "]: " + e.what());
            }
        }
        if (static_cast<int>(nacc.size()) != ntrajs || static_cast<int>(nrej.size()) != ntrajs)
            throw std::invalid_argument(
                "ParallelDriver: nacc/nrej vector size must equal number of trajectories.");
        if (!events.empty() && static_cast<int>(eventtimes_s.size()) != ntrajs)
            throw std::invalid_argument(
                "ParallelDriver: eventtimes_s vector size must equal number of trajectories.");

        // After validation succeeds, invalidate any FSAL state left over from
        // a prior integrate() (including one that threw mid-step). The
        // per-pack seed/reset below handles intra-run FSAL correctness, but
        // the very first pack can still observe stale cross-call state.
        stepper_.reset_fsal();
        if (storestates) {
            if (static_cast<int>(states_s.size()) != ntrajs)
                throw std::invalid_argument(
                    "ParallelDriver: states_s vector size must equal number of trajectories.");
            if (storederivs && static_cast<int>(derivs_s.size()) != ntrajs)
                throw std::invalid_argument(
                    "ParallelDriver: derivs_s vector size must equal number of trajectories.");
        }

        // Joint tolerance invariant.
        if (cfg.adaptive) {
            if (rel_tols.size() != abs_tols.size()) {
                throw std::logic_error("ParallelDriver: abs_tols/rel_tols size mismatch.");
            }
            for (Eigen::Index i = 0; i < abs_tols.size(); ++i) {
                if (!(abs_tols[i] + rel_tols[i] > 0.0)) {
                    throw std::invalid_argument("ParallelDriver: tolerance component " +
                                                std::to_string(i) + " has abs_tol + rel_tol <= 0.");
                }
            }
        }

        Eigen::VectorXd hs(ntrajs);
        Eigen::VectorXd h_spans(ntrajs);
        std::vector<ScalarState> xis = xs;
        std::vector<ScalarDeriv> xdotis(ntrajs);

        std::vector<std::vector<Vector1<double>>> prev_event_vals_s(ntrajs);
        std::vector<std::vector<Vector1<double>>> next_event_vals_s(ntrajs);

        // Per-lane initialization: initial-dt, tolerance validation, event
        // value seeding, storestates preamble, zero-interval short-circuit.
        for (int i = 0; i < ntrajs; ++i) {
            if (xis[i].size() != ode.input_rows()) {
                throw std::invalid_argument(
                    "ParallelDriver: incorrectly sized input state on lane " + std::to_string(i));
            }
            // Reject non-finite tf / x0 up front (INTEGRATORS_REVIEW §1.5).
            if (!std::isfinite(tfs[i])) {
                throw std::invalid_argument("ParallelDriver: tf on lane " + std::to_string(i) +
                                            " is not finite.");
            }
            for (int k = 0; k < ode.input_rows(); ++k) {
                if (!std::isfinite(static_cast<double>(xis[i][k]))) {
                    throw std::invalid_argument("ParallelDriver: initial state component " +
                                                std::to_string(k) + " on lane " +
                                                std::to_string(i) + " is not finite.");
                }
            }
            update_control(xis[i]);

            double t0 = xis[i][ode.t_var()];
            h_spans[i] = tfs[i] - t0;

            // Compute the nominal step count in double and clamp to max_steps
            // before any int cast / reserve (INTEGRATORS_REVIEW §1.4).
            int numsteps;
            if (h_spans[i] == 0.0) {
                hs[i] = 0.0;
                numsteps = 1;
            } else if (cfg.adaptive && cfg.use_hairer_wanner_initdt) {
                hs[i] = estimate_initial_dt(ode, xis[i], tfs[i], abs_tols, rel_tols,
                                            cfg.error_order, cfg.error_norm_type);
                double hh = std::abs(hs[i]);
                double nominal = std::abs(h_spans[i]) / (hh == 0.0 ? 1.0 : hh);
                numsteps = std::max(
                    1, static_cast<int>(std::min(nominal, static_cast<double>(cfg.max_steps))));
            } else {
                double nominal = std::abs(h_spans[i] / cfg.def_step_size) + 1.0;
                numsteps = std::max(
                    1, static_cast<int>(std::min(nominal, static_cast<double>(cfg.max_steps))));
                // h from the UNCLAMPED nominal so fixed-step resolution matches
                // def_step_size; only the reserve count (numsteps) is clamped.
                hs[i] = 0.9 * (h_spans[i] / nominal);
            }

            xdotis[i].resize(ode.output_rows());
            xdotis[i].setZero();
            ode.compute(xis[i], xdotis[i]);

            prev_event_vals_s[i].resize(events.size());
            next_event_vals_s[i].resize(events.size());
            for (std::size_t j = 0; j < events.size(); ++j) {
                prev_event_vals_s[i][j].setZero();
                next_event_vals_s[i][j].setZero();
                if (events[j].vf.input_rows() != ode.input_rows()) {
                    throw std::invalid_argument(
                        "ParallelDriver: event function input size mismatch.");
                }
                events[j].vf.compute(xis[i], prev_event_vals_s[i][j]);
            }
            if (!events.empty()) {
                eventtimes_s[i].resize(events.size());
                // Clear any stale crossings from a reused buffer; the IO
                // contract treats eventtimes_s as caller-owned storage.
                for (auto &v : eventtimes_s[i])
                    v.clear();
            }

            if (storestates) {
                states_s[i].resize(0);
                derivs_s[i].resize(0);
                if (storemidpoints) {
                    states_s[i].reserve(numsteps * 2 + 2);
                    if (storederivs)
                        derivs_s[i].reserve(numsteps * 2 + 2);
                } else {
                    states_s[i].reserve(numsteps + 2);
                    if (storederivs)
                        derivs_s[i].reserve(numsteps + 2);
                }
                states_s[i].push_back(xis[i]);
                if (storederivs)
                    derivs_s[i].push_back(xdotis[i]);

                // Zero-interval lane: emulate the loop's push pattern here
                // and mark the lane complete before the SIMD loop starts.
                if (h_spans[i] == 0.0) {
                    if (storemidpoints) {
                        states_s[i].push_back(xis[i]);
                        if (storederivs)
                            derivs_s[i].push_back(xdotis[i]);
                    }
                    states_s[i].push_back(xis[i]);
                    if (storederivs)
                        derivs_s[i].push_back(xdotis[i]);
                }
            }
        }

        std::vector<bool> continueloops(ntrajs, true);
        for (int i = 0; i < ntrajs; ++i) {
            if (h_spans[i] == 0.0)
                continueloops[i] = false;
        }

        SSState xi_ss(ode.input_rows());
        SSState xnext_ss(ode.input_rows());
        SSState xnext_est_ss(ode.input_rows());
        SSState xnext_mid_ss(ode.input_rows());
        SSDeriv xdotnext_ss(ode.output_rows());
        SuperScalar tnext_ss;

        ScalarState xnext(ode.input_rows());
        ScalarState xnext_mid(ode.input_rows());
        ScalarDeriv xdotnext(ode.output_rows());
        ScalarState xnext_est_lane(ode.input_rows());

        int numrunning = 0;
        int lastrunning = -1;
        for (int i = 0; i < ntrajs; ++i) {
            if (continueloops[i]) {
                numrunning++;
                lastrunning = i;
            }
        }

        // Pad unused SIMD slots with lane-0 data (harmless — only V<Vmax is
        // read out).
        if (ntrajs < SuperScalar::SizeAtCompileTime) {
            for (int V = 0; V < SuperScalar::SizeAtCompileTime; ++V) {
                for (int k = 0; k < ode.input_rows(); ++k) {
                    xi_ss[k][V] = xis[0][k];
                }
                for (int k = 0; k < ode.output_rows(); ++k) {
                    xdotnext_ss[k][V] = xdotis[0][k];
                }
            }
        }

        while (numrunning > 0) {
            // Per-lane max_steps guard — name the offending trajectory so
            // users can localize a runaway lane without waiting for the whole
            // batch to exhaust its budget.
            for (int i = 0; i < ntrajs; ++i) {
                if (continueloops[i] &&
                    static_cast<long long>(nacc[i]) + nrej[i] >= cfg.max_steps) {
                    throw hven::EvaluationError(
                        "ParallelDriver: trajectory " + std::to_string(i) +
                        " exceeded max_steps (" + std::to_string(cfg.max_steps) +
                        ") before reaching tf; the adaptive controller for this lane may "
                        "be stuck in a rejection loop, or a fixed-step run requested more "
                        "steps than the cap allows.");
                }
            }

            std::array<int, SuperScalar::SizeAtCompileTime> idxs;
            int V = 0;

            for (int i = 0; i < ntrajs; ++i) {
                if (!continueloops[i])
                    continue;

                double tnext = xis[i][ode.t_var()] + hs[i];
                if (h_spans[i] > 0.0) {
                    if ((tnext - tfs[i]) >= 0.0) {
                        hs[i] = tfs[i] - xis[i][ode.t_var()];
                        tnext = tfs[i];
                        continueloops[i] = false;
                    }
                } else {
                    if ((tnext - tfs[i]) <= 0.0) {
                        hs[i] = tfs[i] - xis[i][ode.t_var()];
                        tnext = tfs[i];
                        continueloops[i] = false;
                    }
                }

                // Zero-progress stall — diagnostic parity with AdaptiveDriver
                // (§3.3). hs[i] has shrunk below the ULP of t, so tnext = t + h
                // rounds back to t and the SIMD step would run with an effective
                // h == 0: FSAL/LastStageIsFxf methods poison the 1/h FSAL cache (a
                // later, ODE-blaming "non-finite state" throw one step on),
                // non-FSAL methods silently make no progress. Two causes reach
                // here: large |t| (h < ULP(t)) or the non-finite reject-and-shrink
                // path driving h to underflow on a lane whose state does not
                // resolve under step reduction. Throw here with the same specific
                // message regardless of method family. Fires only on genuine
                // underflow (the final clamped step above sets continueloops[i] =
                // false).
                if (continueloops[i] && tnext == xis[i][ode.t_var()]) {
                    throw hven::EvaluationError(
                        "ParallelDriver: step size underflowed to zero on trajectory " +
                        std::to_string(i) +
                        " (tnext rounds back to t — no progress possible). Either |t| is too large "
                        "for the step resolution, or the state repeatedly produced non-finite "
                        "(NaN/Inf) derivatives that did not resolve under step reduction (a "
                        "singularity). max_steps=" +
                        std::to_string(cfg.max_steps) +
                        ". Rescale the independent variable, loosen tolerances, or check the "
                        "dynamics for singularities.");
                }

                for (int k = 0; k < ode.input_rows(); ++k) {
                    xi_ss[k][V] = xis[i][k];
                }
                for (int k = 0; k < ode.output_rows(); ++k) {
                    xdotnext_ss[k][V] = xdotis[i][k];
                }
                idxs[V] = i;
                tnext_ss[V] = tnext;
                V++;

                int Vmax = (i == lastrunning) && V != SuperScalar::SizeAtCompileTime
                               ? V
                               : SuperScalar::SizeAtCompileTime;

                if (V == Vmax) {
                    V = 0;
                    xnext_ss.setZero();
                    xnext_est_ss.setZero();
                    xnext_mid_ss.setZero();

                    // Pad unused SIMD lanes [Vmax, width) with lane-0-of-pack
                    // data — state rows AND the target-time slot — so pad lanes
                    // compute a valid, nonzero h. Otherwise the unwritten
                    // tnext_ss pad slot leaves h = tnext - t0 = 0 when lane-0's
                    // t0 == 0, giving Inf/NaN via the 1/h FSAL scaling
                    // (INTEGRATORS_REVIEW §3.4). Lane-local today, but a latent
                    // trap if an ODE body couples lanes.
                    for (int Vp = Vmax; Vp < SuperScalar::SizeAtCompileTime; ++Vp) {
                        for (int k = 0; k < ode.input_rows(); ++k)
                            xi_ss[k][Vp] = xi_ss[k][0];
                        for (int k = 0; k < ode.output_rows(); ++k)
                            xdotnext_ss[k][Vp] = xdotnext_ss[k][0];
                        tnext_ss[Vp] = tnext_ss[0];
                    }

                    // Seed FSAL only for methods where Stepper actually updates
                    // k_fsal_ post-step (FSAL or LastStageIsFxf). For methods
                    // without either — Vern7/8/9 — seed-based reuse would
                    // silently use stale f(x_prev) on subsequent steps because
                    // Stepper leaves k_fsal_ unchanged when compute_midpoint
                    // is false. Force fresh compute in that case.
                    constexpr bool method_does_fsal =
                        RKCoeffs<Alg>::FSAL || RKCoeffs<Alg>::LastStageIsFxf;
                    if constexpr (method_does_fsal) {
                        stepper_.seed_fsal(xdotnext_ss);
                    } else {
                        stepper_.reset_fsal();
                    }

                    if (storemidpoints || storederivs) {
                        stepper_.template step<true>(ode, xi_ss, tnext_ss, xnext_ss, xnext_est_ss,
                                                     xnext_mid_ss, update_control);
                    } else {
                        stepper_.template step<false>(ode, xi_ss, tnext_ss, xnext_ss, xnext_est_ss,
                                                      xnext_mid_ss, update_control);
                    }

                    // Extract f(xf) back to xdotnext_ss so accepted FSAL
                    // lanes propagate f(xf) into the next step's k[0] and
                    // storederivs callers see the per-step derivative. Both
                    // branches satisfy peek_fsal's freshness precondition
                    // (peek_fresh_ == true): FSAL/LastStageIsFxf methods
                    // populate k_fsal_ on every step regardless of
                    // ComputeMidpoint, while non-FSAL methods need
                    // step<true>() — guaranteed in the storederivs branch
                    // below by the (storemidpoints||storederivs) disjunction
                    // that drives the step<true>() dispatch.
                    if constexpr (method_does_fsal) {
                        xdotnext_ss = stepper_.peek_fsal();
                    } else if (storederivs) {
                        xdotnext_ss = stepper_.peek_fsal();
                    }

                    for (int V2 = 0; V2 < Vmax; ++V2) {
                        int itmp = idxs[V2];

                        for (int k = 0; k < ode.input_rows(); ++k) {
                            xnext[k] = xnext_ss[k][V2];
                            xnext_mid[k] = xnext_mid_ss[k][V2];
                            xnext_est_lane[k] = xnext_est_ss[k][V2];
                        }
                        for (int k = 0; k < ode.output_rows(); ++k) {
                            xdotnext[k] = xdotnext_ss[k][V2];
                        }

                        if (cfg.adaptive) {
                            double h_lane = hs[itmp];
                            auto u_x_vars = ode.x_vars();
                            auto utilde = xnext.head(u_x_vars) - xnext_est_lane.head(u_x_vars);
                            auto res = scaled_residuals(utilde, xis[itmp].head(u_x_vars),
                                                        xnext.head(u_x_vars), abs_tols, rel_tols);
                            double err_norm = error_norm(res, cfg.error_norm_type);

                            // Non-finite err_norm (NaN/Inf from xnext, xnext_est,
                            // or the residual — one scalar isfinite subsumes both
                            // xnext and xnext_est): reject this lane's step and
                            // shrink its h, then retry — do NOT throw. Mirrors
                            // OrdinaryDiffEq (EEst == NaN fails EEst <= 1 -> reject)
                            // and the scalar AdaptiveDriver: an over-large step
                            // into a stiff/near-singular region can resolve at
                            // smaller h, so a multiple-shooting iterate of the solver
                            // recovers instead of aborting the whole batch. The
                            // controller cannot derive a growth factor from a
                            // non-finite EEst, so shrink by kNonfiniteStepShrink;
                            // a genuinely unintegrable lane still terminates via
                            // the per-lane stall/max_steps guards.
                            if (!std::isfinite(err_norm)) {
                                // No explicit FSAL un-poisoning is needed here. The
                                // retry re-packs this lane from xdotis[itmp] (top of
                                // loop, before seed_fsal), and xdotis is written only
                                // on an accepted step (below), so on a reject it still
                                // holds the finite f(xi) from the last accepted step.
                                // The NaN that peek_fsal wrote into xdotnext_ss on the
                                // bad step is fully overwritten from xdotis before the
                                // next seed_fsal, so the shrunk retry starts from a
                                // clean stage-0 without any per-lane recompute. (A
                                // genuinely persistent singularity leaves xis[itmp]
                                // and its derivative unable to resolve under shrink and
                                // terminates via the per-lane stall/max_steps guards.)
                                hs[itmp] *= kNonfiniteStepShrink;
                                nrej[itmp]++;
                                continueloops[itmp] = true;
                                continue;
                            }

                            // err_norm catches NaN that flows through xnext or
                            // xnext_est, but xnext_mid is computed from a
                            // different stage combination (extra-stage
                            // interpolant on Vern7/8/9) and can carry NaN while
                            // the embedded pair stays finite. Treat a non-finite
                            // midpoint the same way — reject and shrink — when
                            // storemidpoints will push it into user storage.
                            if (storemidpoints &&
                                !xnext_mid.head(ode.x_vars()).allFinite()) {
                                hs[itmp] *= kNonfiniteStepShrink;
                                nrej[itmp]++;
                                continueloops[itmp] = true;
                                continue;
                            }

                            auto outcome = update_controller(controllers[itmp], h_lane, err_norm,
                                                             cfg.error_order, nacc[itmp]);
                            double hnext = outcome.dt_new;

                            // First accepted step is exempt from the max_step_change
                            // clamp — OrdinaryDiffEq's qmax_first_step deliberately
                            // lets a conservative Hairer-Wanner initial dt grow
                            // quickly, and this Tycho-only clamp would otherwise cap
                            // that first-step growth (nacc[itmp] is the count of
                            // *previously* accepted steps, so == 0 is the first step).
                            if (nacc[itmp] == 0)
                                h_lane = hnext;
                            else if (hnext / h_lane > cfg.max_step_change)
                                h_lane *= cfg.max_step_change;
                            else if (hnext / h_lane < 1.0 / cfg.max_step_change)
                                h_lane /= cfg.max_step_change;
                            else
                                h_lane = hnext;
                            hs[itmp] = h_lane;

                            if (!outcome.accepted) {
                                nrej[itmp]++;
                                continueloops[itmp] = true;
                                continue;
                            }
                            nacc[itmp]++;
                        } else {
                            // Fixed-step path: no err_norm, so check xnext
                            // directly for this lane.
                            check_state_finite_or_throw(xnext.head(ode.x_vars()),
                                                        xis[itmp][ode.t_var()], hs[itmp],
                                                        "ParallelDriver::stepper.step", itmp);
                            // xnext_mid is consumed by user storage when
                            // storemidpoints, so a NaN there silently corrupts
                            // output. The xnext check above does not cover it.
                            if (storemidpoints) {
                                check_state_finite_or_throw(
                                    xnext_mid.head(ode.x_vars()), xis[itmp][ode.t_var()], hs[itmp],
                                    "ParallelDriver::stepper.step (midpoint)", itmp);
                            }
                            // Count each fixed step toward this lane's max_steps
                            // cap (mirrors AdaptiveDriver): fixed-step mode takes
                            // no rejections, so without this the per-lane guard
                            // never fires and an oversized fixed-step request
                            // grinds out its full nominal count instead of
                            // throwing promptly.
                            nacc[itmp]++;
                        }

                        bool eventbreak = false;
                        if (!events.empty()) {
                            eventbreak = EventHandler::check_crossings(
                                events, prev_event_vals_s[itmp], next_event_vals_s[itmp], xnext,
                                ode.t_var(), eventtimes_s[itmp], xis[itmp][ode.t_var()]);
                        }

                        xis[itmp] = xnext;
                        // Only update xdotis when xdotnext actually carries a
                        // post-step f(xnext): FSAL methods refresh xdotnext_ss
                        // via peek_fsal, and storederivs forces the same path.
                        // For !FSAL && !storederivs (e.g. Vern*) the xdotnext
                        // slot is the pre-step seed, so writing it back is
                        // misleading. Today nothing downstream consumes xdotis
                        // on that path, but the guard makes the contract local.
                        if constexpr (method_does_fsal) {
                            xdotis[itmp] = xdotnext;
                        } else if (storederivs) {
                            xdotis[itmp] = xdotnext;
                        }
                        prev_event_vals_s[itmp] = next_event_vals_s[itmp];

                        if (storestates) {
                            if (storemidpoints) {
                                states_s[itmp].push_back(xnext_mid);
                                if (storederivs) {
                                    ScalarDeriv xdot_mid(ode.output_rows());
                                    xdot_mid.setZero();
                                    ode.compute(xnext_mid, xdot_mid);
                                    // Guard xdot_mid against ODE singularity at
                                    // a finite midpoint state (e.g. 1/r dynamics
                                    // whose midpoint reconstruction lands near
                                    // r=0) before pushing into the user buffer.
                                    check_state_finite_or_throw(
                                        xdot_mid.head(ode.x_vars()), xis[itmp][ode.t_var()],
                                        hs[itmp], "ParallelDriver::stepper.step (midpoint deriv)",
                                        itmp);
                                    derivs_s[itmp].push_back(xdot_mid);
                                }
                            }
                            states_s[itmp].push_back(xis[itmp]);
                            if (storederivs)
                                derivs_s[itmp].push_back(xdotis[itmp]);
                        }

                        if (eventbreak)
                            continueloops[itmp] = false;
                    }
                }
            }

            numrunning = 0;
            lastrunning = -1;
            for (int i = 0; i < ntrajs; ++i) {
                if (continueloops[i]) {
                    numrunning++;
                    lastrunning = i;
                }
            }
        }

        return xis;
    }

  private:
    Stepper<Alg, DODE, SuperScalar> stepper_;
};

} // namespace tycho::integrators
