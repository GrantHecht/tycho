// =============================================================================
// Originally from ASSET (AlabamaASRL/asset_asrl)
// Copyright 2020-present The University of Alabama-Astrodynamics and Space
//   Research Lab. Licensed under the Apache License, Version 2.0
// License: notices/asset-apache2.txt.
// Source: https://github.com/AlabamaASRL/asset_asrl
// Original Developer: James B. Pezent
//
// Modifications in Tycho (Copyright 2026-present Grant R. Hecht,
//   Apache 2.0 — see LICENSE.txt):
//   - Namespace renamed: asset -> tycho (with sub-namespaces tycho::vf, tycho::oc, etc.)
//   - Python binding methods moved to src/bindings/ (nanobind)
// =============================================================================

#pragma once
#include "tycho/detail/astro/kepler/kepler_lcd_iterate.h"
#include "tycho/vector_functions.h"
#include <type_traits>

namespace tycho::astro {

// Import cross-namespace types from vf and utils.
using utils::SZ_SUM;
using vf::Arguments;
using vf::CMatRef;
using vf::Constant;
using vf::CVecRef;
using vf::DenseDerivativeMode;
using vf::GenericFunction;
using vf::IfElseFunction;
using vf::MatRef;
using vf::VecRef;
using vf::VectorExpression;
using vf::VectorFunction;

// kepler_nan_value<Scalar>() is the LCD/IFT NaN-poison primitive (see
// kepler_lcd_iterate.h) — reused here so the hyperbolic Newton solves below
// poison their output via the exact same mechanism/constant as the rest of
// the Kepler subsystem on non-convergence.
using detail::kepler_nan_value;

namespace detail {

/// @internal
/// @brief Threshold-hybrid starter for the elliptic Kepler equation: naive
/// E0 = M at low-to-moderate eccentricity, Markley (1995) cubic starter above.
///
/// Returns an initial guess E0 for Newton's iteration on M = E - e·sin(E).
///
/// **Low/moderate e (e < kMarkleySeedThreshold = 0.9):** returns E0 = M, the
/// historical seed, bit-identical in value and cost to the pre-PR8 baseline. A
/// dense probe (e ∈ [0.5, 0.995] step 0.005 × dense M grid, both normal and
/// fast-math builds) shows the E = M seed never diverges below e = 0.975, so
/// 0.9 leaves a comfortable safety margin while keeping the starter free on
/// the nominal-eccentricity fast path (an unconditional Markley starter
/// regressed the LEO-fixture Kepler benches by ~22%; this branch predicts
/// perfectly at fixed-e call sites).
///
/// **High e (e >= 0.9):** returns the Markley cubic starter, derived from the
/// exact Cardano solution of the depressed cubic obtained by truncating
/// Kepler's equation near periapsis, so it tracks the true root even in the
/// doubly-singular near-parabolic corner (e -> 1⁻, M -> 0) where the naive
/// E0 = M seed lands far from the root and the Newton iterate leaves the basin
/// of convergence. Mean anomaly is first reduced to [-π, π] (Kepler's equation
/// is 2π-periodic: E(M + 2π·n) = E(M) + 2π·n) and the shift re-applied to the
/// result, so the seed is valid for any finite M.
///
/// Fed as the seed into the existing Newton loop (which supplies the iterative
/// refinement in place of Markley's own fifth-order correction step); the loop,
/// its step-size convergence test, and its NaN-poison guard are unchanged. A
/// grid probe (PR8 amendment) confirms the hybrid closes the near-parabolic
/// divergence band the E = M seed suffered: every previously-divergent cell
/// down to e = 1 − 1e-9, M = 1e-8 now converges (Markley-seeded cells in ≤ 3
/// Newton steps; ≤ 5 across the whole grid including the E0 = M cells), with
/// zero previously-convergent cells lost.
///
/// Reference: Markley, F.L., "Kepler Equation Solver", Celestial Mechanics and
/// Dynamical Astronomy 63 (1995) 101-111 (starter, Eqs. 19-20).
/// @endinternal
template <class Scalar> inline Scalar elliptic_kepler_seed(Scalar e, Scalar M) {
    using std::abs;
    using std::floor;
    using std::max;
    using std::pow;
    using std::sqrt;
    const double PI = 3.14159265358979;

    // Below this eccentricity the naive E0 = M seed is provably safe (dense
    // probe: no divergence anywhere below e = 0.975) and free — keep the
    // nominal fast path bit-identical to the pre-PR8 baseline in both cost
    // and convergence (bench-neutrality requirement).
    constexpr double kMarkleySeedThreshold = 0.9;
    if (e < Scalar(kMarkleySeedThreshold)) {
        return M;
    }

    // Reduce M to [-π, π]; the 2π·n shift is re-applied to the starter below.
    Scalar n = floor(M / (2.0 * PI) + 0.5);
    Scalar Mr = M - 2.0 * PI * n;
    Scalar s = Mr < 0 ? Scalar(-1.0) : Scalar(1.0);
    Scalar Ma = abs(Mr); // |M| in [0, π]
    if (Ma == Scalar(0.0)) {
        return 2.0 * PI * n; // exact root E = 2π·n at M = 2π·n
    }

    Scalar alpha = (3.0 * PI * PI + 1.6 * PI * (PI - Ma) / (1.0 + e)) / (PI * PI - 6.0);
    Scalar d = 3.0 * (1.0 - e) + alpha * e;
    Scalar q = 2.0 * alpha * d * (1.0 - e) - Ma * Ma;
    Scalar r = 3.0 * alpha * d * (d - 1.0 + e) * Ma + Ma * Ma * Ma;
    // q³ + r² is the Cardano discriminant of the truncated-Kepler cubic; it is
    // >= 0 by construction (the cubic has a single real root), but clamp at 0 so
    // a fast-math round-to-tiny-negative cannot turn sqrt into a spurious NaN
    // seed (which would poison an otherwise-convergent near-parabolic state).
    Scalar disc = max(Scalar(0.0), q * q * q + r * r);
    Scalar w = pow(abs(r) + sqrt(disc), 2.0 / 3.0);
    Scalar E1 = (2.0 * r * w / (w * w + w * q + q * q) + Ma) / d;
    return s * E1 + 2.0 * PI * n;
}

/// @internal
/// @brief Limit an acos() argument to [-1, 1] while preserving NaN.
///
/// Supports floating-point scalars and fixed-size Eigen lane arrays. Values
/// outside [-1, 1] are clipped per lane; NaN lanes remain NaN.
/// @endinternal
template <class Scalar> inline Scalar clamp_acos_arg(Scalar x) {
    if constexpr (std::is_floating_point_v<Scalar>) {
        if (x > Scalar(1)) {
            return Scalar(1);
        }
        if (x < Scalar(-1)) {
            return Scalar(-1);
        }
        return x;
    } else {
        Scalar y = x;
        for (int i = 0; i < Scalar::SizeAtCompileTime; ++i) {
            if (x[i] > 1.0) {
                y[i] = 1.0;
            } else if (x[i] < -1.0) {
                y[i] = -1.0;
            }
        }
        return y;
    }
}

} // namespace detail

////////////////////////////////////////////////////////////////////////////////////////
////////////////////              Conversions                  /////////////////////////
////////////////////////////////////////////////////////////////////////////////////////

/// @brief Convert classical orbital elements to Cartesian state.
///
/// Solves Kepler's equation via Newton iteration (elliptic) or the hyperbolic
/// analogue to find eccentric/hyperbolic anomaly, then rotates to the inertial
/// frame via the Euler-angle sequence (Omega, i, omega).
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param oelems Six classical elements [a, e, i, Omega, omega, M] (semi-major axis,
///               eccentricity, inclination, RAAN, argument of perigee, mean anomaly).
///               For hyperbolic orbits (e > 1), a < 0 by convention, and M is the
///               hyperbolic mean anomaly (M = e·sinh(H) − H).
/// @param mu     Gravitational parameter (km³/s² or consistent units).
/// @return Six Cartesian state [rx, ry, rz, vx, vy, vz].
/// @warning Elliptic branch (e < 1): the Newton iteration on E is seeded with a
///          threshold-hybrid starter (detail::elliptic_kepler_seed — E0 = M
///          below e = 0.9, Markley (1995) cubic starter above), runs at most
///          MAXITERS_ELLIPTIC=17 steps, and tests convergence on the Newton
///          step (|dE| < TOL, 1e-12) — the same step-size convention as the
///          hyperbolic branch below and kepler_lcd_iterate. On non-convergence
///          the whole output is NaN-poisoned via kepler_nan_value<Scalar>(),
///          rather than silently returning an under-converged state (OC review
///          §1.14). The Markley starter is derived from the exact cubic
///          approximation of Kepler's equation near periapsis, so it tracks the
///          true root even in the near-parabolic (e → 1⁻), small-|M| corner
///          where the former E = M seed left the Newton basin (the `1 - e·cosE`
///          denominator shrinks near E ≈ 0): a grid probe (PR8 amendment)
///          confirms every previously-divergent near-parabolic cell down to
///          e = 1 − 1e-9, M = 1e-8 now converges — in ≤ 3 iterations — closing
///          the knife-edge divergence band the E = M seed suffered. Below the
///          e = 0.9 threshold the seed, cost, and convergence behavior are
///          bit-identical to the historical E = M baseline (the E = M seed is
///          probe-verified divergence-free below e = 0.975).
///          MAXITERS_ELLIPTIC = 17 is retained though the worst-case convergent
///          input now needs only ~5 steps (deliberately generous); the poison
///          path remains as a guard for degenerate/non-finite inputs.
/// @warning Hyperbolic branch (e > 1): converges via an asinh(M/e) seed and a
///          step-size (|dH| < TOL) test over MAXITERS=15 steps, NaN-poisoning
///          the whole output on non-convergence (incl. sinh/cosh overflow).
///          Genuinely non-convergent near-parabolic orbits (e → 1⁺) can still
///          diverge and NaN-poison; a Barker-style seed for the near-parabolic
///          regime is a potential future enhancement, not currently
///          implemented.
template <class Scalar>
Vector6<Scalar> classic_to_cartesian(const Vector6<Scalar> &oelems, Scalar mu) {
    using std::abs;

    const int MAXITERS = 15;
    const double TOL = 1.0e-12;
    const double PI = 3.14159265358979;

    Scalar a = oelems[0];
    Scalar e = oelems[1];
    Scalar i = oelems[2];
    Scalar Omega = oelems[3];
    Scalar w = oelems[4];
    Scalar M = oelems[5];

    // Calc Eccentric anomally

    Scalar x, y, vx, vy;

    if (e < 1.0) { // Elliptic
        // Threshold-hybrid seed (detail::elliptic_kepler_seed): E0 = M below
        // e = 0.9 (bit-identical to the historical baseline, free), Markley
        // (1995) cubic starter above — it tracks the true root even in the
        // near-parabolic (e -> 1-) small-|M| corner where E = M left the
        // Newton basin, so every convergent input now needs <= 5 steps (probe,
        // PR8 amendment). MAXITERS_ELLIPTIC = 17 is retained as a generous
        // guard (was raised from the hyperbolic branch's 15 under the old
        // seed; kept so the poison path only fires on degenerate input).
        const int MAXITERS_ELLIPTIC = 17;
        Scalar E = detail::elliptic_kepler_seed(e, M);
        Scalar sinE;
        Scalar cosE;
        bool converged = false;
        for (int i = 0; i < MAXITERS_ELLIPTIC; i++) {
            sinE = sin(E);
            cosE = cos(E);
            Scalar fE = E - e * sinE - M;
            Scalar dE = fE / (1 - e * cosE);
            E = E - dE;
            // Step-size convergence test, matching kepler_lcd_iterate's
            // |dX| <= Xtol convention (and the hyperbolic branch below).
            // Scale-invariant near a well-conditioned root, unlike the former
            // raw-residual break (|fE| < TOL *before* stepping), which accepted
            // an under-converged E near periapsis of near-parabolic orbits: a
            // tiny residual fE need not imply a tiny step there because the
            // 1 - e*cosE denominator shrinks.
            if (abs(dE) < TOL) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            // With the Markley starter the near-parabolic band converges, so
            // this guard now only fires on genuinely degenerate input (e.g.
            // non-finite M, or e within machine-epsilon of parabolic). Such
            // input must not silently return a finite-but-wrong state — poison
            // the whole output, mirroring the hyperbolic branch below and the
            // LCD/IFT Kepler paths.
            return Vector6<Scalar>::Constant(kepler_nan_value<Scalar>());
        }
        // Refresh sin/cos at the accepted E: the loop breaks after taking the
        // final sub-tolerance step, so the in-loop sinE/cosE are one step stale
        // and vx/vy below consume them.
        sinE = sin(E);
        cosE = cos(E);
        Scalar v = 2.0 * atan2(sqrt(1. + e) * sin(E / 2.0), sqrt(1. - e) * cos(E / 2.0));
        Scalar rc = a * (1. - e * cos(E));
        Scalar vc = sqrt(mu * a) / rc;

        x = rc * cos(v);
        y = rc * sin(v);
        vx = -vc * sinE;
        vy = vc * sqrt(1. - e * e) * cosE;

    } else { // Hyperbolic
        // Gooding-class initial guess: asinh(M/e) tracks the root far more
        // closely than H = M for moderate/large |M|, where the H = M seed
        // can leave the Newton iterate outside the basin of convergence.
        Scalar H = asinh(M / e);
        bool converged = false;

        for (int i = 0; i < MAXITERS; i++) {
            Scalar sinhHi = sinh(H);
            Scalar coshHi = cosh(H);
            Scalar fH = e * sinhHi - H - M;
            Scalar dH = fH / (e * coshHi - 1);
            H = H - dH;
            // Step-size convergence test, matching kepler_lcd_iterate's
            // |dX| <= Xtol convention (same 1e-12 magnitude as LCD's default
            // Xtol): scale-invariant near a well-conditioned root, unlike a
            // raw-residual test whose FP noise floor grows as O(eps*M) (three
            // O(M) terms cancel in fH) and would falsely reject valid states
            // for |M| beyond a few thousand.
            if (abs(dH) < TOL) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            // Non-convergence (incl. NaN steps from sinh/cosh overflow, which
            // fail the |dH| < TOL comparison every iteration) must not
            // silently propagate a finite-but-wrong state — poison the whole
            // output, mirroring the LCD/IFT Kepler paths.
            return Vector6<Scalar>::Constant(kepler_nan_value<Scalar>());
        }
        // Evaluate sinh/cosh at the accepted H (the loop breaks after taking
        // the final sub-tolerance step, so in-loop values are one step stale).
        Scalar sinhH = sinh(H);
        Scalar coshH = cosh(H);
        Scalar rc = a * (1 - e * coshH);

        Scalar v = 2.0 * atan2(sqrt(1. + e) * sinh(H / 2.0), sqrt(e - 1) * cosh(H / 2.0));
        Scalar vc = sqrt(-mu * a) / rc;

        x = rc * cos(v);
        y = rc * sin(v);
        vx = -vc * sinhH;
        vy = vc * sqrt(e * e - 1) * coshH;
    }
    /////////////////////////

    Vector6<Scalar> XV;

    Scalar ci = cos(i);
    Scalar si = sin(i);

    Scalar cw = cos(w);
    Scalar sw = sin(w);

    Scalar cO = cos(Omega);
    Scalar sO = sin(Omega);

    XV[0] = x * (cw * cO - sw * ci * sO) - y * (sw * cO + cw * ci * sO);
    XV[1] = x * (cw * sO + sw * ci * cO) + y * (cw * ci * cO - sw * sO);
    XV[2] = x * (sw * si) + y * (cw * si);

    XV[3] = vx * (cw * cO - sw * ci * sO) - vy * (sw * cO + cw * ci * sO);
    XV[4] = vx * (cw * sO + sw * ci * cO) + vy * (cw * ci * cO - sw * sO);
    XV[5] = vx * (sw * si) + vy * (cw * si);

    return XV;
}

/// @brief Convert Cartesian state to classical orbital elements (mean anomaly).
///
/// Computes orbital elements via angular momentum and eccentricity vectors.
/// Mean anomaly is computed from the eccentric (elliptic) or hyperbolic anomaly.
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param XV Six Cartesian state [rx, ry, rz, vx, vy, vz].
/// @param mu Gravitational parameter (km³/s² or consistent units).
/// @return Six classical elements [a, e, i, Omega, omega, M], where M is the
///         elliptic mean anomaly (M = E − e·sin(E)) for e < 1 and the hyperbolic
///         mean anomaly (M = e·sinh(H) − H) for e > 1.
/// @warning `v`, `Omega`, `w`, and `i` are each computed via `acos()`, with the
///          argument limited to [-1, 1] so round-off from normalized-vector
///          dot products cannot push it outside that range; NaN stays NaN.
///          For an equatorial orbit (inclination 0 or 180 degrees) the node
///          vector vanishes, so `Omega` is NaN (0/0) and `w` is finite but has
///          no meaning. For a circular orbit the eccentricity vector vanishes
///          and stays zero when normalized, so `w` and the anomaly (`M`) are
///          finite but have no meaning. NaN inputs propagate to NaN outputs.
/// @warning `M` is derived from `v` via `atan(tan(v/2)/sqrt((1+e)/(1-e)))`
///          (elliptic) or `atanh(tan(v/2)/sqrt((1+e)/(e-1)))` (hyperbolic).
///          `atanh`'s argument must lie strictly in (-1, 1); near-parabolic
///          orbits (e → 1) or `v → π` push the argument toward ±1
///          (`atanh` → ±∞) or beyond (`atanh` → NaN), again unguarded.
template <class Scalar> Vector6<Scalar> cartesian_to_classic(const Vector6<Scalar> &XV, Scalar mu) {

    const double PI = 3.14159265358979;

    Vector3<Scalar> R = XV.template head<3>();
    Vector3<Scalar> V = XV.template tail<3>();

    Vector3<Scalar> hvec = R.cross(V);
    Vector3<Scalar> evec = V.cross(hvec) / mu - R.normalized();

    Vector3<Scalar> nvec;
    nvec[0] = -hvec[1];
    nvec[1] = hvec[0];

    Scalar e = evec.norm();

    Scalar drv = R.dot(V);
    Scalar v = acos(detail::clamp_acos_arg(Scalar(evec.normalized().dot(R.normalized()))));
    if (drv < 0)
        v = 2.0 * PI - v;

    Scalar M;

    if (e < 1) { // Elliptic
        Scalar E = 2. * atan(tan(v / 2.0) / (sqrt((1.0 + e) / (1.0 - e))));
        M = E - e * sin(E);
    } else { // Hyperbolic
        Scalar H = 2. * atanh(tan(v / 2.0) / (sqrt((1.0 + e) / (e - 1))));
        M = e * sinh(H) - H;
    }

    Scalar Omega = acos(detail::clamp_acos_arg(Scalar(nvec[0] / nvec.norm())));
    if (nvec[1] < 0)
        Omega = 2.0 * PI - Omega;

    Scalar w = acos(detail::clamp_acos_arg(Scalar(evec.normalized().dot(nvec.normalized()))));
    if (evec[2] < 0)
        w = 2.0 * PI - w;

    Scalar i = acos(detail::clamp_acos_arg(Scalar(hvec[2] / hvec.norm())));

    Scalar a = 1.0 / (2.0 / R.norm() - V.squaredNorm() / mu);

    Vector6<Scalar> oelems;

    oelems[0] = a;
    oelems[1] = e;
    oelems[2] = i;
    oelems[3] = Omega;
    oelems[4] = w;
    oelems[5] = M;
    return oelems;
}

/// @brief Convert Modified Equinoctial Elements (MEE) to Cartesian state.
///
/// Direct closed-form conversion using the standard MEE frame vectors.
/// Elements are [p, f, g, h, k, L] where L is the true longitude.
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param meelems Six MEE [p, f, g, h, k, L] (semi-latus rectum, equinoctial
///                eccentricity components, inclination components, true longitude).
/// @param mu      Gravitational parameter (km³/s² or consistent units).
/// @return Six Cartesian state [rx, ry, rz, vx, vy, vz].
template <class Scalar>
Vector6<Scalar> modified_to_cartesian(const Vector6<Scalar> &meelems, Scalar mu) {

    Scalar p = meelems[0];
    Scalar f = meelems[1];
    Scalar g = meelems[2];
    Scalar h = meelems[3];
    Scalar k = meelems[4];
    Scalar L = meelems[5];

    Scalar cosL = cos(L);
    Scalar sinL = sin(L);

    Scalar a2 = h * h - k * k;
    Scalar s2 = 1 + h * h + k * k;
    Scalar w = 1 + f * cosL + g * sinL;
    Scalar rr = p / w;

    Scalar Xscale = rr / s2;
    Scalar Vscale = sqrt(mu / p) / s2;

    Vector6<Scalar> XV;

    XV[0] = Xscale * (cosL + a2 * cosL + 2 * h * k * sinL);
    XV[1] = Xscale * (sinL - a2 * sinL + 2 * h * k * cosL);
    XV[2] = 2 * Xscale * (h * sinL - k * cosL);

    XV[3] = -Vscale * (sinL + a2 * sinL - 2 * h * k * cosL + g - 2 * f * h * k + a2 * g);
    XV[4] = -Vscale * (-cosL + a2 * cosL + 2 * h * k * sinL - f + 2 * g * h * k + a2 * f);
    XV[5] = 2 * Vscale * (h * cosL + k * sinL + f * h + g * k);

    return XV;
}

/// @brief Convert Modified Equinoctial Elements to classical orbital elements (mean anomaly).
///
/// Converts MEE [p, f, g, h, k, L] to classical elements [a, e, i, Omega, omega, M]
/// using algebraic relations plus Kepler-equation solution for mean anomaly.
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param meelems Six MEE [p, f, g, h, k, L].
/// @param mu      Gravitational parameter (km³/s² or consistent units); accepted for
///                API symmetry but is not used in the algebraic conversion.
/// @return Six classical elements [a, e, i, Omega, omega, M], where M is the
///         elliptic mean anomaly (M = E − e·sin(E)) for e < 1 and the hyperbolic
///         mean anomaly (M = e·sinh(H) − H) for e > 1.
/// @warning `M` is derived from `v` via `atan(tan(v/2)/sqrt((1+e)/(1-e)))`
///          (elliptic) or `atanh(tan(v/2)/sqrt((1+e)/(e-1)))` (hyperbolic),
///          the same domain-sensitive formula used by cartesian_to_classic().
///          `atanh`'s argument must lie strictly in (-1, 1); near-parabolic
///          orbits (e → 1) or `v → π` push the argument toward ±1
///          (`atanh` → ±∞) or beyond (`atanh` → NaN), unguarded.
template <class Scalar>
Vector6<Scalar> modified_to_classic(const Vector6<Scalar> &meelems, Scalar mu) {

    Scalar p = meelems[0];
    Scalar f = meelems[1];
    Scalar g = meelems[2];
    Scalar h = meelems[3];
    Scalar k = meelems[4];
    Scalar L = meelems[5];

    Scalar a = p / (1 - f * f - g * g);
    Scalar e = sqrt(f * f + g * g);
    Scalar i = atan2(2 * sqrt(h * h + k * k), 1 - h * h - k * k);
    Scalar Omega = atan2(k, h);
    Scalar w = atan2(g * h - f * k, f * h + g * k);
    Scalar v = L - (Omega + w);

    Scalar M;

    if (e < 1) { // Elliptic
        Scalar E = 2. * atan(tan(v / 2.0) / (sqrt((1.0 + e) / (1.0 - e))));
        M = E - e * sin(E);
    } else { // Hyperbolic
        Scalar H = 2. * atanh(tan(v / 2.0) / (sqrt((1.0 + e) / (e - 1))));
        M = e * sinh(H) - H;
    }

    Vector6<Scalar> oelems;

    oelems[0] = a;
    oelems[1] = e;
    oelems[2] = i;
    oelems[3] = Omega;
    oelems[4] = w;
    oelems[5] = M;
    return oelems;
}

/// @brief Convert classical orbital elements to Modified Equinoctial Elements.
///
/// Solves for the true anomaly from the mean anomaly via Newton iteration, then
/// computes MEE [p, f, g, h, k, L] algebraically from the classical elements.
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param oelems Six classical elements [a, e, i, Omega, omega, M].
/// @param mu     Gravitational parameter (km³/s² or consistent units); accepted for
///               API symmetry but is not used in the algebraic conversion.
/// @return Six MEE [p, f, g, h, k, L].
/// @warning Elliptic branch (e < 1): same hybrid-seeded (E0 = M below e = 0.9,
///          Markley cubic starter above), MAXITERS_ELLIPTIC=17 Newton loop on E
///          as classic_to_cartesian(), converging on the step size (|dE| < TOL)
///          and NaN-poisoning the whole output on non-convergence — see the
///          warning there (including how the Markley starter closes the
///          near-parabolic small-|M| divergence band the former E = M seed
///          suffered, and why the seed stays E = M below the threshold). The
///          poison path now fires only on genuinely degenerate/non-finite input
///          rather than on ordinary near-parabolic orbits.
/// @warning Hyperbolic branch (e > 1): NaN-poisons on non-convergence over
///          MAXITERS=15 steps (see classic_to_cartesian()); near-parabolic
///          orbits (e → 1⁺) can still genuinely diverge and NaN-poison.
template <class Scalar>
Vector6<Scalar> classic_to_modified(const Vector6<Scalar> &oelems, Scalar mu) {
    using std::abs;

    const int MAXITERS = 15;
    const double TOL = 1.0e-12;
    const double PI = 3.14159265358979;

    Scalar a = oelems[0];
    Scalar e = oelems[1];
    Scalar i = oelems[2];
    Scalar Omega = oelems[3];
    Scalar w = oelems[4];
    Scalar M = oelems[5];

    // Calc True anomally
    Scalar v;
    if (e < 1.0) { // Elliptic
        // Threshold-hybrid seed (detail::elliptic_kepler_seed): E0 = M below
        // e = 0.9, Markley (1995) cubic starter above; see
        // classic_to_cartesian() — it closes the near-parabolic small-|M|
        // divergence band the former E = M seed suffered, so convergent inputs
        // need <= 5 steps. MAXITERS_ELLIPTIC = 17 retained as a generous guard.
        const int MAXITERS_ELLIPTIC = 17;
        Scalar E = detail::elliptic_kepler_seed(e, M);
        bool converged = false;
        for (int i = 0; i < MAXITERS_ELLIPTIC; i++) {
            Scalar sinE = sin(E);
            Scalar cosE = cos(E);
            Scalar fE = E - e * sinE - M;
            Scalar dE = fE / (1 - e * cosE);
            E = E - dE;
            // Step-size convergence test, matching kepler_lcd_iterate's
            // |dX| <= Xtol convention (and the hyperbolic branch below); see
            // classic_to_cartesian() for the near-parabolic rationale.
            if (abs(dE) < TOL) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            // With the Markley starter the near-parabolic band converges; this
            // guard now fires only on genuinely degenerate/non-finite input.
            // Must not silently propagate a finite-but-wrong state — poison,
            // mirroring the hyperbolic branch and classic_to_cartesian().
            return Vector6<Scalar>::Constant(kepler_nan_value<Scalar>());
        }
        v = 2.0 * atan2(sqrt(1. + e) * sin(E / 2.0), sqrt(1. - e) * cos(E / 2.0));
    } else { // Hyperbolic
        // Gooding-class initial guess: asinh(M/e) tracks the root far more
        // closely than H = M for moderate/large |M|, where the H = M seed
        // can leave the Newton iterate outside the basin of convergence.
        Scalar H = asinh(M / e);
        bool converged = false;

        for (int i = 0; i < MAXITERS; i++) {
            Scalar sinhHi = sinh(H);
            Scalar coshHi = cosh(H);
            Scalar fH = e * sinhHi - H - M;
            Scalar dH = fH / (e * coshHi - 1);
            H = H - dH;
            // Step-size convergence test, matching kepler_lcd_iterate's
            // |dX| <= Xtol convention (same 1e-12 magnitude as LCD's default
            // Xtol): scale-invariant near a well-conditioned root, unlike a
            // raw-residual test whose FP noise floor grows as O(eps*M) (three
            // O(M) terms cancel in fH) and would falsely reject valid states
            // for |M| beyond a few thousand.
            if (abs(dH) < TOL) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            // Non-convergence (incl. NaN steps from sinh/cosh overflow, which
            // fail the |dH| < TOL comparison every iteration) must not
            // silently propagate a finite-but-wrong state — poison the whole
            // output, mirroring the LCD/IFT Kepler paths.
            return Vector6<Scalar>::Constant(kepler_nan_value<Scalar>());
        }
        v = 2.0 * atan2(sqrt(1. + e) * sinh(H / 2.0), sqrt(e - 1) * cosh(H / 2.0));
    }
    /////////////////////////

    Vector6<Scalar> meelems;

    meelems[0] = a * (1 - e * e);         // p
    meelems[1] = e * cos(w + Omega);      // f
    meelems[2] = e * sin(w + Omega);      // g
    meelems[3] = tan(i / 2) * cos(Omega); // h
    meelems[4] = tan(i / 2) * sin(Omega); // k
    meelems[5] = w + Omega + v;           // L

    return meelems;
}

/// @brief Convert Cartesian state to Modified Equinoctial Elements.
///
/// Direct conversion with no Kepler-equation iteration. Mirrors the
/// Fortran-Astrodynamics-Toolkit modified_equinoctial_module::cartesian_to_equinoctial.
/// Valid for all inclinations except exactly i = 180° (retrograde equatorial), where
/// the representation is singular; retrograde non-equatorial orbits are supported.
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param XV Six Cartesian state [rx, ry, rz, vx, vy, vz].
/// @param mu Gravitational parameter (km³/s² or consistent units).
/// @return Six MEE [p, f, g, h, k, L].
template <class Scalar>
Vector6<Scalar> cartesian_to_modified(const Vector6<Scalar> &XV, Scalar mu) {
    using std::atan2;
    using std::sqrt;

    Vector3<Scalar> R = XV.template head<3>();
    Vector3<Scalar> V = XV.template tail<3>();

    Scalar rdv = R.dot(V);
    Scalar rmag = R.norm();
    Vector3<Scalar> rhat = R / rmag;

    Vector3<Scalar> hvec = R.cross(V);
    Scalar hmag_sq = hvec.squaredNorm();
    Scalar hmag = sqrt(hmag_sq);
    Vector3<Scalar> hhat = hvec / hmag;

    Vector3<Scalar> vhat = (rmag * V - rdv * rhat) / hmag;

    Scalar p = hmag_sq / mu;
    Scalar inv_one_plus_hz = Scalar(1.0) / (Scalar(1.0) + hhat[2]);
    Scalar k = hhat[0] * inv_one_plus_hz;
    Scalar h = -hhat[1] * inv_one_plus_hz;
    Scalar kk = k * k;
    Scalar hh = h * h;
    Scalar s2 = Scalar(1.0) + hh + kk;
    Scalar inv_s2 = Scalar(1.0) / s2;
    Scalar tkh = Scalar(2.0) * k * h;

    Vector3<Scalar> fhat;
    fhat[0] = (Scalar(1.0) - kk + hh) * inv_s2;
    fhat[1] = tkh * inv_s2;
    fhat[2] = Scalar(-2.0) * k * inv_s2;

    Vector3<Scalar> ghat;
    ghat[0] = tkh * inv_s2;
    ghat[1] = (Scalar(1.0) + kk - hh) * inv_s2;
    ghat[2] = Scalar(2.0) * h * inv_s2;

    Vector3<Scalar> ecc = V.cross(hvec) / mu - rhat;
    Scalar f = ecc.dot(fhat);
    Scalar g = ecc.dot(ghat);
    Scalar L = atan2(rhat[1] - vhat[0], rhat[0] + vhat[1]);

    Vector6<Scalar> meelems;
    meelems[0] = p;
    meelems[1] = f;
    meelems[2] = g;
    meelems[3] = h;
    meelems[4] = k;
    meelems[5] = L;
    return meelems;
}

/// @brief Convert Cartesian state to classical orbital elements (true anomaly).
///
/// Like cartesian_to_classic() but returns true anomaly instead of mean anomaly
/// as the sixth element. Useful when the true anomaly is needed directly.
///
/// @tparam Scalar Floating-point scalar type (double or equivalent).
/// @param XV Six Cartesian state [rx, ry, rz, vx, vy, vz].
/// @param mu Gravitational parameter (km³/s² or consistent units).
/// @return Six classical elements [a, e, i, Omega, omega, nu] (nu = true anomaly).
/// @warning `nu` (v), `Omega`, `w`, and `i` are each computed via `acos()`, with
///          the argument limited to [-1, 1] so round-off from normalized-vector
///          dot products cannot push it outside that range; NaN stays NaN.
///          For an equatorial orbit (inclination 0 or 180 degrees) the node
///          vector vanishes, so `Omega` is NaN (0/0) and `w` is finite but has
///          no meaning. For a circular orbit the eccentricity vector vanishes
///          and stays zero when normalized, so `w` and the anomaly (`nu`) are
///          finite but have no meaning. NaN inputs propagate to NaN outputs.
template <class Scalar>
Vector6<Scalar> cartesian_to_classic_true(const Vector6<Scalar> &XV, Scalar mu) {

    const double PI = 3.14159265358979;

    Vector3<Scalar> R = XV.template head<3>();
    Vector3<Scalar> V = XV.template tail<3>();

    Vector3<Scalar> hvec = R.cross(V);
    Vector3<Scalar> evec = V.cross(hvec) / mu - R.normalized();

    Vector3<Scalar> nvec;
    nvec[0] = -hvec[1];
    nvec[1] = hvec[0];

    Scalar e = evec.norm();

    Scalar drv = R.dot(V);
    Scalar v = acos(detail::clamp_acos_arg(Scalar(evec.normalized().dot(R.normalized()))));
    if (drv < 0)
        v = 2.0 * PI - v;

    Scalar Omega = acos(detail::clamp_acos_arg(Scalar(nvec[0] / nvec.norm())));
    if (nvec[1] < 0)
        Omega = 2.0 * PI - Omega;

    Scalar w = acos(detail::clamp_acos_arg(Scalar(evec.normalized().dot(nvec.normalized()))));
    if (evec[2] < 0)
        w = 2.0 * PI - w;

    Scalar i = acos(detail::clamp_acos_arg(Scalar(hvec[2] / hvec.norm())));

    Scalar a = 1.0 / (2.0 / R.norm() - V.squaredNorm() / mu);

    Vector6<Scalar> oelems;

    oelems[0] = a;
    oelems[1] = e;
    oelems[2] = i;
    oelems[3] = Omega;
    oelems[4] = w;
    oelems[5] = v;
    return oelems;
}

////////////////////////////////////////////////////////////////////////////////////////
////////////////////    Conversions as Tycho VectorFunctions   /////////////////////////
////////////////////////////////////////////////////////////////////////////////////////

/// @internal
/// @brief Implementation body for the MEE → Cartesian VectorFunction.
///
/// Expression-builder implementation; the public type ModifiedToCartesian is created
/// from this via BUILD_FROM_EXPRESSION.
/// @endinternal
struct ModifiedToCartesian_Impl {
    /// @internal @brief Build the MEE → Cartesian conversion expression. @endinternal
    static auto Definition(double mu) {

        auto meelems = Arguments<6>();

        auto p = meelems.coeff<0>();
        auto f = meelems.coeff<1>();
        auto g = meelems.coeff<2>();
        auto h = meelems.coeff<3>();
        auto k = meelems.coeff<4>();
        auto L = meelems.coeff<5>();

        auto cosL = cos(L);
        auto sinL = sin(L);

        auto a2 = h * h - k * k;
        auto s2 = 1.0 + h * h + k * k;
        auto w = 1.0 + f * cosL + g * sinL;
        auto rr = p / w;

        auto Xscale = rr / s2;
        auto Vscale = sqrt(mu / p) / s2;

        auto x = (cosL + a2 * cosL + 2.0 * h * k * sinL);
        auto y = (sinL - a2 * sinL + 2.0 * h * k * cosL);
        auto z = 2.0 * (h * sinL - k * cosL);

        auto R = stack(x, y, z) * Xscale;

        auto vx = -1.0 * (sinL + a2 * sinL - 2 * h * k * cosL + g - 2 * f * h * k + a2 * g);
        auto vy = -1.0 * (-1.0 * cosL + a2 * cosL + 2 * h * k * sinL - f + 2 * g * h * k + a2 * f);
        auto vz = 2 * (h * cosL + k * sinL + f * h + g * k);

        auto V = stack(vx, vy, vz) * Vscale;

        return stack(R, V);
    }
};

/// @brief MEE → Cartesian VectorFunction (IR=6, OR=6).
///
/// Accepts MEE [p, f, g, h, k, L] and returns Cartesian state [rx, ry, rz, vx, vy, vz].
/// Constructed via BUILD_FROM_EXPRESSION from ModifiedToCartesian_Impl.
/// Constructed with a gravitational parameter argument, e.g. `ModifiedToCartesian vf(mu);`.
BUILD_FROM_EXPRESSION(ModifiedToCartesian, ModifiedToCartesian_Impl, double);

/// @internal
/// @brief Implementation body for the Cartesian → classical orbital elements VectorFunction.
///
/// Expression-builder implementation using IfElseFunction for the elliptic/hyperbolic branch.
/// The public type CartesianToClassic is created from this via BUILD_FROM_EXPRESSION.
/// @endinternal
struct CartesianToClassic_Impl {
    /// @internal @brief Build the Cartesian → classical elements conversion expression.
    /// @endinternal
    static auto Definition(double mu) {
        const double PI = 3.14159265358979;

        auto RV = Arguments<6>();

        auto ZVec = Constant<6, 3>(6, Eigen::Vector3d::UnitZ());

        auto R = RV.head<3>();
        auto V = RV.tail<3>();
        auto hvec = R.cross(V);
        auto nvec = ZVec.cross(hvec);

        auto r = R.norm();
        auto v2 = V.squared_norm();
        auto eps = v2 / 2.0 - mu / r;

        auto a = (-0.5 * mu) / eps;
        auto evec = V.cross(hvec) / mu - R.normalized();
        auto e = evec.norm();

        auto drv = R.dot(V);

        // NOTE (OC §3.9): vtmp/Omegatmp/wtmp/i below are each acos() of a
        // normalized-vector dot product; the argument is mathematically in
        // [-1, 1] but round-off can push it marginally outside, and acos()
        // returns NaN unguarded — same caveat as the scalar
        // cartesian_to_classic() this expression mirrors.
        auto vtmp = acos(evec.normalized().dot(R.normalized()));

        // True-anomaly quadrant: when R·V < 0 (past periapsis, descending), the
        // true anomaly is 2*PI - vtmp. This matches the scalar cartesian_to_classic
        // and the Omega/w branches below (the original had these two branches
        // swapped, producing the wrong anomaly quadrant for descending states).
        auto v = IfElseFunction{drv < 0, 2 * PI - vtmp, vtmp};

        // NOTE (OC §3.9): the atanh() branch below (MH) requires its argument
        // strictly in (-1, 1); near-parabolic e -> 1 or v -> pi push it toward
        // +-1 (atanh -> +-inf) or beyond (atanh -> NaN), unguarded — same
        // caveat as the scalar cartesian_to_classic()/modified_to_classic().
        auto M =
            [mu]() {
                auto ev = Arguments<2>();
                auto e = ev.coeff<0>();
                auto v = ev.coeff<1>();

                auto E = 2. * atan(tan(v / 2.0) / (sqrt((1.0 + e) / (1.0 - e))));
                auto ME = E - e * sin(E);

                auto H = 2. * atanh(tan(v / 2.0) / (sqrt((1.0 + e) / (e - 1.0))));
                auto MH = e * sinh(H) - H;

                auto M = IfElseFunction{e < 1.0, ME, MH};
                return M;
            }()
                .eval(stack(e, v));

        auto Omegatmp = acos(nvec.coeff<0>() / nvec.norm());
        auto Omega = IfElseFunction{nvec.coeff<1>() < 0, 2.0 * PI - Omegatmp, Omegatmp};
        auto wtmp = acos(evec.normalized().dot(nvec.normalized()));
        auto w = IfElseFunction{evec.coeff<2>() < 0, 2.0 * PI - wtmp, wtmp};
        auto i = acos(hvec.coeff<2>() / hvec.norm());

        return stack(a, e, i, Omega, w, M);
    }
};

/// @brief Cartesian → classical orbital elements VectorFunction (IR=6, OR=6).
///
/// Accepts Cartesian state [rx, ry, rz, vx, vy, vz] and computes classical orbital
/// elements [a, e, i, Omega, omega, M], where M is the elliptic mean anomaly
/// (M = E − e·sin(E)) for e < 1 and the hyperbolic mean anomaly (M = e·sinh(H) − H)
/// for e > 1. Constructed via BUILD_FROM_EXPRESSION from CartesianToClassic_Impl.
/// Constructed with a gravitational parameter argument, e.g. `CartesianToClassic vf(mu);`.
BUILD_FROM_EXPRESSION(CartesianToClassic, CartesianToClassic_Impl, double)

// Two-body propagation entry points (propagate_cartesian / propagate_classic /
// propagate_modified) live in tycho/detail/astro/kepler/kepler_propagation.h.

} // namespace tycho::astro
