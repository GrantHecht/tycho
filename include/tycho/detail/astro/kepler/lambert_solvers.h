#pragma once
#include "tycho/detail/astro/conversions/kepler_utils.h"
#include "tycho/vector_functions.h"

#include <array>
#include <limits>
#include <type_traits>

namespace tycho::astro {

/*
  Dario Izzo's Lambert algorithm vectorizable with Eigen::Array types. 2x increase in throughput
  with array size of 4 or 8.

  Implementation based on Rudy OldenHuis's multiple-revolution matlab implementation
  https://github.com/rodyo/FEX-Lambert. Reproducing his license here.

  Copyright (c) 2018, Rody Oldenhuis
  All rights reserved.

  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions are met:

  1. Redistributions of source code must retain the above copyright notice, this
     list of conditions and the following disclaimer.
  2. Redistributions in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the documentation
     and/or other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
  ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
  (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
  ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
  SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

  The views and conclusions contained in the software and documentation are those
  of the authors and should not be interpreted as representing official policies,
  either expressed or implied, of this project.The MIT License (MIT)

*/

/// @internal
/// @brief Dario Izzo's Lambert algorithm, vectorizable via Eigen::Array scalar types.
///
/// Solves the boundary-value problem for two-body transfer given R1, R2, and transfer time dt.
/// Implementation based on Rudy Oldenhuis's multiple-revolution MATLAB variant (BSD-2).
/// @tparam Scalar      Floating-point or Eigen::Array scalar type.
/// @tparam WayBool     bool or Eigen::Array<bool, W, 1> — long-way flag.
/// @tparam BranchBool  bool or array — right-branch flag.
/// @tparam ExitInt     int or array — exit/convergence code (out).
/// @param[in]  R1dim       Departure position vector (physical units).
/// @param[in]  R2dim       Arrival position vector (physical units).
/// @param[in]  dtdim       Transfer time (physical units).
/// @param[in]  mu          Gravitational parameter.
/// @param[in]  longway     True to use the long-way transfer.
/// @param[in]  Nin         Number of complete revolutions (0 = direct transfer).
/// @param[in]  rightbranch True to use the right branch for multi-revolution solutions.
/// @param[out] V1          Departure velocity vector.
/// @param[out] V2          Arrival velocity vector.
/// @param[out] exint       Convergence exit code: 0 = converged, 1 = failed to converge
///                         within maxiters iterations.
/// @endinternal
template <class Scalar, class WayBool, class BranchBool, class ExitInt>
void lambert_izzo_impl(const Vector3<Scalar> &R1dim, const Vector3<Scalar> &R2dim, Scalar dtdim,
                       double mu, WayBool longway, int Nin, BranchBool rightbranch,
                       Vector3<Scalar> &V1, Vector3<Scalar> &V2, ExitInt &exint) {
    using std::abs;
    using std::pow;

    constexpr bool RisScalar = std::is_floating_point<Scalar>::value;
    constexpr bool WayisScalar = std::is_same<WayBool, bool>::value;
    constexpr bool BranchisScalar = std::is_same<BranchBool, bool>::value;

    constexpr double Pi = 3.14159265358979;
    constexpr double tol = 1.0e-11;
    constexpr int maxiters = 20;

    // Using Eigen's array types as scalars causes annoying issues w/ the cross and norm methods,
    // rewriting here
    auto cross = [](const Vector3<Scalar> &x1, const Vector3<Scalar> &x2, Vector3<Scalar> &out) {
        out[0] = (x1[1] * x2[2] - x1[2] * x2[1]);
        out[1] = (x2[0] * x1[2] - x2[2] * x1[0]);
        out[2] = (x1[0] * x2[1] - x1[1] * x2[0]);
    };

    auto norm = [](const Vector3<Scalar> &x1) { return Scalar(sqrt(x1.dot(x1))); };

    Scalar lstar = norm(R1dim);
    Scalar vstar = sqrt(Scalar(mu) / lstar);
    Scalar tstar = lstar / vstar;

    Vector3<Scalar> R1 = R1dim / lstar;
    Vector3<Scalar> R2 = R2dim / lstar;
    Scalar dt = dtdim / tstar;

    Scalar r2 = norm(R2);
    Scalar logdt = log(dt);
    // R1_hat . R2_hat lies in [-1, 1] mathematically, but for near-collinear
    // R1/R2 (0 deg or 180 deg transfer) round-off can push the acos() argument
    // marginally outside that range; limit it to [-1, 1] (NaN stays NaN).
    // Even when theta itself is finite, collinear R1/R2 leave nhat (below)
    // undefined — see the warning at the nhat computation.
    Scalar theta = acos(detail::clamp_acos_arg(Scalar(Scalar(R1.dot(R2)) / r2)));

    /////////////////////////////////////////////////////////////////////////////////////////

    Scalar lwsign(1.0);
    Scalar branchsign(1.0);

    if constexpr (WayisScalar) {
        if (longway) {
            theta = Scalar(2 * Pi - theta);
            lwsign = Scalar(-1.0);
        }
    } else {
        for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
            if (longway[i]) {
                theta[i] = 2.0 * Pi - theta[i];
                lwsign[i] = -1.0;
            }
        }
    }
    if constexpr (BranchisScalar) {
        if (rightbranch)
            branchsign = Scalar(-1.0);
    } else {
        for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
            if (rightbranch[i])
                branchsign[i] = -1.0;
        }
    }

    Scalar c = sqrt(1.0 + r2 * (r2 - 2.0 * cos(theta)));
    Scalar s = (c + 1.0 + r2) / 2.0;
    Scalar am = s / 2.0;
    Scalar lambda = sqrt(r2) * cos(theta / 2.0) / s;

    Scalar x1, x2, N;

    // pre-calculating the initial guesses to remove log/tan calls, see OldenHuis github for origin
    N = Scalar(double(Nin));
    if (Nin == 0) {
        x1 = -0.740867916771357;
        x2 = 0.4208790341605184;
    } else {
        if constexpr (BranchisScalar) {
            if (rightbranch) {
                x1 = Scalar(2.154906449673281);
                x2 = Scalar(1.076354179950629);
            } else {
                x1 = Scalar(-1.0763541799506295);
                x2 = Scalar(-0.36606678140737947);
            }
        } else {
            for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
                if (rightbranch[i]) {
                    x1[i] = 2.154906449673281;
                    x2[i] = 1.076354179950629;
                } else {
                    x1[i] = -1.0763541799506295;
                    x2[i] = -0.36606678140737947;
                }
            }
        }
    }

    auto tofcon = [&](Scalar xin) {
        Scalar x;
        if (Nin == 0) {
            x = exp(xin) - 1.0;
        } else {
            x = atan(xin) * 2.0 / Pi;
        }

        Scalar a = am / (1 - x * x);
        Scalar alpha, beta, tof;

        if constexpr (RisScalar) {
            if (x < 1) {
                alpha = 2 * acos(x);
                beta = lwsign * 2 * asin(sqrt((s - c) / (2 * a)));
            } else {
                alpha = 2 * acosh(x);
                beta = lwsign * 2 * asinh(sqrt((s - c) / (-2 * a)));
            }
        } else {
            if ((x < 1.0).all()) {
                alpha = 2 * acos(x);
                beta = lwsign * 2 * asin(sqrt((s - c) / (2 * a)));
            } else if ((x > 1.0).all()) {
                alpha = 2 * acosh(x);
                beta = lwsign * 2 * asinh(sqrt((s - c) / (-2 * a)));
            } else {
                for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
                    if (x[i] < 1) {
                        alpha[i] = 2 * acos(x[i]);
                        beta[i] = lwsign[i] * 2 * asin(sqrt((s[i] - c[i]) / (2 * a[i])));
                    } else {
                        alpha[i] = 2 * acosh(x[i]);
                        beta[i] = lwsign[i] * 2 * asinh(sqrt((s[i] - c[i]) / (-2 * a[i])));
                    }
                }
            }
        }

        if constexpr (RisScalar) {
            if (a > 0) {
                tof = a * sqrt(a) * ((alpha - sin(alpha)) - (beta - sin(beta)) + 2 * Pi * N);
            } else {
                tof = -a * sqrt(-a) * ((sinh(alpha) - alpha) - (sinh(beta) - beta));
            }
        } else {
            if ((a > 0.0).all()) {
                tof = a * sqrt(a) * ((alpha - sin(alpha)) - (beta - sin(beta)) + 2 * Pi * N);
            } else if ((a < 0.0).all()) {
                tof = -a * sqrt(-a) * ((sinh(alpha) - alpha) - (sinh(beta) - beta));
            } else {
                for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
                    if (a[i] > 0) {
                        tof[i] =
                            a[i] * sqrt(a[i]) *
                            ((alpha[i] - sin(alpha[i])) - (beta[i] - sin(beta[i])) + 2 * Pi * N[i]);
                    } else {
                        tof[i] = -a[i] * sqrt(-a[i]) *
                                 ((sinh(alpha[i]) - alpha[i]) - (sinh(beta[i]) - beta[i]));
                    }
                }
            }
        }
        Scalar y;
        if (Nin == 0) {
            y = log(tof) - logdt;
        } else {
            y = tof - dt;
        }

        return y;
    };

    Scalar y1 = tofcon(x1);
    Scalar y2 = tofcon(x2);

    Scalar xn, yn, err;
    int it = 0;

    while (true) {

        xn = (x1 * y2 - y1 * x2) / (y2 - y1);
        if constexpr (!RisScalar) {
            // A problem that has converged keeps its solution while the others go on. Further
            // secant steps would soon divide two differences that are rounding errors only.
            if (it > 0) {
                xn = (err < tol).select(x2, xn);
            }
        }
        yn = tofcon(xn);
        x1 = x2;
        x2 = xn;
        y1 = y2;
        y2 = yn;

        err = abs(x1 - xn);
        if constexpr (RisScalar) {
            if (err < tol) {
                break;
            }
        } else {
            if ((err < tol).all()) {
                break;
            }
        }

        it++;
        if (it > maxiters)
            break;
    }

    if constexpr (RisScalar) {
        if (err < tol) {
            exint = 0;
        } else {
            exint = 1;
        }
    } else {
        for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
            if (err[i] < tol) {
                exint[i] = 0;
            } else {
                exint[i] = 1;
            }
        }
    }

    Scalar x;
    if (Nin == 0) {
        x = exp(xn) - 1.0;
    } else {
        x = atan(xn) * 2.0 / Pi;
    }

    Scalar a = am / (1.0 - x * x);
    Scalar alpha, beta, psi, eta, eta2;

    if constexpr (RisScalar) {
        if (x < 1) {
            alpha = 2.0 * acos(x);
            beta = lwsign * 2.0 * asin(sqrt((s - c) / (2.0 * a)));
            psi = (alpha - beta) / 2.0;
            eta2 = 2.0 * a * pow(sin(psi), 2) / s;
            eta = sqrt(eta2);
        } else {
            alpha = 2.0 * acosh(x);
            beta = lwsign * 2.0 * asinh(sqrt((s - c) / (-2.0 * a)));
            psi = (alpha - beta) / 2.0;
            eta2 = -2.0 * a * pow(sinh(psi), 2) / s;
            eta = sqrt(eta2);
        }
    } else {
        if ((x < 1.0).all()) {
            alpha = 2.0 * acos(x);
            beta = lwsign * 2.0 * asin(sqrt((s - c) / (2 * a)));
            psi = (alpha - beta) / 2.0;
            eta2 = 2.0 * a * pow(sin(psi), 2) / s;
            eta = sqrt(eta2);
        } else if ((x > 1.0).all()) {
            alpha = 2.0 * acosh(x);
            beta = lwsign * 2.0 * asinh(sqrt((s - c) / (-2 * a)));
            psi = (alpha - beta) / 2.0;
            eta2 = -2.0 * a * pow(sinh(psi), 2) / s;
            eta = sqrt(eta2);
        } else {
            for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
                if (x[i] < 1) {
                    alpha[i] = 2.0 * acos(x[i]);
                    beta[i] = lwsign[i] * 2.0 * asin(sqrt((s[i] - c[i]) / (2.0 * a[i])));
                    psi[i] = (alpha[i] - beta[i]) / 2.0;
                    eta2[i] = 2 * a[i] * pow(sin(psi[i]), 2) / s[i];
                    eta[i] = sqrt(eta2[i]);
                } else {
                    alpha[i] = 2.0 * acosh(x[i]);
                    beta[i] = lwsign[i] * 2.0 * asinh(sqrt((s[i] - c[i]) / (-2.0 * a[i])));
                    psi[i] = (alpha[i] - beta[i]) / 2.0;
                    eta2[i] = -2.0 * a[i] * pow(sinh(psi[i]), 2) / s[i];
                    eta[i] = sqrt(eta2[i]);
                }
            }
        }
    }

    /////////////////////////////////////////////////////////////////////////////////////////

    R2 = R2 / r2;

    Vector3<Scalar> nhat;
    Vector3<Scalar> that1;
    Vector3<Scalar> that2;

    // "NaN-with-success": when R1 and R2 are collinear (0 deg or 180 deg
    // transfer), cross(R1, R2) is at best rounding noise off the coordinate
    // axes, so its direction is meaningless. Treat a cross-product norm below
    // 1e-12 as collinear and set nhat to NaN, which NaN-poisons nhat (and
    // therefore V1/V2 below) via that1/that2. This check happens after the
    // Newton convergence loop above, whose `exint` exit code reflects only
    // |x1 - xn| < tol — it is entirely independent of this geometric
    // degeneracy. A collinear-geometry call can therefore report exint = 0
    // (converged) while V1/V2 are NaN; callers must check V1.allFinite() /
    // V2.allFinite() directly and not rely on exint alone (both public
    // lambert_izzo() overloads below already NaN-poison on exint != 0 for
    // Scalar=double, but do not separately guard this collinear case).
    cross(R1, R2, nhat);
    Scalar nhat_norm = norm(nhat);
    if constexpr (RisScalar) {
        if (nhat_norm < Scalar(1.0e-12)) {
            nhat.setConstant(std::numeric_limits<Scalar>::quiet_NaN());
        } else {
            nhat = (nhat / nhat_norm) * lwsign;
        }
    } else {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < Scalar::SizeAtCompileTime; i++) {
            if (nhat_norm[i] < 1.0e-12) {
                nhat[0][i] = nan;
                nhat[1][i] = nan;
                nhat[2][i] = nan;
            } else {
                nhat[0][i] = (nhat[0][i] / nhat_norm[i]) * lwsign[i];
                nhat[1][i] = (nhat[1][i] / nhat_norm[i]) * lwsign[i];
                nhat[2][i] = (nhat[2][i] / nhat_norm[i]) * lwsign[i];
            }
        }
    }

    cross(nhat, R1, that1);
    cross(nhat, R2, that2);

    Scalar Vr1 = (1.0 / (eta * sqrt(am))) * (2.0 * lambda * am - lambda - x * eta);
    Scalar Vt1 = sqrt((r2 / (am * eta2)) * pow(sin(theta / 2.0), 2));

    Scalar Vt2 = Vt1 / r2;
    Scalar Vr2 = (Vt1 - Vt2) / tan(theta / 2.0) - Vr1;

    Vr1 *= vstar;
    Vt1 *= vstar;
    Vr2 *= vstar;
    Vt2 *= vstar;

    V1 = (Vr1 * R1 + Vt1 * that1);
    V2 = (Vr2 * R2 + Vt2 * that2);
}

/// @brief Solve the Lambert problem (zero-revolution, single transfer arc).
///
/// Finds the departure and arrival velocity vectors for a two-body transfer from
/// R1 to R2 in time dt. NaN-poisons V1/V2 on non-convergence (for Scalar=double)
/// so callers can detect failure via `allFinite()`. Mirrors the LCD kernel's
/// contract — callers translate to `std::runtime_error` at the binding boundary
/// (lambert_solvers_bind.cpp).
///
/// @tparam Scalar Floating-point scalar type (double, or Eigen::Array for vectorized use).
/// @param[in] R1      Departure position vector (physical units).
/// @param[in] R2      Arrival position vector (physical units).
/// @param[in] dt      Time of flight (physical units, same as R1/R2).
/// @param[in] mu      Gravitational parameter (km³/s² or consistent units).
/// @param[in] longway True to use the long-way (> π) transfer arc; false for short-way.
/// @return `std::array<Vector3<Scalar>, 2>` = `{V1, V2}`, the departure and arrival
///         velocity vectors. For Scalar=double, NaN-poisoned on non-convergence.
/// @warning "NaN-with-success": a 0° or 180° transfer (R1, R2 collinear,
///          i.e. a cross-product norm below 1e-12 after normalization) has an
///          undefined transfer-plane normal and comes back NaN even though
///          the Newton solve itself converges — the NaN-poison-on-`exint!=0`
///          guard here does NOT catch this case (exint stays 0). Check
///          `V1.allFinite()`/`V2.allFinite()` for collinear-geometry inputs
///          rather than relying on convergence alone; see the in-body warning
///          at the `nhat` computation.
template <class Scalar>
std::array<Vector3<Scalar>, 2> lambert_izzo(const Vector3<Scalar> &R1, const Vector3<Scalar> &R2,
                                            Scalar dt, double mu, bool longway) {

    Vector3<Scalar> V1;
    Vector3<Scalar> V2;
    int exitcode;
    lambert_izzo_impl(R1, R2, dt, mu, longway, 0, false, V1, V2, exitcode);
    if constexpr (std::is_same_v<Scalar, double>) {
        if (exitcode != 0) [[unlikely]] {
            const Scalar nan = std::numeric_limits<double>::quiet_NaN();
            V1.setConstant(nan);
            V2.setConstant(nan);
        }
    }

    return std::array<Vector3<Scalar>, 2>{V1, V2};
}

/// @brief Solve the Lambert problem (multi-revolution variant).
///
/// Finds the departure and arrival velocity vectors for a two-body transfer from
/// R1 to R2 in time dt, allowing Nrevs complete revolutions. NaN-poisons V1/V2 on
/// non-convergence (for Scalar=double) so callers can detect failure via `allFinite()`.
/// Also aliased as `lambert_izzo_multirev`.
///
/// @tparam Scalar Floating-point scalar type (double, or Eigen::Array for vectorized use).
/// @param[in] R1          Departure position vector (physical units).
/// @param[in] R2          Arrival position vector (physical units).
/// @param[in] dt          Time of flight (physical units, same as R1/R2).
/// @param[in] mu          Gravitational parameter (km³/s² or consistent units).
/// @param[in] longway     True to use the long-way (> π) transfer arc; false for short-way.
/// @param[in] Nrevs       Number of complete revolutions (0 = direct single-arc transfer).
/// @param[in] rightbranch True to use the right branch for multi-revolution solutions
///                        (only meaningful when Nrevs > 0).
/// @return `std::array<Vector3<Scalar>, 2>` = `{V1, V2}`, the departure and arrival
///         velocity vectors. For Scalar=double, NaN-poisoned on non-convergence.
/// @warning "NaN-with-success": see the identical warning on the
///          zero-revolution lambert_izzo() overload above — collinear R1/R2
///          set the normal to NaN and poison V1/V2 independently of the
///          Newton solve's exint.
/// @warning The theoretical maximum feasible revolution count for a given
///          transfer geometry/time-of-flight is never validated against the
///          caller-supplied `Nrevs`. Requesting more revolutions than the
///          transfer can support typically fails via Newton non-convergence
///          rather than an immediate, cheap rejection.
template <class Scalar>
std::array<Vector3<Scalar>, 2> lambert_izzo(const Vector3<Scalar> &R1, const Vector3<Scalar> &R2,
                                            Scalar dt, double mu, bool longway, int Nrevs,
                                            bool rightbranch) {

    Vector3<Scalar> V1;
    Vector3<Scalar> V2;
    int exitcode;
    lambert_izzo_impl(R1, R2, dt, mu, longway, Nrevs, rightbranch, V1, V2, exitcode);
    if constexpr (std::is_same_v<Scalar, double>) {
        if (exitcode != 0) [[unlikely]] {
            const Scalar nan = std::numeric_limits<double>::quiet_NaN();
            V1.setConstant(nan);
            V2.setConstant(nan);
        }
    }

    return std::array<Vector3<Scalar>, 2>{V1, V2};
}

} // namespace tycho::astro
