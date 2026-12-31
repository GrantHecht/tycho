"""Regression test: Cartesian-to-classical conversions stay finite at apsides.

Random elliptic orbits sampled exactly at periapsis and apoapsis can have the
acos() arguments in ``cartesian_to_classic`` and ``cartesian_to_classic_true``
pushed marginally outside [-1, 1] by round-off.  The bound functions must clamp
those arguments instead of returning NaN, and the recovered anomaly must match
0 (periapsis) or pi (apoapsis) modulo 2*pi.
"""

import numpy as np

from tychopy import astro

MU = 398600.4418  # Earth, km^3/s^2


def test_bound_functions_finite_at_apsides():
    rng = np.random.default_rng(12345)
    count = 300

    semi_major = 7000.0 + 33000.0 * rng.random(count)
    ecc = 0.01 + 0.89 * rng.random(count)
    inc = np.pi * rng.random(count)
    raan = 2.0 * np.pi * rng.random(count)
    argp = 2.0 * np.pi * rng.random(count)

    for k in range(count):
        for expected_anomaly in (0.0, np.pi):
            oe = np.array(
                [
                    semi_major[k],
                    ecc[k],
                    inc[k],
                    raan[k],
                    argp[k],
                    expected_anomaly,
                ]
            )
            rv = astro.classic_to_cartesian(oe, MU)
            for func in (
                astro.cartesian_to_classic,
                astro.cartesian_to_classic_true,
            ):
                out = np.asarray(func(rv, MU), dtype=float)
                assert np.all(np.isfinite(out)), (func.__name__, k, expected_anomaly)
                diff = (out[5] - expected_anomaly + np.pi) % (2.0 * np.pi) - np.pi
                assert abs(diff) < 1e-6, (func.__name__, k, expected_anomaly, out[5])


def test_bound_functions_propagate_nan():
    rv = np.full(6, np.nan)
    for func in (astro.cartesian_to_classic, astro.cartesian_to_classic_true):
        out = np.asarray(func(rv, MU), dtype=float)
        assert np.all(np.isnan(out)), func.__name__
