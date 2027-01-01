"""Tests for Phase.get_defect."""

import unittest

import _tychopy as ast
import numpy as np

vf = ast.vector_functions
oc = ast.optimal_control


class _LinearControlODE(oc.ode_x_u.ode):
    """x' = v, v' = u."""

    def __init__(self):
        args = oc.ODEArguments(2, 1)
        v = args.x_var(1)
        u = args.u_var(0)
        super().__init__(vf.stack([v, u]), 2, 1)


class TestGetDefect(unittest.TestCase):
    def test_trapezoidal_differs_from_lgl3_for_linear_control(self):
        ode = _LinearControlODE()
        trap = ode.phase("Trapezoidal")
        lgl3 = ode.phase("LGL3")

        # u(t) = t on [0, 1] gives v(t) = t^2 / 2 and x(t) = t^3 / 6.
        x = np.array([0.0, 0.0, 0.0, 0.0, 1.0 / 6.0, 0.5, 1.0, 1.0])
        trap_val = np.asarray(trap.get_defect().compute(x), dtype=float)
        lgl3_val = np.asarray(lgl3.get_defect().compute(x), dtype=float)

        self.assertEqual(trap_val.shape, (2,))
        self.assertAlmostEqual(lgl3_val[0], 0.0, places=12)
        self.assertAlmostEqual(trap_val[0] - lgl3_val[0], 1.0 / 12.0, places=12)

    def test_kepler_circular_defect(self):
        ode = ast.astro.kepler.ode(1.0)
        t = 1.0
        circular = np.array(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            + [np.cos(t), np.sin(t), 0.0, -np.sin(t), np.cos(t), 0.0, t]
        )
        for use_kepler in (True, False):
            with self.subTest(use_kepler_propagator=use_kepler):
                phase = ode.phase("CentralShooting")
                phase.use_kepler_propagator = use_kepler
                defect = np.asarray(phase.get_defect().compute(circular), dtype=float)
                self.assertEqual(defect.shape, (6,))
                self.assertLess(np.max(np.abs(defect)), 1e-10)


if __name__ == "__main__":
    unittest.main()
