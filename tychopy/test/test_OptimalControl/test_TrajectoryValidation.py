"""
Validation tests for trajectoryless phases and malformed trajectory rows.

A phase without a trajectory must raise ValueError instead of crashing during
solve, calc_global_error, and the other entry points that index the trajectory;
an empty LGLInterpTable must do the same for interpolation and InterpFunction.
A trajectory or table row whose length differs from the expected dimension
must raise ValueError naming the first bad row and both lengths.
"""

import unittest

import _tychopy as ast
import numpy as np

vf = ast.vector_functions
oc = ast.optimal_control
solvs = ast.solvers


class SHO_Ode(oc.ode_x.ode):
    """Simple harmonic oscillator: x'' = -x. State (x, v)."""

    def __init__(self):
        args = oc.ODEArguments(2)
        x = args.x_var(0)
        v = args.x_var(1)
        xdot = v
        vdot = (-1.0) * x
        ode = vf.stack([xdot, vdot])
        super().__init__(ode, 2)


def _sho_guess():
    return [np.array([np.cos(t), -np.sin(t), t]) for t in np.linspace(0.0, 1.0, 20)]


def _quiet_ipm():
    return solvs.IpmSolver({"common.verbosity": "kSilent"})


class TestTrajectoryValidation(unittest.TestCase):
    def test_trajectoryless_phase_solve_raises(self):
        phase = SHO_Ode().phase("LGL3")
        with self.assertRaisesRegex(
            ValueError, r"No trajectory is set: call set_traj\(\) first\."
        ):
            phase.solve(_quiet_ipm())

    def test_trajectoryless_phase_solve_in_ocp_raises_with_phase_number(self):
        ocp = oc.OptimalControlProblem()
        ocp.add_phase(SHO_Ode().phase("LGL3", _sho_guess(), 4))
        ocp.add_phase(SHO_Ode().phase("LGL3"))
        with self.assertRaisesRegex(
            ValueError, r"No trajectory is set: call set_traj\(\) first\."
        ) as ctx:
            ocp.solve(_quiet_ipm())
        self.assertIn("phase 1", str(ctx.exception))

    def test_trajectoryless_calc_global_error_raises(self):
        phase = SHO_Ode().phase("LGL3")
        with self.assertRaisesRegex(
            ValueError, r"No trajectory is set: call set_traj\(\) first\."
        ):
            phase.calc_global_error()

    def test_empty_lgl_table_interpolate_raises(self):
        tab = oc.LGLInterpTable(2, 0, oc.TranscriptionModes.LGL3)
        with self.assertRaisesRegex(ValueError, r"empty"):
            tab.interpolate(0.0)
        with self.assertRaisesRegex(ValueError, r"empty"):
            tab.interpolate_deriv(0.0)

    def test_empty_lgl_table_interp_function_raises(self):
        tab = oc.LGLInterpTable(2, 0, oc.TranscriptionModes.LGL3)
        with self.assertRaisesRegex(ValueError, r"empty"):
            oc.InterpFunction(tab, range(0, 1))
        tab1 = oc.LGLInterpTable(1, 0, oc.TranscriptionModes.LGL3)
        with self.assertRaisesRegex(ValueError, r"empty"):
            oc.InterpFunction_1(tab1)

    def test_set_traj_short_row_raises_naming_row_and_lengths(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        bad = _sho_guess()
        bad[1] = bad[1][:2]
        with self.assertRaisesRegex(
            ValueError, r"Row 1 has length 2, expected 3"
        ):
            phase.set_traj(bad, 4)
        with self.assertRaisesRegex(
            ValueError, r"Row 1 has length 2, expected 3"
        ):
            phase.set_traj(bad)

    def test_lgl_table_short_row_raises_naming_row_and_lengths(self):
        tab = oc.LGLInterpTable(1, 0, oc.TranscriptionModes.LGL3)
        nodes = [
            np.array([0.0, 0.0]),
            np.array([1.0]),
            np.array([0.0, 1.0]),
        ]
        with self.assertRaisesRegex(
            ValueError, r"row 1 has length 1, expected 2"
        ):
            tab.load_even_data(nodes)
        with self.assertRaisesRegex(
            ValueError, r"row 1 has length 1, expected 2"
        ):
            tab.load_exact_data(nodes)

    def test_phase_solves_after_error_and_set_traj(self):
        phase = SHO_Ode().phase("LGL3")
        ipm = _quiet_ipm()
        with self.assertRaisesRegex(
            ValueError, r"No trajectory is set: call set_traj\(\) first\."
        ):
            phase.solve(ipm)

        phase.set_traj(_sho_guess(), 4)
        phase.add_boundary_value("Front", [0, 1, 2], [1.0, 0.0, 0.0])
        phase.add_boundary_value(
            "Back", [0, 1, 2], [np.cos(1.0), -np.sin(1.0), 1.0]
        )
        result = phase.solve(ipm, mode="feasible")
        self.assertTrue(result.converged())
        self.assertGreater(len(phase.return_traj()), 0)


if __name__ == "__main__":
    unittest.main()
