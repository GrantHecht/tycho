"""
Validation tests for trajectoryless phases and malformed trajectory rows.

A phase without a trajectory must raise ValueError instead of crashing during
solve, calc_global_error, and the other entry points that index the trajectory;
an empty LGLInterpTable must do the same for interpolation and InterpFunction.
A trajectory or table row whose length differs from the expected dimension
must raise ValueError naming the first bad row and both lengths.
A set_traj that fails must leave the phase usable, and calc_global_error must
use the controls of the current trajectory.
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


def _unit_table():
    """A table with the value 1 for times in [0, 2]; it raises outside."""
    return vf.InterpTable1D(np.linspace(0.0, 2.0, 21), np.ones(21), kind="linear")


class TabulatedSHO_Ode(oc.ode_x.ode):
    """x'' = -k(t) x with k from a table. State (x, v)."""

    def __init__(self):
        args = oc.ODEArguments(2)
        x = args.x_var(0)
        v = args.x_var(1)
        t = args.t_var()
        super().__init__(vf.stack([v, (-1.0) * x * _unit_table()(t)]), 2)


class TabulatedPendulum_Ode(oc.ode_x_u.ode):
    """x'' = u - k(t) sin(x) with k from a table. State (x, v), control u."""

    def __init__(self):
        args = oc.ODEArguments(2, 1)
        x = args.x_var(0)
        v = args.x_var(1)
        u = args.u_var(0)
        t = args.t_var()
        super().__init__(vf.stack([v, u - vf.sin(x) * _unit_table()(t)]), 2, 1)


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

    def test_empty_lgl_table_interp_function_raises_on_evaluation(self):
        tab = oc.LGLInterpTable(2, 0, oc.TranscriptionModes.LGL3)
        fn = oc.InterpFunction(tab, range(0, 1))
        with self.assertRaisesRegex(ValueError, r"empty"):
            fn.compute([0.0])
        tab1 = oc.LGLInterpTable(1, 0, oc.TranscriptionModes.LGL3)
        fn1 = oc.InterpFunction_1(tab1)
        with self.assertRaisesRegex(ValueError, r"empty"):
            fn1.compute([0.0])

    def test_set_traj_short_row_raises_naming_row_and_lengths(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        bad = _sho_guess()
        bad[1] = bad[1][:2]
        with self.assertRaisesRegex(ValueError, r"Row 1 has length 2, expected 3"):
            phase.set_traj(bad, 4)
        with self.assertRaisesRegex(ValueError, r"Row 1 has length 2, expected 3"):
            phase.set_traj(bad)

    def test_lgl_table_short_row_raises_naming_row_and_lengths(self):
        tab = oc.LGLInterpTable(1, 0, oc.TranscriptionModes.LGL3)
        nodes = [
            np.array([0.0, 0.0]),
            np.array([1.0]),
            np.array([0.0, 1.0]),
        ]
        with self.assertRaisesRegex(ValueError, r"row 1 has length 1, expected 2"):
            tab.load_even_data(nodes)
        with self.assertRaisesRegex(ValueError, r"row 1 has length 1, expected 2"):
            tab.load_uneven_data(2, nodes)

    def test_lgl_table_refuses_bad_segment_and_node_counts(self):
        tab = oc.LGLInterpTable(1, 0, oc.TranscriptionModes.LGL5)
        nodes = [np.array([np.sin(t), t]) for t in np.linspace(0.0, 1.0, 9)]
        tab.load_even_data(nodes)
        before = tab.interpolate(0.37)
        for dnum in (0, -1):
            with self.assertRaisesRegex(
                ValueError, rf"dnum must be at least 1, got {dnum}"
            ):
                tab.load_uneven_data(dnum, nodes)
        with self.assertRaisesRegex(ValueError, r"at least 2 nodes, got 1"):
            tab.load_uneven_data(4, nodes[:1])
        np.testing.assert_array_equal(tab.interpolate(0.37), before)

    def test_set_traj_and_refine_traj_reject_bad_bins(self):
        guess = _sho_guess()
        phase = SHO_Ode().phase("LGL3", guess, 4)
        before = phase.return_traj().copy()
        border_order = r"Bin border \d+ is .*larger than the one before it"
        bad_bins = (
            (
                "negative count",
                [0.0, 0.5, 1.0],
                [-1, 4],
                r"Bin 0 must have at least 1 segment, got -1",
            ),
            (
                "zero count",
                [0.0, 0.5, 1.0],
                [0, 2],
                r"Bin 0 must have at least 1 segment, got 0",
            ),
            (
                "falling borders",
                [0.0, 0.6, 0.4, 1.0],
                [1, 1, 1],
                border_order,
            ),
            (
                "equal borders",
                [0.0, 0.5, 0.5, 1.0],
                [1, 1, 1],
                border_order,
            ),
            (
                "equal borders after rounding",
                [-1e-10, 0.0, 1.0],
                [1, 1],
                border_order,
            ),
            ("NaN border", [0.0, np.nan, 1.0], [1, 1], r"Bin border 1 must be finite"),
            (
                "starts off zero",
                [0.1, 1.0],
                [2],
                r"The first bin border must be 0, got 0\.1",
            ),
            (
                "ends off one",
                [0.0, 0.9],
                [2],
                r"The last bin border must be 1, got 0\.9",
            ),
            ("no borders", [0.0], [], r"At least one bin is needed"),
        )
        for name, bins, counts, pattern in bad_bins:
            for lerp in (False, True):
                with self.subTest(case=name, lerp=lerp):
                    with self.assertRaisesRegex(ValueError, pattern):
                        phase.set_traj(guess, bins, counts, lerp)
                    with self.assertRaisesRegex(ValueError, pattern):
                        phase.refine_traj_manual(bins, counts)
                    np.testing.assert_array_equal(phase.return_traj(), before)

    def test_set_traj_equal_endpoint_times_raises(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        before = phase.return_traj().copy()
        times = np.linspace(0.0, 1.0, 19)
        bad = [np.array([np.cos(t), -np.sin(t), t]) for t in times]
        bad[-1][2] = bad[0][2]
        for name, call in (
            ("mesh", lambda: phase.set_traj(bad)),
            ("segments", lambda: phase.set_traj(bad, 4)),
            ("lerp", lambda: phase.set_traj(bad, 4, True)),
        ):
            with self.subTest(call=name):
                with self.assertRaisesRegex(
                    ValueError, r"First and last trajectory times are equal"
                ):
                    call()
                np.testing.assert_array_equal(phase.return_traj(), before)

    def test_set_traj_running_back_in_time_reports_times(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        before = phase.return_traj().copy()
        bad = [node.copy() for node in _sho_guess()]
        bad[10][2] = bad[9][2] - 0.1
        for name, call in (
            ("mesh", lambda: phase.set_traj(bad)),
            ("segments", lambda: phase.set_traj(bad, 4)),
            ("lerp", lambda: phase.set_traj(bad, 4, True)),
        ):
            with self.subTest(call=name):
                with self.assertRaisesRegex(
                    ValueError, r"Non monotonic time coordinates"
                ):
                    call()
                np.testing.assert_array_equal(phase.return_traj(), before)

    def test_set_traj_single_node_raises_node_count(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        for call in (
            lambda: phase.set_traj(_sho_guess()[:1]),
            lambda: phase.set_traj(_sho_guess()[:1], 4),
        ):
            with self.assertRaisesRegex(ValueError, r"at least 2 nodes, got 1"):
                call()

    def test_set_traj_nonfinite_value_raises(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        for value in (np.nan, np.inf):
            bad = [node.copy() for node in _sho_guess()]
            bad[-1][2] = value
            for call in (
                lambda: phase.set_traj(bad),
                lambda: phase.set_traj(bad, 4),
            ):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(
                        ValueError, r"NaN or infinite value detected"
                    ):
                        call()

    def test_set_traj_overflowing_counts_raise(self):
        guess = _sho_guess()
        phase = SHO_Ode().phase("LGL3", guess, 4)
        before = phase.return_traj().copy()
        bins = [0.0, 0.25, 0.5, 0.75, 1.0]
        counts = [2**31 - 1, 2**31 - 1, 2, 4]
        pattern = r"number of nodes.*too large"
        with self.assertRaisesRegex(ValueError, pattern):
            phase.set_traj(guess, bins, counts, True)
        with self.assertRaisesRegex(ValueError, pattern):
            phase.refine_traj_manual(bins, counts)
        np.testing.assert_array_equal(phase.return_traj(), before)

    def test_refine_traj_one_segment_works(self):
        guess = _sho_guess()
        phase = SHO_Ode().phase("LGL3", guess, 4)
        phase.refine_traj_manual(1)
        self.assertEqual(len(phase.return_traj()), 2)
        phase = SHO_Ode().phase("LGL3", guess, 4)
        traj = phase.refine_traj_equal(1)
        self.assertEqual(len(traj), 2)

    def test_refine_traj_equal_rejects_nonpositive_n(self):
        phase = SHO_Ode().phase("LGL3", _sho_guess(), 4)
        before = phase.return_traj().copy()
        for n in (0, -3):
            with self.subTest(n=n):
                with self.assertRaisesRegex(ValueError, r"at least 1"):
                    phase.refine_traj_equal(n)
                np.testing.assert_array_equal(phase.return_traj(), before)

    def test_phase_solves_after_failed_set_traj(self):
        guess = _sho_guess()
        outside = [node + np.array([0.0, 0.0, 5.0]) for node in guess]
        for mode, nodes_per_segment in (("LGL5", 2), ("LGL7", 3)):
            with self.subTest(TranscriptionMode=mode):
                num_nodes = 8 * nodes_per_segment + 1
                phase = TabulatedSHO_Ode().phase(mode, guess, 8)
                self.assertEqual(len(phase.return_traj()), num_nodes)
                phase.add_boundary_value("Front", [0, 1, 2], [1.0, 0.0, 0.0])
                phase.add_boundary_value("Back", [2], [1.0])

                with self.assertRaises(RuntimeError):
                    phase.set_traj(outside, 8)
                self.assertEqual(len(phase.return_traj()), num_nodes)

                phase.set_traj(guess, 8)
                self.assertEqual(len(phase.return_traj()), num_nodes)
                result = phase.solve(_quiet_ipm(), mode="feasible")
                self.assertEqual(result.status, solvs.SolveStatus.kOptimal)
                final = phase.return_traj()[-1]
                np.testing.assert_allclose(
                    final, [np.cos(1.0), -np.sin(1.0), 1.0], atol=1.0e-8
                )

    def test_calc_global_error_uses_current_controls(self):
        guess = [np.array([t, 1.0, t, 0.0]) for t in np.linspace(0.0, 1.0, 50)]
        outside = [node + np.array([0.0, 0.0, 5.0, 0.0]) for node in guess]
        for control_mode in ("HighestOrderSpline", "NoSpline", "BlockConstant"):
            for auto_scaling in (False, True):
                with self.subTest(ControlMode=control_mode, scaled=auto_scaling):
                    phase = TabulatedPendulum_Ode().phase("LGL5", guess, 20)
                    phase.set_control_mode(control_mode)
                    if auto_scaling:
                        phase.set_auto_scaling(True)
                        phase.set_units(np.array([2.0, 3.0, 4.0, 5.0]))
                    phase.add_boundary_value("Front", [0, 1, 2], [0.0, 0.0, 0.0])
                    phase.add_boundary_value("Back", [0, 1, 2], [1.0, 0.0, 1.0])
                    phase.add_integral_objective(vf.Arguments(1)[0] ** 2, [3])
                    result = phase.solve(_quiet_ipm())
                    self.assertEqual(result.status, solvs.SolveStatus.kOptimal)

                    error = phase.calc_global_error()
                    self.assertLess(np.max(error), 1.0e-9)

                    phase.return_traj_range(5, 0.0, 1.0)
                    np.testing.assert_array_equal(phase.calc_global_error(), error)

                    with self.assertRaises(RuntimeError):
                        phase.set_traj(outside, 20)
                    np.testing.assert_array_equal(phase.calc_global_error(), error)

    def test_phase_solves_after_error_and_set_traj(self):
        phase = SHO_Ode().phase("LGL3")
        ipm = _quiet_ipm()
        with self.assertRaisesRegex(
            ValueError, r"No trajectory is set: call set_traj\(\) first\."
        ):
            phase.solve(ipm)

        phase.set_traj(_sho_guess(), 4)
        phase.add_boundary_value("Front", [0, 1, 2], [1.0, 0.0, 0.0])
        phase.add_boundary_value("Back", [0, 1, 2], [np.cos(1.0), -np.sin(1.0), 1.0])
        result = phase.solve(ipm, mode="feasible")
        self.assertTrue(result.converged())
        self.assertGreater(len(phase.return_traj()), 0)


if __name__ == "__main__":
    unittest.main()
