import unittest

import _tychopy as ast
import matplotlib.pyplot as plt
import numpy as np

vf = ast.vector_functions
oc = ast.optimal_control
sol = ast.solvers
Args = vf.Arguments
Tmodes = oc.TranscriptionModes
PhaseRegs = oc.PhaseRegionFlags


class FreeFlyingRobotODE(oc.ode_x_u.ode):
    def __init__(self, alpha, beta):
        Xvars = 6
        Uvars = 4
        ############################################################
        args = oc.ODEArguments(6, 4)
        theta = args[4]
        omega = args[5]
        u = args.u_vec()
        xdot = args.segment2(2)
        vscale = vf.sum_elems([u[0], u[1], u[2], u[3]], [1, -1, 1, -1])

        vdot = vf.stack([vf.cos(theta), vf.sin(theta)]) * vscale

        theta_dot = omega

        omega_dot = vf.sum_elems([u[0], u[1], u[2], u[3]], [alpha, -alpha, -beta, beta])
        ode = vf.stack([xdot, vdot, theta_dot, omega_dot])
        ##############################################################
        super().__init__(ode, Xvars, Uvars)

    class obj(vf.ScalarFunction):
        def __init__(self):
            u = Args(4)
            obj = u[0] + u[1] + u[2] + u[3]
            super().__init__(obj)


class test_FreeFlyingRobot(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.FinalObj = 7.9115
        self.MaxObjError = 0.01
        self.MaximumIters = 100

    def problem_impl(self, tmode, cmode, nsegs):
        ode = FreeFlyingRobotODE(0.2, 0.2)

        t0 = 0
        tf = 12

        X0 = np.array([-10, -10, 0, 0, np.pi / 2.0, 0, 0])
        XF = np.array([0, 0, 0, 0, 0, 0, tf])

        IG = []
        ts = np.linspace(0, tf, 100)

        for t in ts:
            T = np.zeros((11))
            T[0:7] = X0[0:7] + ((t - t0) / (tf - t0)) * (XF[0:7] - X0[0:7])
            T[7:11] = np.ones((4)) * 0.50
            IG.append(T)

        phase = ode.phase(tmode, IG, nsegs)
        phase.set_control_mode(cmode)
        phase.add_boundary_value("Front", range(0, 7), X0)
        phase.add_boundary_value("Back", range(0, 7), XF)
        phase.add_lu_var_bounds("Path", range(7, 11), 0.0, 1.0)
        phase.add_integral_objective(Args(4).sum(), range(7, 11))
        ipm = sol.IpmSolver(
            {
                "common.optimality_tol": 1.0e-9,
                "termination.complementarity_tol": 1.0e-6,
                "common.feasibility_tol": 1.0e-9,
                "common.verbosity": "kSilent",
            }
        )
        Result = phase.solve(ipm)

        Obj = Result.objective()
        ObjError = abs(Obj - self.FinalObj)

        self.assertIn(
            Result.status,
            (
                ast.solvers.SolveStatus.kOptimal,
                ast.solvers.SolveStatus.kAcceptable,
            ),
            "Problem did not converge",
        )

        self.assertLess(
            Result.iterations(),
            self.MaximumIters,
            "Optimizer iterations exceeded expected maximum",
        )

        self.assertLess(
            ObjError,
            self.MaxObjError,
            "Final objective significantly differs from known answer",
        )

    def test_FullProblem(self):

        tmodes = ["LGL3", "LGL5", "LGL7", "Trapezoidal"]
        nsegs = [256, 256, 256, 256]
        for tmode, nseg in zip(tmodes, nsegs):
            with self.subTest(TranscriptionMode=tmode):
                with self.subTest(cmode="HighestOrderSpline"):
                    self.problem_impl(tmode, "HighestOrderSpline", nseg)
                with self.subTest(cmode="BlockConstant"):
                    self.problem_impl(tmode, "BlockConstant", nseg)


if __name__ == "__main__":
    unittest.main(exit=False)
