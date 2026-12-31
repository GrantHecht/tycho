import unittest

import _tychopy as ast
import numpy as np

vf = ast.vector_functions
oc = ast.optimal_control
Args = vf.Arguments
Tmodes = oc.TranscriptionModes
PhaseRegs = oc.PhaseRegionFlags
Cmodes = oc.ControlModes


##########################################

g0 = 9.81
Lstar = 1000  ## m
Tstar = 60.0  ## sec
Mstar = 10  ## kgs
Astar = Lstar / Tstar**2
Vstar = Lstar / Tstar
Rhostar = Mstar / Lstar**3
Estar = Mstar * (Vstar**2)


CD = 0.5
RhoAir = 1.225 / Rhostar
RhoIron = 7870 / Rhostar
h_scale = 8.44e3 / Lstar
E0 = 400000 / Estar
g = g0 / Astar

###########################################


def MFunc(rad, RhoIron):
    return (4 / 3) * (np.pi * RhoIron) * (rad**3)


def SFunc(rad):
    return np.pi * (rad**2)


##############################################################################


class Cannon(oc.ode_x_u_p.ode):
    def __init__(self, CD, RhoAir, RhoIron, h_scale, g):
        ############################################################
        args = oc.ODEArguments(4, 0, 1)

        v = args.x_var(0)
        gamma = args.x_var(1)
        h = args.x_var(2)
        r = args.x_var(3)

        rad = args.p_var(0)

        S = SFunc(rad)
        M = MFunc(rad, RhoIron)

        rho = RhoAir * vf.exp(-h / h_scale)

        D = (0.5 * CD) * rho * (v**2) * S

        vdot = -D / M - g * vf.sin(gamma)
        gammadot = -g * vf.cos(gamma) / v
        hdot = v * vf.sin(gamma)
        rdot = v * vf.cos(gamma)

        ode = vf.stack([vdot, gammadot, hdot, rdot])
        ##############################################################
        super().__init__(ode, 4, 0, 1)


def EFunc():
    v, rad = Args(2).tolist()
    M = MFunc(rad, RhoIron)
    E = 0.5 * M * (v**2)
    return E - E0


##############################################################################


class test_MultiPhaseCannon(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.FinalObj = -3280.2039356471037
        self.MaxObjError = 1.0
        # Native variable bounds converge in more iterations than the old
        # inequality-row lowering (observed 26 on LGL3/LGL5, 27 on LGL7/Trapezoidal,
        # vs. under 25 previously).
        self.MaximumIters = 35
        self.NumSegments = 64

    def problem_impl(self, tmode, nsegs):

        rad0 = 0.1 / Lstar
        h0 = 100 / Lstar
        r0 = 0
        m0 = MFunc(rad0, RhoIron)
        gamma0 = np.deg2rad(45)
        v0 = np.sqrt(2 * E0 / m0) * 0.99

        ode = Cannon(CD, RhoAir, RhoIron, h_scale, g)
        integ = ode.integrator(0.01)
        integ.adaptive = True

        IG = np.zeros((6))
        IG[0] = v0
        IG[1] = gamma0
        IG[2] = h0
        IG[3] = r0
        IG[5] = rad0

        AscentIG = integ.integrate_dense(
            IG, 60 / Tstar, 1000, lambda x: x[0] * np.sin(x[1]) < 0
        )
        DescentIG = integ.integrate_dense(
            AscentIG[-1], AscentIG[-1][4] + 30 / Tstar, 1000, lambda x: x[2] < 0
        )

        ##########################################################################

        aphase = ode.phase(tmode, AscentIG, nsegs)
        aphase.add_lower_var_bound("ODEParams", 0, 0.01 / Lstar)
        aphase.add_lower_var_bound("Front", 1, 0.0)
        aphase.add_boundary_value("Front", [2, 3, 4], [h0, r0, 0])

        aphase.add_inequal_con("Front", EFunc() * 0.01, [0], [0], [])
        aphase.add_boundary_value("Back", [1], [0.0])

        dphase = ode.phase(tmode, DescentIG, nsegs)
        dphase.add_boundary_value("Back", [2], [0.0])
        dphase.add_value_objective("Back", 3, -1.0)

        ocp = oc.OptimalControlProblem()
        ocp.add_phase(aphase)
        ocp.add_phase(dphase)

        ocp.add_forward_link_equal_con(
            aphase, dphase, [0, 1, 2, 3, 4], auto_scale="auto"
        )
        ocp.add_direct_link_equal_con(
            aphase, "ODEParams", [0], dphase, "ODEParams", [0], auto_scale="auto"
        )

        ipm = ast.solvers.IpmSolver(
            {
                "common.verbosity": "kSilent",
                "common.threads": 1,
                "linear.ordering": "kMinimumDegree",
            }
        )
        ocp.set_num_partitions(1)

        Result = ocp.solve(ipm)

        Ascent = aphase.return_traj()
        Descent = dphase.return_traj()

        Obj = Result.objective() * Lstar
        ObjError = abs(Obj - self.FinalObj)

        self.assertEqual(
            Result.status,
            ast.solvers.SolveStatus.kOptimal,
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

        tmodes = ["LGL3", "LGL5", "LGL7", "Trapezoidal", "CentralShooting"]
        nsegs = [16, 16, 16, 128, 8]

        for tmode, nseg in zip(tmodes, nsegs):
            with self.subTest(TranscriptionMode=tmode):
                self.problem_impl(tmode, nseg)


##############################################################################
if __name__ == "__main__":
    unittest.main(exit=False)
