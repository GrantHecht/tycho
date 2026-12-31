import unittest

import _tychopy as ast
import matplotlib.pyplot as plt
import numpy as np

vf = ast.vector_functions
oc = ast.optimal_control
Args = vf.Arguments
Tmodes = oc.TranscriptionModes
PhaseRegs = oc.PhaseRegionFlags
Cmodes = oc.ControlModes


################### Non Dimensionalize ##################################
g0 = 32.2
W = 203000

Lstar = 100000.0  ## feet
Tstar = 60.0  ## sec
Mstar = W / g0  ## slugs

Vstar = Lstar / Tstar
Fstar = Mstar * Lstar / (Tstar**2)
Astar = Lstar / (Tstar**2)
Rhostar = Mstar / (Lstar**3)
BTUstar = 778.0 * Lstar * Fstar
Mustar = (Lstar**3) / (Tstar**2)

tmax = 2500 / Tstar
Re = 20902900 / Lstar
S = 2690.0 / (Lstar**2)
m = (W / g0) / Mstar
mu = (0.140765e17) / Mustar
rho0 = 0.002378 / Rhostar
h_ref = 23800 / Lstar

a0 = -0.20704
a1 = 0.029244

b0 = 0.07854
b1 = -0.61592e-2
b2 = 0.621408e-3

c0 = 1.0672181
c1 = -0.19213774e-1
c2 = 0.21286289e-3
c3 = -0.10117e-5

Qlimit = 70.0


##############################################################################
class ShuttleReentry(oc.ode_x_u.ode):
    def __init__(self):
        ############################################################
        args = oc.ODEArguments(5, 2)

        h = args.x_var(0)
        theta = args.x_var(1)
        v = args.x_var(2)
        gamma = args.x_var(3)
        psi = args.x_var(4)

        h, theta, v, gamma, psi = args.x_vec().tolist()

        alpha = args.u_var(0)
        beta = args.u_var(1)

        alphadeg = (180.0 / np.pi) * alpha

        CL = a0 + a1 * alphadeg
        CD = b0 + b1 * alphadeg + b2 * (alphadeg**2)
        rho = rho0 * vf.exp(-h / h_ref)
        r = h + Re

        L = 0.5 * CL * S * rho * (v**2)
        D = 0.5 * CD * S * rho * (v**2)
        g = mu / (r**2)

        sgam = vf.sin(gamma)
        cgam = vf.cos(gamma)

        sbet = vf.sin(beta)
        cbet = vf.cos(beta)

        spsi = vf.sin(psi)
        cpsi = vf.cos(psi)
        tantheta = vf.tan(theta)

        hdot = v * sgam
        thetadot = (v / r) * cgam * cpsi
        vdot = -D / m - g * sgam
        gammadot = (L / (m * v)) * cbet + cgam * (v / r - g / v)
        psidot = L * sbet / (m * v * cgam) + (v / (r)) * cgam * spsi * tantheta

        ode = vf.stack([hdot, thetadot, vdot, gammadot, psidot])
        ##############################################################
        super().__init__(ode, 5, 2)


def QFunc():
    h, v, alpha = Args(3).tolist()
    alphadeg = (180.0 / np.pi) * alpha
    rhodim = rho0 * vf.exp(-h / h_ref) * Rhostar
    vdim = v * Vstar

    qr = 17700 * vf.sqrt(rhodim) * ((0.0001 * vdim) ** 3.07)
    qa = c0 + c1 * alphadeg + c2 * (alphadeg**2) + c3 * (alphadeg**3)

    return qa * qr


class test_Reentry(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.NumSegments1 = 64
        self.NumSegments2 = 256

        self.FinalObj1 = -0.5958800738629952
        self.MaxObjError1 = 0.01

        self.FinalObj2 = -0.534620087611498
        self.MaxObjError2 = 0.01

        self.MaximumIters1 = 250
        self.MaximumIters2 = 50

    def problem_impl(self, tmode, cmode, nsegs, errest):

        ##########################################################################
        tf = 1000 / Tstar

        ht0 = 260000 / Lstar
        htf = 80000 / Lstar
        vt0 = 25600 / Vstar
        vtf = 2500 / Vstar

        thetaf = (vt0 * tf + 0.5 * (vtf - vt0) * tf) / Re

        gammat0 = np.deg2rad(-1.0)
        gammatf = np.deg2rad(-5.0)
        psit0 = np.deg2rad(90.0)

        ts = np.linspace(0, tf, 200)

        TrajIG = []
        for t in ts:
            X = np.zeros((8))
            X[0] = ht0 * (1 - t / tf) + htf * t / tf
            X[1] = thetaf * t / tf
            X[2] = vt0 * (1 - t / tf) + vtf * t / tf
            X[3] = gammat0 * (1 - t / tf) + gammatf * t / tf
            X[4] = psit0
            X[5] = t
            X[6] = 0.00
            X[7] = 0.00
            TrajIG.append(np.copy(X))

        ################################################################

        ode = ShuttleReentry()

        phase = ode.phase(tmode, TrajIG, nsegs)
        phase.set_control_mode(cmode)

        phase.add_boundary_value("Front", range(0, 6), TrajIG[0][0:6])
        phase.add_lu_var_bounds("Path", [1, 3], np.deg2rad(-89.0), np.deg2rad(89.0))
        phase.add_lu_var_bound("Path", 6, np.deg2rad(-90.0), np.deg2rad(90.0))
        phase.add_lu_var_bound("Path", 7, np.deg2rad(-90.0), np.deg2rad(1.0))
        phase.add_upper_delta_time_bound(tmax, 1.0)
        phase.add_boundary_value("Back", [0, 2, 3], [htf, vtf, gammatf])
        phase.add_delta_var_objective(1, -1.0)

        ipm = ast.solvers.IpmSolver(
            {
                "common.feasibility_tol": 1.0e-8,
                "termination.acceptable_iterations": 100,
                "common.verbosity": "kSilent",
                "common.threads": 1,
            }
        )

        phase.adaptive_mesh = True
        phase.mesh_error_estimator = errest
        phase.mesh_inc_factor = 5
        phase.mesh_tol = 1.0e-7
        phase.print_mesh_info = False
        phase.set_num_partitions(1)
        Result1 = phase.solve(ipm, mode="optimal", presolve=True)

        Mconv1 = phase.mesh_converged

        self.assertEqual(
            Result1.status,
            ast.solvers.SolveStatus.kOptimal,
            "Problem did not converge",
        )

        self.assertTrue(Mconv1, "Problem Mesh did not converge converge")

        self.assertLess(
            Result1.iterations(),
            self.MaximumIters1,
            "Optimizer iterations exceeded expected maximum",
        )

        Obj1 = Result1.objective()
        ObjError1 = abs(Obj1 - self.FinalObj1)
        self.assertLess(
            ObjError1,
            self.MaxObjError1,
            "Final objective significantly differs from known answer",
        )

        phase.add_upper_func_bound("Path", QFunc(), [0, 2, 6], Qlimit, 1 / Qlimit)
        Result2 = phase.solve(ipm)
        Mconv2 = phase.mesh_converged

        self.assertEqual(
            Result2.status,
            ast.solvers.SolveStatus.kOptimal,
            "Problem did not converge",
        )

        self.assertTrue(Mconv2, "Problem Mesh did not converge converge")

        self.assertLess(
            Result2.iterations(),
            self.MaximumIters2,
            "Optimizer iterations exceeded expected maximum",
        )

        Obj2 = Result2.objective()
        ObjError2 = abs(Obj2 - self.FinalObj2)
        self.assertLess(
            ObjError2,
            self.MaxObjError2,
            "Final objective significantly differs from known answer",
        )

    def test_FullProblem(self):

        tmodes = ["LGL3", "LGL5", "LGL7"]
        nsegs = [40, 20, 15]

        for tmode, nseg in zip(tmodes, nsegs):
            with self.subTest(TranscriptionMode=tmode):
                with self.subTest(errorest="deboor"):
                    self.problem_impl(
                        tmode,
                        "HighestOrderSpline",
                        nseg,
                        oc.MeshErrorEstimators.DEBOOR,
                    )
                with self.subTest(errorest="integrator"):
                    self.problem_impl(
                        tmode,
                        "HighestOrderSpline",
                        nseg,
                        oc.MeshErrorEstimators.INTEGRATOR,
                    )

        """
        for tmode in ["LGL3","LGL5","LGL7","Trapezoidal"]:
            with self.subTest(TranscriptionMode=tmode):
                with self.subTest(cmode="HighestOrderSpline"):
                    self.problem_impl(tmode,"HighestOrderSpline")
                with self.subTest(cmode="BlockConstant"):
                    self.problem_impl(tmode,"BlockConstant")

        """


if __name__ == "__main__":
    unittest.main(exit=False)
