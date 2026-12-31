import unittest

import numpy as np

import tychopy as ast

vf = ast.vector_functions
oc = ast.optimal_control
Args = vf.Arguments
Tmodes = oc.TranscriptionModes
PhaseRegs = oc.PhaseRegionFlags
Cmodes = oc.ControlModes


############################################################################

g0 = 9.80665
Lstar = 6378145  ## m   Radius of Earth
Tstar = 961.0  ## sec Engine Burn Time
Mstar = 301454.0  ## kgs Inital Mass of Rocket


Astar = Lstar / Tstar**2
Vstar = Lstar / Tstar
Rhostar = Mstar / Lstar**3
Estar = Mstar * (Vstar**2)
Mustar = (Lstar**3) / (Tstar**2)
Fstar = Astar * Mstar
#############################################################################

mu = 3.986012e14 / Mustar
Re = 6378145 / Lstar
We = 7.29211585e-5 * Tstar

RhoAir = 1.225 / Rhostar
h_scale = 7200 / Lstar
g = g0 / Astar


CD = 0.5
S = 4 * np.pi / Lstar**2


TS = 628500 / Fstar
T1 = 1083100 / Fstar
T2 = 110094 / Fstar

IS = 283.33364 / Tstar
I1 = 301.68 / Tstar
I2 = 467.21 / Tstar

tS = 75.2 / Tstar
t1 = 261 / Tstar
t2 = 700 / Tstar


TMS = 19290 / Mstar
TM1 = 104380 / Mstar
TM2 = 19300 / Mstar
TMPay = 4164 / Mstar


PMS = 17010 / Mstar
PM1 = 95550 / Mstar
PM2 = 16820 / Mstar

SMS = TMS - PMS
SM1 = TM1 - PM1
SM2 = TM2 - PM2

T_phase1 = 6 * TS + T1
T_phase2 = 3 * TS + T1
T_phase3 = T1
T_phase4 = T2

mdot_phase1 = (6 * TS / IS + T1 / I1) / g
mdot_phase2 = (3 * TS / IS + T1 / I1) / g
mdot_phase3 = T1 / (g * I1)
mdot_phase4 = T2 / (g * I2)


tf_phase1 = tS
tf_phase2 = 2 * tS
tf_phase3 = t1
tf_phase4 = t1 + t2

m0_phase1 = 9 * TMS + TM1 + TM2 + TMPay
mf_phase1 = m0_phase1 - 6 * PMS - (tS / t1) * PM1

m0_phase2 = mf_phase1 - 6 * SMS
mf_phase2 = m0_phase2 - 3 * PMS - (tS / t1) * PM1

m0_phase3 = mf_phase2 - 3 * SMS
mf_phase3 = m0_phase3 - (1 - 2 * tS / t1) * PM1

m0_phase4 = mf_phase3 - SM1
mf_phase4 = m0_phase4 - PM2


##############################################################################
class Delta3(oc.ODEBase):
    def __init__(self, T, mdot):
        ####################################################
        args = oc.ODEArguments(7, 3)

        r = args.x_vec().head3()
        v = args.x_vec().segment3(3)
        m = args.x_var(6)
        u = args.tail3().normalized()

        h = r.norm() - Re
        rho = RhoAir * vf.exp(-h / h_scale)
        vr = v + r.cross(np.array([0, 0, We]))
        D = (-0.5 * CD * S) * rho * (vr * vr.norm())

        rdot = v
        vdot = (-mu) * r.normalized_power3() + (T * u + D) / m

        ode = vf.stack(rdot, vdot, -mdot)
        ####################################################
        super().__init__(ode, 7, 3)


def TargetOrbit(at, et, it, Ot, Wt):
    rvec, vvec = Args(6).tolist([(0, 3), (3, 3)])

    hvec = rvec.cross(vvec)
    nvec = vf.cross([0, 0, 1], hvec)

    r = rvec.norm()
    v = vvec.norm()

    eps = 0.5 * (v**2) - mu / r

    a = -0.5 * mu / eps

    evec = vvec.cross(hvec) / mu - rvec.normalized()

    i = vf.arccos(hvec.normalized()[2])

    Omega = vf.arccos(nvec.normalized()[0])
    Omega = vf.ifelse(nvec[1] > 0, Omega, 2 * np.pi - Omega)
    W = vf.arccos(nvec.normalized().dot(evec.normalized()))
    W = vf.ifelse(evec[2] > 0, W, 2 * np.pi - W)
    return vf.stack([a - at, evec.norm() - et, i - it, Omega - Ot, W - Wt])


##############################################################################
class test_Delta3Launch(unittest.TestCase):
    @classmethod
    def setUpClass(self):

        self.FinalObj = 7529.749892668763
        self.MaximumIters = 100

    def problem_impl(self, tmode, cmode, nsegs, errest):
        at = 24361140 / Lstar
        et = 0.7308
        Ot = np.deg2rad(269.8)
        Wt = np.deg2rad(130.5)
        istart = np.deg2rad(28.5)

        y0 = np.zeros((6))
        y0[0:3] = np.array([np.cos(istart), 0, np.sin(istart)]) * Re
        y0[3:6] = -np.cross(y0[0:3], np.array([0, 0, We]))
        y0[3] += 0.0001 / Vstar

        M0 = -0.05
        OEF = [at, et, istart, Ot, Wt, M0]
        yf = ast.astro.classic_to_cartesian(OEF, mu)

        ts = np.linspace(0, tf_phase4, 100)

        IG1 = []
        IG2 = []
        IG3 = []
        IG4 = []

        for t in ts:
            X = np.zeros((11))
            X[0:6] = y0 + (yf - y0) * (t / ts[-1])
            X[7] = t

            if t < tf_phase1:
                m = m0_phase1 + (mf_phase1 - m0_phase1) * (t / tf_phase1)
                X[6] = m
                X[8:11] = vf.normalize([1, 0, 0])
                IG1.append(X)
            elif t < tf_phase2:
                m = m0_phase2 + (mf_phase2 - m0_phase2) * (
                    (t - tf_phase1) / (tf_phase2 - tf_phase1)
                )
                X[6] = m
                X[8:11] = vf.normalize([1, 0, 0])
                IG2.append(X)
            elif t < tf_phase3:
                m = m0_phase3 + (mf_phase3 - m0_phase3) * (
                    (t - tf_phase2) / (tf_phase3 - tf_phase2)
                )
                X[6] = m
                X[8:11] = vf.normalize([1, 0, 0])
                IG3.append(X)
            elif t < tf_phase4:
                m = m0_phase4 + (mf_phase4 - m0_phase4) * (
                    (t - tf_phase3) / (tf_phase4 - tf_phase3)
                )
                X[6] = m
                X[8:11] = vf.normalize([1, 0, 0])
                IG4.append(X)

        ode1 = Delta3(T_phase1, mdot_phase1)
        ode2 = Delta3(T_phase2, mdot_phase2)
        ode3 = Delta3(T_phase3, mdot_phase3)
        ode4 = Delta3(T_phase4, mdot_phase4)

        phase1 = ode1.phase(tmode, IG1, nsegs)
        phase1.set_control_mode(cmode)
        phase1.add_lu_norm_bound("Path", [8, 9, 10], 0.9, 1.1)

        phase1.add_boundary_value("Front", range(0, 8), IG1[0][0:8])
        phase1.add_boundary_value("Back", [7], [tf_phase1])

        phase2 = ode2.phase(tmode, IG2, nsegs)
        phase2.set_control_mode(cmode)

        phase2.add_lu_norm_bound("Path", [8, 9, 10], 0.9, 1.1)
        phase2.add_boundary_value("Front", [6], [m0_phase2])
        phase2.add_boundary_value("Back", [7], [tf_phase2])

        phase3 = ode3.phase(tmode, IG3, nsegs)
        phase3.set_control_mode(cmode)

        phase3.add_lu_norm_bound("Path", [8, 9, 10], 0.9, 1.1)
        phase3.add_boundary_value("Front", [6], [m0_phase3])
        phase3.add_boundary_value("Back", [7], [tf_phase3])

        phase4 = ode4.phase(tmode, IG4, nsegs)
        phase4.set_control_mode(cmode)

        phase4.add_lu_norm_bound("Path", [8, 9, 10], 0.9, 1.1)
        phase4.add_boundary_value("Front", [6], [m0_phase4])
        phase4.add_value_objective("Back", 6, -1.0)
        phase4.add_upper_var_bound("Back", 7, tf_phase4)
        phase4.add_equal_con("Back", TargetOrbit(at, et, istart, Ot, Wt), range(0, 6))

        phase1.add_lower_norm_bound("Path", [0, 1, 2], Re * 0.999999)
        phase2.add_lower_norm_bound("Path", [0, 1, 2], Re * 0.999999)
        phase3.add_lower_norm_bound("Path", [0, 1, 2], Re * 0.999999)
        phase4.add_lower_norm_bound("Path", [0, 1, 2], Re * 0.999999)

        ocp = oc.OptimalControlProblem()
        ocp.add_phase(phase1)
        ocp.add_phase(phase2)
        ocp.add_phase(phase3)
        ocp.add_phase(phase4)

        ocp.add_forward_link_equal_con(
            phase1, phase4, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10], auto_scale="auto"
        )
        ipm = ast.solvers.IpmSolver(
            {
                "common.feasibility_tol": 1.0e-8,
                "common.verbosity": "kSilent",
                "common.threads": 1,
            }
        )

        ocp.set_num_partitions(1)
        ocp.set_adaptive_mesh(True, True)
        ocp.max_mesh_iters = 10
        ocp.print_mesh_info = False
        for phase in ocp.phases:
            phase.mesh_error_estimator = errest
            phase.mesh_err_factor = 100
            phase.mesh_tol = 1.0e-6

        Result = ocp.solve(ipm)

        Mconv = ocp.mesh_converged

        Phase4Traj = phase4.return_traj()

        FinalMassKg = Phase4Traj[-1][6] * Mstar

        MassError = abs(FinalMassKg - self.FinalObj)

        self.assertEqual(
            Result.status,
            ast.solvers.SolveStatus.kOptimal,
            "Problem did not converge",
        )

        self.assertTrue(Mconv, "Problem Meshs did not converge converge")

        self.assertLess(
            Result.iterations(),
            self.MaximumIters,
            "Optimizer iterations exceeded expected maximum",
        )

        self.assertLess(
            MassError, 1.0, "Final mass differs from known answer by greater than 1 kg"
        )

    def test_FullProblem(self):

        tmodes = ["LGL3", "LGL5", "LGL7", "Trapezoidal", "LGL3"]
        nsegs = [10, 10, 10, 20, 5]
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


###############################################################################

if __name__ == "__main__":
    unittest.main(exit=False)
