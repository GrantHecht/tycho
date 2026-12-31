# =============================================================================
# Originally from ASSET (AlabamaASRL/asset_asrl)
# Copyright 2020-present The University of Alabama-Astrodynamics and Space
#   Research Lab. Licensed under the Apache License, Version 2.0
# License: notices/asset-apache2.txt.
# Source: https://github.com/AlabamaASRL/asset_asrl
# Original Developer: James B. Pezent
#
# Modifications in Tycho (Copyright 2026-present Grant R. Hecht,
#   Apache 2.0 — see LICENSE.txt):
#   - Updated imports: import asset_asrl -> import tychopy
#   - Module usage updated to _tychopy (nanobind) bindings
# =============================================================================

import matplotlib.pyplot as plt
import numpy as np

import tychopy as typy
import tychopy.optimal_control as oc
import tychopy.solvers as solvs
import tychopy.vector_functions as vf
from tychopy.vector_functions import Arguments as Args

"""
Classic Goddard rocket problem with singular arc

Betts, J.T. "Practical methods for Optimal Control and Estimation Using Nonlinear Programming", Cambridge University Press, 2009
See Section 4.14

"""

g0 = 32.2
W = 203000

Lstar = 10000.0  ## feet
Tstar = 60.0  ## sec
Mstar = 1  ## slugs
Vstar = Lstar / Tstar


rho0 = 0.002378
h_ref = 23800
g = g0
Tmag = 200
c = 1580.94
sigma = 5.4915e-5

m0 = 3
mf = 1


class GoddardRocket(oc.ODEBase):
    def __init__(self, sigma, c, h_ref, Tmag, g):
        ############################################################
        XtU = oc.ODEArguments(3, 1)
        h, v, m = XtU.x_vec().tolist()
        u = XtU.u_var(0)

        hdot = v
        vdot = (u * Tmag - sigma * (v**2) * vf.exp(-h / h_ref)) / m - g
        mdot = -u * Tmag / c

        ode = vf.stack(hdot, vdot, mdot)
        ##############################################################
        Vgroups = {}
        Vgroups[("h", "altitude")] = h
        Vgroups[("v", "velocity")] = v
        Vgroups[("m", "mass")] = m
        Vgroups[("t", "time")] = XtU.t_var()
        Vgroups["u"] = u

        super().__init__(ode, 3, 1, Vgroups=Vgroups)


def PathCon(sigma, c, h_ref, Tmag, g):
    h, v, m, u = Args(4).tolist()
    t1 = (u * Tmag - sigma * (v**2) * vf.exp(-h / h_ref)) - g * m
    t2 = (m * g / (1 + 4 * (c / v) + 2 * (c / v) ** 2)) * (
        c * c * (1 + v / c) / (h_ref * g) - 1.0 - 2.0 * c / v
    )
    return t1 - t2


def Plot(axs, Traj, label=""):
    T = np.array(Traj).T

    axs[0].plot(T[3], T[0], label=label)
    axs[1].plot(T[3], T[1])
    axs[2].plot(T[3], T[2])
    axs[3].plot(T[3], T[4] * Tmag)


if __name__ == "__main__":

    def Ulaw():
        m = Args(1)[0]
        return vf.ifelse(m > mf, 1, 0)

    def StopFunc(x):
        return x[1] < 0

    ode = GoddardRocket(sigma, c, h_ref, Tmag, g)

    units = ode.make_units(h=Lstar, v=Vstar, m=Mstar, t=Tstar)

    integ = ode.integrator(0.01, Ulaw(), "m")

    X0 = ode.make_input(h=0, v=0, m=m0, u=1)
    TrajIG = integ.integrate_dense(X0, 60, 1000, StopFunc)

    """
    Single phase formualtion has a singular arc
    """

    ##############################################################################
    phase = ode.phase("LGL3", TrajIG, 128)
    phase.set_auto_scaling(True)
    phase.set_units(units)

    phase.add_boundary_value("Front", ["h", "v", "m", "t"], TrajIG[0][0:4])
    phase.add_lu_var_bound("Path", "u", 0.0, 1.0)
    phase.add_value_objective("Back", "h", -1.0)
    phase.add_boundary_value("Back", ["v", "m"], [0, mf])
    phase.solve(solvs.IPM())
    Traj = phase.return_traj()
    ###############################################################################

    """
    Multi phase formualtion defines control using path constraint on middle
    phase.
    """

    n = int(len(TrajIG) / 3)

    TrajIG1 = TrajIG[0:n]
    TrajIG2 = TrajIG[n : 2 * n]
    TrajIG3 = TrajIG[2 * n : -1]

    phase1 = ode.phase("LGL3", TrajIG1, 32)
    phase1.add_boundary_value("Front", ["h", "v", "m", "t"], TrajIG[0][0:4])
    phase1.add_boundary_value("Path", "u", 1.0)

    phase2 = ode.phase("LGL3", TrajIG2, 32)
    # PathCon makse Control splines redundant for LGL>3
    phase2.set_control_mode("NoSpline")
    phase2.add_lu_var_bound("Path", "u", 0.0, 1.0)
    phase2.add_equal_con(
        "Path", PathCon(sigma, c, h_ref, Tmag, g), ["h", "v", "m", "u"]
    )

    phase3 = ode.phase("LGL3", TrajIG3, 32)
    phase3.add_boundary_value("Path", "u", 0)
    phase3.add_boundary_value("Back", ["v", "m"], [0, mf])
    phase3.add_value_objective("Back", "h", -1.0)

    ocp = oc.OptimalControlProblem()
    ocp.add_phase(phase1)
    ocp.add_phase(phase2)
    ocp.add_phase(phase3)

    ocp.add_forward_link_equal_con(phase1, phase3, ["h", "v", "m", "t"])

    phase1.add_lower_delta_time_bound(0)
    phase2.add_lower_delta_time_bound(0)
    phase3.add_lower_delta_time_bound(0)

    ## Set each phase's units
    phase1.set_units(units)
    phase2.set_units(units)
    phase3.set_units(units)

    # Enable autoscaling for ocp and all constituent phases
    ocp.set_auto_scaling(True, True)

    ocp.set_num_partitions(8)
    ipm = solvs.IPM(
        {
            "common.threads": 8,
        }
    )

    # This multi-phase formulation confines the throttle to a bang-bang /
    # singular arc via phase2's PathCon equality constraint, so an SQP
    # polish stage after the IPM main solve measurably tightens the KKT
    # residual.
    sqp = solvs.SQP()
    # Pinned tighter than the main stage's achieved residual, so the polish
    # must actually improve it.
    sqp.options["common.optimality_tol"] = 1e-9
    result = ocp.solve(ipm, polish=sqp)

    main_kkt = result.stages[0].kkt_residual
    polish_kkt = result.stages[-1].kkt_residual
    print(
        "KKT residual -- main (IPM): {:.3e}, polish (SQP): {:.3e}".format(
            main_kkt, polish_kkt
        )
    )

    ##############################################################################

    Traj2 = phase1.return_traj() + phase2.return_traj() + phase3.return_traj()

    fig, axs = plt.subplots(4, 1)

    Plot(axs, TrajIG, "Initial Guess")
    Plot(axs, Traj, "Single Phase")
    Plot(axs, Traj2, "Multi Phase")

    axs[0].grid(True)
    axs[1].grid(True)
    axs[2].grid(True)
    axs[3].grid(True)

    axs[3].set_xlabel("t (s)")

    axs[0].set_ylabel("h (ft)")
    axs[1].set_ylabel("v (ft/s)")
    axs[2].set_ylabel("m (slug)")
    axs[3].set_ylabel("T (lb)")

    axs[1].legend()
    plt.show()
