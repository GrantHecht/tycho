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

vf = typy.vector_functions
oc = typy.optimal_control
solvs = typy.solvers
Args = vf.Arguments

"""
Example derived from 

https://arxiv.org/pdf/1905.11898.pdf

Control the motion of a free flying robot between two points

"""


class FreeFlyingRobotODE(oc.ODEBase):
    def __init__(self, alpha, beta):
        Xvars = 6
        Uvars = 4
        ############################################################
        args = oc.ODEArguments(6, 4)
        xy = args.x_vec().head(2)
        xydot = args.x_vec().segment2(2)
        theta = args.x_var(4)
        omega = args.x_var(5)

        u = args.u_vec()

        vscale = u[0] - u[1] + u[2] - u[3]
        vxydot = vf.stack([vf.cos(theta), vf.sin(theta)]) * vscale

        theta_dot = omega
        omega_dot = (u[0] - u[1]) * alpha + (u[3] - u[2]) * beta

        ode = vf.stack([xydot, vxydot, theta_dot, omega_dot])
        ##############################################################
        super().__init__(ode, Xvars, Uvars)


if __name__ == "__main__":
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

    phase = ode.phase("LGL5", IG, 128)

    phase.add_boundary_value("Front", range(0, 7), X0)
    phase.add_boundary_value("Back", range(0, 7), XF)
    phase.add_lu_var_bounds("Path", range(7, 11), 0.0, 1.0)
    phase.add_integral_objective(Args(4).sum(), range(7, 11))
    ipm = solvs.IPM(
        {
            "common.optimality_tol": 1.0e-9,
            "termination.complementarity_tol": 1.0e-6,
            "common.feasibility_tol": 1.0e-9,
        }
    )
    phase.solve(ipm)

    TrajConv = phase.return_traj()

    ##########################################################
    IGT = np.array(TrajConv).T

    plt.plot(IGT[0], IGT[1])
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid("True")
    plt.show()
    plt.plot(IGT[6], IGT[7] - IGT[8])
    plt.plot(IGT[6], IGT[9] - IGT[10])
    plt.show()
    ##########################################################
