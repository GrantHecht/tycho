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
Tmodes = oc.TranscriptionModes
PhaseRegs = oc.PhaseRegionFlags


"""
Vanderpol Osscilator Optimization Problem Taken From 
https://openmdao.github.io/dymos/examples/vanderpol/vanderpol.html
"""


class VanderPol(oc.ODEBase):
    def __init__(self):
        ############################################################
        args = oc.ODEArguments(2, 1)
        x0 = args[0]
        x1 = args[1]
        u = args[3]

        x0dot = (1.0 - x1 * x1) * x0 - x1 + u
        x1dot = x0
        ode = vf.stack(x0dot, x1dot)
        ##############################################################
        super().__init__(ode, 2, 1)


if __name__ == "__main__":
    ode = VanderPol()

    tf = 10.0

    TrajIG = [[0, 0, t, 0] for t in np.linspace(0, tf, 100)]

    integ = ode.integrator(0.001)

    phase = ode.phase("LGL3", TrajIG, 256)
    phase.integrator.set_initial_step_size(0.25)
    phase.set_control_mode("BlockConstant")
    phase.add_boundary_value("Front", range(0, 3), [0, 1, 0])
    phase.add_lu_var_bound("Path", 3, -0.75, 1.0)

    phase.add_integral_objective(Args(3).squared_norm(), [0, 1, 3])
    phase.add_boundary_value("Back", [0, 1, 2], [0.0, 0.0, tf])
    ipm = solvs.IPM(
        {
            "common.optimality_tol": 1.0e-8,
            "termination.complementarity_tol": 1.0e-6,
            "common.feasibility_tol": 1.0e-8,
            "common.threads": 8,
        }
    )
    phase.set_num_partitions(8)

    phase.solve(ipm)
    Traj = phase.return_traj()
    T = np.array(Traj).T
    plt.plot(T[2], T[0], label=r"$x_0$")
    plt.plot(T[2], T[1], label=r"$x_1$")
    plt.plot(T[2], T[3], label=r"$u$")
    plt.grid(True)
    plt.legend()
    plt.xlabel(r"$t$")
    plt.show()
