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
Source for problem formulation
https://www.hindawi.com/journals/aaa/2014/851720/

"""
###############################################################################


class LTModel(oc.ODEBase):
    def __init__(self, amax):
        Xvars = 4
        Uvars = 2

        ############################################################
        XtU = oc.ODEArguments(Xvars, Uvars)

        r, theta, vr, vt = XtU.x_vec().tolist()

        u, alpha = XtU.u_vec().tolist()

        rdot = vr
        thetadot = vt / r
        vrdot = (vt**2) / r - 1 / (r**2) + amax * u * vf.sin(alpha)
        vtdot = -(vt * vr) / r + amax * u * vf.cos(alpha)

        ode = vf.stack([rdot, thetadot, vrdot, vtdot])
        ##############################################################
        super().__init__(ode, Xvars, Uvars)


###############################################################################


def Plot(TimeOptimal, MassOptimal):
    fig = plt.figure()

    ax0 = plt.subplot(521)
    ax1 = plt.subplot(523)
    ax2 = plt.subplot(525)
    ax3 = plt.subplot(527)
    ax4 = plt.subplot(529)

    ax5 = plt.subplot(122)

    TO = np.array(TimeOptimal).T
    MO = np.array(MassOptimal).T

    axs = [ax0, ax1, ax2, ax3, ax4]
    labs = [r"$r$", r"$v_r$", r"$v_t$", r"$u$", r"$\alpha$"]
    idxs = [0, 2, 3, 5]
    for i in range(0, 4):
        axs[i].plot(TO[4], TO[idxs[i]], color="r")
        axs[i].plot(MO[4], MO[idxs[i]], color="b")
        axs[i].set_ylabel(labs[i])
        axs[i].grid(True)

    axs[4].plot(TO[4], TO[6], color="r")
    axs[4].plot(MO[4], MO[6], color="b")
    axs[4].set_ylabel(labs[4])
    axs[4].grid(True)

    ax4.set_xlabel(r"$t$")

    ax5.plot(
        np.cos(TO[1]) * TO[0], np.sin(TO[1]) * TO[0], color="r", label="Time Optimal"
    )
    ax5.plot(
        np.cos(MO[1]) * MO[0], np.sin(MO[1]) * MO[0], color="b", label="Mass Optimal"
    )

    ax5.scatter(1, 0, color="k")
    ax5.scatter(
        np.cos(TO[1][-1]) * TO[0][-1],
        np.sin(TO[1][-1]) * TO[0][-1],
        color="r",
        marker="*",
    )
    ax5.scatter(
        np.cos(MO[1][-1]) * MO[0][-1],
        np.sin(MO[1][-1]) * MO[0][-1],
        color="b",
        marker="*",
    )

    angs = np.linspace(0, 2 * np.pi, 1000)

    ax5.plot(np.cos(angs), np.sin(angs), label=r"$r_0$", linestyle="dotted", color="k")
    ax5.plot(
        RF * np.cos(angs),
        RF * np.sin(angs),
        label=r"$r_f$",
        linestyle="dashed",
        color="k",
    )
    ax5.grid(True)

    ax5.set_xlabel("X")
    ax5.set_ylabel("Y")
    ax5.axis("Equal")
    ax5.legend()

    fig.set_size_inches(15.0, 7.5, forward=True)
    fig.tight_layout()

    plt.show()


###############################################################################

if __name__ == "__main__":
    amax = 0.01
    ode = LTModel(amax)
    integ = ode.integrator(0.01)

    RF = 4.0
    VF = np.sqrt(1 / RF)

    IState = np.zeros((7))
    IState[0] = 1
    IState[3] = 1
    IState[5] = 0.99
    IState[6] = 0

    def RFunc(x):
        return x[0] > RF

    ToptIG = integ.integrate_dense(IState, 130, 1000, RFunc)
    IState[5] = 0.5
    MoptIG = integ.integrate_dense(IState, 160, 1000, RFunc)

    phase = ode.phase("LGL3", ToptIG, 400)
    phase.add_boundary_value("Front", range(0, 5), IState[0:5])
    phase.add_lu_var_bound("Path", 5, 0.0001, 1)
    phase.add_lu_var_bound("Path", 6, -2 * np.pi, 2 * np.pi)

    phase.add_boundary_value("Back", [0, 2, 3], [RF, 0, VF])

    ipm = solvs.IPM(
        {
            "common.max_iterations": 1000,
            "termination.acceptable_iterations": 500,
            "common.verbosity": "kSummary",
            "fraction_to_boundary": 0.995,
        }
    )

    # Scale to be order 1 based on initial guess
    phase.add_delta_time_objective(1 / 100)
    result = phase.solve(ipm, presolve=True)
    if not result:
        phase.solve(ipm, mode="feasible", warm=result)

    TimeOptimal = phase.return_traj()

    phase.remove_state_objective(0)

    phase.set_traj(MoptIG, 400)

    phase.add_integral_objective(Args(1)[0] / 100, [5])

    ## This problem likes to grind, could probabably
    # be improved by making integral a state variable
    result = phase.solve(ipm)
    if not result:
        result = phase.solve(ipm, mode="feasible", warm=result)
    phase.refine_traj_manual(800)
    result = phase.solve(ipm)
    if not result:
        phase.solve(ipm, mode="feasible", warm=result)
    MassOptimal = phase.return_traj()

    Plot(TimeOptimal, MassOptimal)


##############################################################################
