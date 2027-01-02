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

import time

import matplotlib.pyplot as plt
import numpy as np

import tychopy as typy

################################################################################
## Setup
vf = typy.vector_functions
oc = typy.optimal_control
solvs = typy.solvers

Args = vf.Arguments


################################################################################
## System Dynamics
class TwoBody(oc.ode_x_u.ode):
    def __init__(self, P1mu, ltacc=False):
        Xvars = 6
        Uvars = 0
        if ltacc != False:
            Uvars = 3

        args = oc.ODEArguments(Xvars, Uvars)
        r = args.head3()
        v = args.segment3(3)
        g = r.normalized_power3() * (-P1mu)
        if ltacc != False:
            thrust = args.tail3() * ltacc
            acc = g + thrust
        else:
            acc = g
        ode = vf.stack([v, acc])
        super().__init__(ode, Xvars, Uvars)


################################################################################
## Initial Guess Generators
def MakeCircIG(r, thetadeg):
    v = np.sqrt(1.0 / r)
    theta = np.deg2rad(thetadeg)
    IGC = np.zeros((7))
    IGC[0] = np.cos(theta) * r
    IGC[1] = np.sin(theta) * r
    IGC[3] = -np.sin(theta) * v
    IGC[4] = np.cos(theta) * v
    return IGC


def MakeCircTraj(r, thetadeg, tf, n):
    ode = TwoBody(1)
    integ = ode.integrator(0.01)
    IGC = MakeCircIG(r, thetadeg)
    Temp = integ.integrate_dense(IGC, tf, n)
    Traj = []
    for T in Temp:
        TT = np.zeros((10))
        TT[0:7] = T
        TT[7:10] = np.ones((3)) * 0.01
        Traj.append(TT)
    return Traj


################################################################################
## Solver Function
def MultSpaceCraft(Trajs, IStates, SetPointIG, LTacc=0.01, NSegs=75):

    ##Section 1: Create Optimal Control Problem
    ocp = oc.OptimalControlProblem()

    ## create ODE governing all spacecraft
    ode = TwoBody(1, LTacc)

    for i, T in enumerate(Trajs):
        ## Create a phase for Each Spacecraft
        phase = ode.phase("LGL5")
        ## Set Initial Guess
        phase.set_traj(T, NSegs)

        ##Use block constant control
        phase.set_control_mode("BlockConstant")

        ##Specify that initial state and time are locked at
        ##whatever value is passed to optimizer
        phase.add_value_lock("Front", range(0, 7))

        ## Bound Norm of Control Vector over the whole phase
        phase.add_lu_norm_bound("Path", [7, 8, 9], 0.01, 1.0, 1)

        # The time of flight is free: keep the solver away from zero and negative times.
        phase.add_lower_delta_time_bound(1.0)

        # Add TOF objective
        phase.add_delta_time_objective(1.0)

        ## add phase to the OCP
        ocp.add_phase(phase)

    ####################################################
    # Section 2:
    """
    Adding a Link constraint to enforce that the terminal state and time
    of each phase must be equal to a free state added as LinkParameters of the ocp

    ie: for each phase(i) Xt_i(tf) - Xt_link = 0
    """

    # First we add an initial guess for the linkParams, which we be a free
    # terminal position,velocity and time that all phases must hit
    # The ocp now has 7 link params indexed 0->6
    ocp.set_link_params(SetPointIG[0:7])

    # Now we need to define the function and varibales needed to express
    # the constraint

    ## The constraint function enforces the equality of two length 7 vectors
    LinkFun = Args(14).head(7) - Args(14).tail(7)

    # Forward the back state in each phase and the linkParams to the function
    for i in range(0, len(Trajs)):
        ocp.add_link_equal_con(
            LinkFun,
            [(i, "Back", range(0, 7), [], [])],
            range(0, 7),
            auto_scale="auto",
        )

    ocp.add_link_param_equal_con(Args(6).head3().dot(Args(6).tail3()), range(0, 6))

    # With the default search this problem needs far more iterations.
    ipm = solvs.IPM(
        {
            "common.optimality_tol": 1.0e-9,
            "termination.complementarity_tol": 1.0e-6,
            "common.verbosity": "kSummary",
            "fraction_to_boundary": 0.997,
        },
        preset="classic",
    )

    # Engine for the second try, with the default search.
    ipm_default = solvs.IPM(
        {
            "common.optimality_tol": 1.0e-9,
            "termination.complementarity_tol": 1.0e-6,
            "common.verbosity": "kSummary",
        }
    )

    Data = []
    solved = (
        typy.solvers.SolveStatus.kOptimal,
        typy.solvers.SolveStatus.kAcceptable,
    )

    def substitute_initial_states(Ist):
        for i, phase in enumerate(ocp.phases):
            phase.sub_variables("Front", range(0, 7), Ist[i][0:7])

    ##################################################################
    # Section 3:
    """
    Now we are going to run an optimization continuation scheme to compute
    the constellation trajectory for each list of initial states of the spacecraft

    """

    for j, Ist in enumerate(IStates):
        # Keep the last solution, so a failed solve can restart from it.
        LastTrajs = [phase.return_traj() for phase in ocp.phases]
        LastLinkParams = ocp.return_link_params()

        ## For each set Initial condtions subsitute the fixed intial conditions
        ## to each phase, Because we locked them, they will be fixed at these values
        ## this avoids having to retranscribe to the problem for every optimize
        substitute_initial_states(Ist)

        # force a retranscription peridically to keep problem well conditioned
        # This is not strictly necessary
        if (j > 0) and (j % 8 == 0):
            ocp.transcribe(False, False)

        # Solve before optimizing for the intial run
        if j == 0:
            Flag = ocp.solve(ipm, mode="feasible")
            if Flag.status not in solved:
                raise RuntimeError(f"Initial states {j}: {Flag.status}")
        t0 = time.perf_counter()
        Flag = ocp.solve(ipm)
        tf = time.perf_counter()
        print((tf - t0) * 1000.0)
        # Rounding differs from run to run, so a solve can hit the iteration limit or
        # end with a numerical error or divergence. Retry from the last solution with
        # the default search; for j == 0, this starts from the first guess.
        if Flag.status not in solved:
            for phase, traj in zip(ocp.phases, LastTrajs):
                phase.set_traj(traj, NSegs)
            substitute_initial_states(Ist)
            ocp.set_link_params(LastLinkParams)
            Flag = ocp.solve(ipm_default)
            if Flag.status not in solved:
                raise RuntimeError(f"Initial states {j}: {Flag.status}")

        Data.append(
            [[phase.return_traj() for phase in ocp.phases], ocp.return_link_params()]
        )
    return Data


################################################################################
## Plotting Utilities
def colorScale(x, left=[48, 59, 194], right=[208, 35, 70]):
    return [int(round((x * right[i]) + ((1 - x) * left[i]))) / (256) for i in range(3)]


def plotPhaseAndThrottle(tList):
    # Take N planar trajectories and calculate angles between them
    angs = [[] for _ in tList]
    for i in range(len(tList[0])):
        base = tList[0][i][0:3] / np.linalg.norm(tList[0][i][0:3])
        for j in range(len(tList)):
            if j == 0:
                angs[j].append(0)
            else:
                unitJ = tList[j][i][0:3] / np.linalg.norm(tList[j][i][0:3])
                angs[j].append(np.arccos(np.dot(base, unitJ)))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for i, t in enumerate(tList):
        clr = colorScale(i / len(tList))
        x1 = [X[6] for X in t]
        y1 = [A for A in angs[i]]
        axes[0].plot(
            x1, y1, color=[(clr[0]), (clr[1]), (clr[2])], label="S/C " + str(i)
        )

        x2 = [X[6] for X in t]
        y2 = [X[7] ** 2 + X[8] ** 2 + X[9] ** 2 for X in t]
        axes[1].plot(x2, y2, color=[(clr[0]), (clr[1]), (clr[2])])
    axes[0].grid(True)
    axes[0].set_ylabel("Phase Angle (rad)")

    axes[1].grid(True)
    axes[1].set_xlabel("Time (ND)")
    axes[1].set_ylabel("Control Magnitude")
    plt.tight_layout()
    axes[0].legend()
    plt.savefig(
        "Plots/MultiSpacecraftOptimization/multispacecraftoptimization.svg", dpi=500
    )
    plt.show()


################################################################################
## Main
def main():
    n = 10

    Thetas = np.linspace(20, 180, 20)
    TrajsIG = [
        MakeCircTraj(1, theta, 2.0 * np.pi, 300)
        for theta in np.linspace(0, Thetas[0], n)
    ]
    SetPointIG = TrajsIG[int((n - 1) / 2)][-1][0:7]
    AllIGs = []
    for i, Theta in enumerate(Thetas):
        IStates = [MakeCircIG(1, theta) for theta in np.linspace(0, Theta, n)]
        AllIGs.append(IStates)

    accs = np.linspace(0.015, 0.005, 2)

    for i, a in enumerate(accs):
        Times = []
        Data = MultSpaceCraft(TrajsIG, AllIGs, SetPointIG, a)
        for D in Data:
            SetPoint = D[1]
            Times.append(SetPoint[6] / (2.0 * np.pi))

    plotTrajs = Data[-1][0]
    plotPhaseAndThrottle(plotTrajs)


################################################################################
## Run
if __name__ == "__main__":
    main()
