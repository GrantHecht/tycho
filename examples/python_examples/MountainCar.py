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

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import tychopy as typy

vf = typy.vector_functions
oc = typy.optimal_control
solvs = typy.solvers
Args = vf.Arguments

"""
This example was taken from the Dymos Optimal control library.
https://openmdao.github.io/dymos/examples/mountain_car/mountain_car.html

Goal is to have a car escape from a steep valley in minimum time. The engine is
not strong enough to climb the slope, so it has to build up speed by oscilating
back and forth
"""


##############################################################################
class MountainCar(oc.ODEBase):
    def __init__(self):

        args = oc.ODEArguments(2, 1)
        x = args.x_var(0)
        v = args.x_var(1)
        u = args.u_var(0)

        xdot = v
        vdot = 0.001 * u - 0.0025 * vf.cos(3 * x)

        ode = vf.stack([xdot, vdot])
        super().__init__(ode, 2, 1)


def Plot(Traj):
    TT = np.array(Traj).T
    fig = plt.figure()

    ax0 = plt.subplot(321)
    ax1 = plt.subplot(323)
    ax2 = plt.subplot(325)
    ax3 = plt.subplot(122)

    xs = np.linspace(-1.7, 0.7, 1000)
    cols = sns.color_palette("viridis", len(TT[0]))

    f = lambda x: np.sin(3 * x) / 3.0

    ax3.plot(xs, f(xs), color="k")
    ax3.scatter(TT[0], f(TT[0]), color=cols, alpha=0.7)
    ax3.grid(True)
    ax3.set_xlabel(r"$x$")
    ax3.set_ylabel(r"$h$")

    axs = [ax0, ax1, ax2]
    labs = [r"$x$", r"$v$", r"$u$"]
    for i, var in enumerate([0, 1, 3]):
        for j in range(0, len(TT[0]) - 1):
            axs[i].plot(TT[2][j : j + 2], TT[var][j : j + 2], color=cols[j])

        axs[i].set_ylabel(labs[i])
        axs[i].grid(True)

    axs[2].set_xlabel(r"$t$")

    fig.set_size_inches(15.0, 7.5, forward=True)
    plt.show()


def Animate(Traj):

    T = np.array(Traj).T
    xs = np.linspace(-1.7, 0.7, 1000)

    fig = plt.figure()
    f = lambda x: np.sin(3 * x) / 3.0
    ax0 = plt.subplot(
        321, xlim=(-2, max(T[2]) * 1.05), ylim=(min(T[0]) * 1.2, max(T[0]) * 1.1)
    )
    ax1 = plt.subplot(
        323, xlim=(-2, max(T[2]) * 1.05), ylim=(min(T[1]) * 1.2, max(T[1]) * 1.1)
    )
    ax2 = plt.subplot(
        325, xlim=(-2, max(T[2]) * 1.05), ylim=(min(T[3]) * 1.2, max(T[3]) * 1.1)
    )
    ax3 = fig.add_subplot(122, xlim=(-1.7, 0.7), ylim=(-0.4, 0.4))
    ax3.plot(xs, f(xs), color="k")
    ax3.grid(True)
    ax3.set_xlabel(r"$x$")
    ax3.set_ylabel(r"$h$")

    axs = [ax0, ax1, ax2]
    labs = [r"$x$", r"$v$", r"$u$"]

    objs = []
    for i, var in enumerate([0, 1, 3]):
        objs.append(axs[i].plot([], [])[0])
        axs[i].set_ylabel(labs[i])
        axs[i].grid(True)

    objs.append(ax3.plot([], [], marker="o")[0])

    def init():
        for i, var in enumerate([0, 1, 3]):
            objs[i].set_data([], [])

        objs[3].set_data([], [])
        return objs

    def animate(j):
        for i, var in enumerate([0, 1, 3]):
            objs[i].set_data(T[2][0:j], T[var][0:j])

        objs[3].set_data([T[0][j], T[0][j]], [f(T[0][j]), f(T[0][j])])
        return objs

    ani = animation.FuncAnimation(
        fig,
        animate,
        frames=len(T[0]),
        interval=60,
        blit=True,
        init_func=init,
        repeat_delay=5000,
    )
    fig.set_size_inches(15.5, 7.5, forward=True)
    plt.show()


##############################################################################

if __name__ == "__main__":
    ode = MountainCar()

    x0 = -0.5
    v0 = 0
    xf = 0.52
    tf = 500

    IG = [
        [x0 + (xf - x0) * t / tf, t / tf, t, np.sin(t / tf)]
        for t in np.linspace(0, tf, 100)
    ]

    phase = ode.phase("LGL3", IG, 128)
    phase.add_boundary_value("First", [0, 1, 2], [x0, v0, 0])
    phase.add_boundary_value("Last", [0], [xf])
    phase.add_lower_var_bound("Back", 1, 0.0)
    phase.add_lu_var_bound("Path", 0, -1.2, 0.55)
    phase.add_lu_var_bound("Path", 1, -0.07, 0.07)
    phase.add_lu_var_bound("Path", 3, -1, 1)
    phase.add_delta_time_objective(0.01)  # Scale to Be order 1

    # The start guess is good; a small starting barrier keeps the solver near it.
    ipm = solvs.IPM(
        {
            "common.verbosity": "kSummary",
            "barrier_initial": 1e-3,
        }
    )
    phase.solve(ipm, presolve=True)

    Traj = phase.return_traj()

    Plot(Traj)
    Animate(Traj)

################################################################


#############################################################################
