# =============================================================================
# Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
# =============================================================================

import matplotlib.pyplot as plt
import numpy as np

import tychopy as typy

vf = typy.vector_functions
oc = typy.optimal_control
solvs = typy.solvers
Args = vf.Arguments

"""
Three minimum-fuel transfers of a low-thrust spacecraft from an L2 halo orbit to an L1
halo orbit in the Earth-Moon circular restricted three-body problem (CRTBP). Initial
mass 2000 kg, thrust 1.5 N, specific impulse 2000 s. The spacecraft may leave the first
orbit and arrive on the second one at any point, and the transfer time is free.

The problem has many local optima, and there may be better ones than these. The three
initial guesses of this example lead to

1. Direct: the free transfer of the paper below,             27.5 kg in 24 days,
2. Extra loop: one more loop near L1 before the arrival,     21.4 kg in 37 days,
3. Two flybys: lunar flybys, each with a burn,                7.7 kg in 63 days.

The transfer has to lower the Jacobi constant from 3.093 to 3.010. A burn along the
velocity changes this constant in proportion to the speed in the rotating frame, so a
burn close to the Moon, where the spacecraft is fast, does more per kg. The extra loop
moves the long burn closer to the Moon, from 65000-85000 km to 48000-53000 km. The third
transfer goes closer still. Each of its three main burns uses 2.4 kg: the first at 33000
km from the center of the Moon, before the flybys, and one in each flyby, at 19000 and
15000 km. They lower the constant by 0.018, 0.028 and 0.033.

Each burn and each coast is a phase of its own, with the engine at full thrust or off.
The solver finds the times of the switches, the thrust direction and the path. The order
of burns and coasts is part of the guess. With the throttle as a control in one phase,
this problem is hard to solve: small changes of the guess lead to other local optima or
to very long runs. With a fixed order of burns and coasts it converges reliably.

The orbits and the spacecraft are those of

    G. R. Hecht, D. M. LaSalle, E. M. Botta, "Continuation With Stationary
    Condition-Based Termination for Optimal Orbit Transfer Problems", IEEE
    Transactions on Aerospace and Electronic Systems, vol. 62, pp. 13394-13406,
    2026, doi:10.1109/TAES.2026.3706327

which uses an indirect method and continuation. This example uses direct collocation.
"""

################################################################################
# Units: Earth-Moon distance, 1 / (mean motion), and the initial mass. The states of the
# halo orbits below belong to exactly this mass ratio, so the slightly different values of
# tychopy.astro.constants are not used.
G = 6.673e-20  # km^3 / (kg s^2)
M_EARTH = 5.9742e24  # kg
M_MOON = 7.3483e22  # kg
MU = M_MOON / (M_EARTH + M_MOON)
LSTAR = 384400.0  # km
TSTAR = np.sqrt(LSTAR**3 / (G * (M_EARTH + M_MOON)))  # s
MSTAR = 2000.0  # kg
DAY = 86400.0 / TSTAR
MOON = np.array([1.0 - MU, 0.0, 0.0])

THRUST = 1.5e-3 * TSTAR**2 / (MSTAR * LSTAR)  # 1.5 N
VEXIT = 2000.0 * 9.81e-3 * TSTAR / LSTAR  # Specific impulse of 2000 s

# No burn and no coast is shorter than 15 minutes. This limit matters: the first burn of
# "Direct" and "Two flybys" only pushes the spacecraft off the halo orbit. A shorter push
# saves about 20 g of fuel but needs a longer coast, so without a limit there is no best
# transfer time. With 5 minutes, "Direct" needs 25.5 days and the 27.50 kg of the paper.
MIN_TIME = 15.0 * 60.0 / TSTAR

COLORS = {"Direct": "#2a86d1", "Extra loop": "#e06c00", "Two flybys": "#0f9d6e"}

# Indices of the phase variables: state, time, control
RV, MASS, TIME, UDIR = range(0, 6), 6, 7, range(8, 11)

################################################################################
# Halo orbits: the state at the crossing of the x-z plane, and the period. The digits
# matter: with four decimals the L2 orbit misses its start by 2000 km after one period,
# with these it closes to within a meter.
L2_STATE = [1.1601775563, 0.0, -0.1242717161, 0.0, -0.2084566761, 0.0]
L2_PERIOD = 14.2 * DAY
L1_STATE = [0.8484233030, 0.0, 0.1735188828, 0.0, 0.2636116654, 0.0]
L1_PERIOD = 11.2 * DAY

################################################################################
# Initial guesses. The rows are points of known solutions, rounded to four decimals, about
# one per week. This example shows how to compute the transfers from such a table, not how
# to find them. A row has the time in days, the engine from there on (1: on, 0: off), the
# position and the velocity. The path between the rows comes from an integration.
GUESSES = {
    "Direct": [
        [0.00, 1, 1.0742, 0.0703, 0.0506, 0.0263, 0.2374, -0.1432],
        [0.01, 0, 1.0743, 0.0709, 0.0503, 0.0269, 0.2357, -0.1443],
        [5.60, 0, 1.1581, 0.0204, -0.1230, 0.0157, -0.2045, -0.0220],
        [11.19, 0, 1.0758, -0.0950, 0.0210, -0.0685, 0.1665, 0.1872],
        [16.78, 1, 0.9767, 0.0935, -0.0938, -0.1204, -0.1256, -0.0500],
        [17.60, 0, 0.9500, 0.0614, -0.0933, -0.1668, -0.2110, 0.0634],
        [21.15, 1, 0.8768, -0.0578, 0.1148, -0.0313, -0.0336, 0.1928],
        [24.48, 0, 0.8520, 0.0423, 0.1676, 0.0437, 0.2507, -0.0719],
    ],
    "Extra loop": [
        [0.00, 1, 1.1586, 0.0270, -0.1223, 0.0235, -0.2038, -0.0302],
        [0.35, 0, 1.1595, 0.0111, -0.1242, -0.0015, -0.1892, -0.0168],
        [5.79, 0, 1.0825, -0.0822, 0.0211, -0.0714, 0.1652, 0.1922],
        [11.23, 0, 0.9596, 0.0805, -0.0837, -0.1478, -0.1615, -0.0408],
        [16.67, 1, 0.8679, -0.0601, 0.1291, -0.0457, 0.0290, 0.0278],
        [16.89, 0, 0.8655, -0.0580, 0.1301, -0.0492, 0.0535, 0.0117],
        [22.02, 1, 0.8840, 0.0510, -0.0770, 0.1289, -0.0471, -0.1863],
        [24.66, 0, 0.9409, -0.0845, -0.0863, -0.0043, -0.2954, 0.2013],
        [30.71, 0, 0.8418, 0.0200, 0.1717, 0.0332, 0.2696, -0.0378],
        [36.77, 1, 0.9604, -0.0796, -0.0477, -0.0897, -0.3390, 0.2650],
        [36.79, 0, 0.9600, -0.0811, -0.0465, -0.0918, -0.3324, 0.2673],
    ],
    "Two flybys": [
        [0.00, 1, 1.0878, -0.1164, 0.0013, -0.0689, 0.0898, 0.1893],
        [0.01, 0, 1.0877, -0.1162, 0.0017, -0.0691, 0.0912, 0.1896],
        [5.36, 0, 1.1013, 0.1250, -0.0321, 0.0856, 0.0067, -0.1804],
        [10.70, 0, 1.1494, -0.0592, -0.1131, -0.0555, -0.1806, 0.0717],
        [16.05, 1, 1.0504, 0.0071, 0.0608, -0.0824, 0.3707, -0.0258],
        [16.42, 0, 1.0425, 0.0391, 0.0542, -0.1030, 0.3720, -0.1277],
        [22.34, 0, 0.9255, 0.0554, -0.0830, -0.1472, -0.1522, 0.2060],
        [28.26, 0, 0.8637, -0.0888, 0.1171, -0.0988, 0.0725, -0.1252],
        [34.18, 0, 0.8870, 0.0949, -0.1367, 0.0721, -0.0287, -0.0336],
        [40.10, 0, 0.9017, -0.0726, 0.1265, 0.0145, -0.0884, 0.1210],
        [46.03, 1, 0.9802, 0.0084, -0.0533, 0.5627, -0.0437, 0.0473],
        [46.40, 0, 1.0256, -0.0014, -0.0332, 0.4360, -0.1724, 0.4156],
        [52.68, 1, 0.9891, 0.0434, -0.0188, 0.0576, -0.4688, -0.4429],
        [53.04, 0, 0.9886, -0.0107, -0.0388, -0.0801, -0.7290, 0.0519],
        [58.18, 0, 0.8623, 0.0439, 0.1668, 0.0289, 0.2392, -0.0723],
        [63.33, 1, 0.9677, -0.0357, -0.0706, -0.0403, -0.4606, 0.1374],
        [63.37, 0, 0.9673, -0.0399, -0.0692, -0.0453, -0.4545, 0.1532],
    ],
}


class Spacecraft(oc.ODEBase):
    """
    CRTBP with the engine at full thrust or off. State: position, velocity and mass.
    Control, if the engine is on: the unit vector of the thrust direction.
    """

    def __init__(self, burning):
        args = oc.ODEArguments(7, 3 if burning else 0)
        if burning:
            thrust_acc = args.u_vec() * (THRUST / args.x_var(6))
            mass_dot = -THRUST / VEXIT
        else:
            thrust_acc = vf.ConstantVector(args.input_rows(), np.zeros(3))
            mass_dot = 0.0

        gravity = typy.astro.crtbp_dynamics(MU)
        rv_dot = gravity.eval(vf.stack([args.x_vec().head(6), thrust_acc]))
        mass_dot = vf.ConstantVector(args.input_rows(), np.array([mass_dot]))
        super().__init__(vf.stack([rv_dot, mass_dot]), 7, 3 if burning else 0)


COAST, BURN = Spacecraft(False), Spacecraft(True)


def make_orbit_table(state, period):
    """One period of the orbit as a function of time that repeats itself."""
    integ = COAST.integrator("DOPRI87", 0.01)
    integ.set_abs_tol(1.0e-13)
    orbit = integ.integrate_dense(np.array([*state, 1.0, 0.0]), period, 400)
    table = oc.LGLInterpTable(orbit)
    table.make_periodic()
    return table


def put_on_orbit(phase, region, point, table, period):
    """
    The position and velocity at one end of the phase are those of the orbit at the time
    tau. The solver chooses tau, which is a static parameter of the phase.
    """
    taus = np.linspace(0.0, period, 1000)
    distances = [np.linalg.norm(table(tau)[0:6] - point[0:6]) for tau in taus]
    phase.set_static_params([taus[np.argmin(distances)]])

    rv, tau = Args(7).tolist([(0, 6), (6, 1)])
    on_orbit = rv - oc.InterpFunction(table, RV).vf()(tau)
    phase.add_equal_con(region, on_orbit, RV, [], [0])


def make_phases(guess):
    """Integrate from each row to the next, with the thrust along the velocity."""
    along_velocity = Args(3).normalized()
    integs = {
        0: COAST.integrator("DOPRI54", 0.01),
        1: BURN.integrator("DOPRI54", 0.01, along_velocity, [3, 4, 5]),
    }
    for integ in integs.values():
        integ.set_abs_tol(1.0e-8)  # Sets the length of the steps, and so the first mesh
    paths, mass = [], 1.0
    for i, (day, engine, *rv) in enumerate(guess[:-1]):
        start = np.zeros(11 if engine else 8)
        start[0:8] = [*rv, mass, day * DAY]
        path = integs[engine].integrate_dense(start, guess[i + 1][0] * DAY)
        mass = path[-1][MASS]

        if i > 0 and engine == guess[i - 1][1]:
            paths[-1][1][-1:] = path  # The same phase goes on
        else:
            paths.append([engine, path])

    phases = []
    for engine, path in paths:
        # Two segments per step of the integrator. Its steps are short near the Moon, so
        # the first mesh is already fine where it needs to be.
        times = np.array([x[TIME] for x in path])
        steps = (times - times[0]) / (times[-1] - times[0])
        phase = (BURN if engine else COAST).phase("LGL5")
        phase.set_traj(path, steps, np.full(len(steps) - 1, 2))

        if engine:
            # One thrust direction per segment. There are no continuity conditions between
            # the segments that could compete with the unit length.
            phase.set_control_mode("BlockConstant")
            phase.add_equal_con("Path", Args(3).norm() - 1.0, UDIR)

        # Keep the solver close to the local optimum that the guess belongs to: no phase
        # changes its length by more than a day. Without this limit, small changes of the
        # guess can lead to another optimum, such as two flybys with 7.68 kg in 73 days.
        length = times[-1] - times[0]
        phase.add_lower_delta_time_bound(max(length - DAY, MIN_TIME))
        phase.add_upper_delta_time_bound(length + DAY)
        phases.append(phase)
    return phases


def solve_transfer(name, guess, l2_table, l1_table):
    phases = make_phases(guess)
    first, last = phases[0], phases[-1]
    first.add_boundary_value("Front", [MASS, TIME], [1.0, 0.0])
    put_on_orbit(first, "Front", first.return_traj()[0], l2_table, L2_PERIOD)
    put_on_orbit(last, "Back", last.return_traj()[-1], l1_table, L1_PERIOD)

    # Maximize the final mass. In kg, so that the tolerances of the solver are small
    # compared with the fuel, which is less than 2 % of the mass.
    last.add_value_objective("Back", MASS, -MSTAR)

    ocp = oc.OptimalControlProblem()
    ocp.add_phases(phases)
    ocp.add_forward_link_equal_con(first, last, range(0, 8))  # Each phase to the next

    # On a mesh that is too coarse near the Moon, the solver can find transfers that do not
    # exist, with very little fuel. The refinement checks the error and prevents this.
    ocp.set_adaptive_mesh(True)
    ocp.print_mesh_info = False

    # The phases of the guess do not fit together exactly. With presolve, the solver
    # first closes these gaps and then saves fuel. Without it, less accurate guesses may
    # need many more iterations. The problem is small: more threads make it slower.
    ipm = solvs.IPM({"common.verbosity": "kWarnings", "common.threads": 2})
    result = ocp.solve(ipm, presolve=True)
    if not (result and ocp.mesh_converged):
        raise RuntimeError(f"{name}: {result.status}, {result.message}")

    # Integrate each phase from its start: how far from its end does the path arrive?
    error = max(np.linalg.norm(phase.calc_global_error()[0:3]) for phase in phases)
    trajs = [np.array(phase.return_traj()) for phase in phases]
    mass, days = trajs[-1][-1, MASS], trajs[-1][-1, TIME] / DAY
    delta_v = -VEXIT * np.log(mass) * LSTAR / TSTAR * 1000.0
    print(f"{name}: {result.status}")
    print(f"  {(1.0 - mass) * MSTAR:.3f} kg, {delta_v:.1f} m/s, {days:.2f} days")
    print(f"  Error of the path: {error * LSTAR:.1e} km")
    for traj in filter(is_burn, trajs):
        (start, stop), used = abs(traj[[0, -1], TIME]) / DAY, np.ptp(fuel(traj))
        near = np.linalg.norm(traj[:, 0:3] - MOON, axis=1).min() * LSTAR
        print(f"  Burn: day {start:5.2f} to {stop:5.2f}, {used:6.3f} kg, {near:.0f} km")
    return trajs


def is_burn(traj):
    return traj.shape[1] > 8  # Only burns have a control


def fuel(traj):
    """Fuel used so far, in kg"""
    return (1.0 - traj[:, MASS]) * MSTAR


def jacobi_constant(traj):
    r, v = traj[:, 0:3], traj[:, 3:6]
    d1 = np.linalg.norm(r + [MU, 0.0, 0.0], axis=1)
    d2 = np.linalg.norm(r - MOON, axis=1)
    potential = 0.5 * (r[:, 0:2] ** 2).sum(1) + (1.0 - MU) / d1 + MU / d2
    return 2.0 * potential - (v**2).sum(1)


def plot_path(ax, name, trajs, orbits, dims):
    """A transfer and the two halo orbits. Burns are thick, coasts are thin."""
    for orbit in orbits:
        ax.plot(*orbit.T[0:dims], color="0.6", alpha=0.5, lw=3.5, zorder=0)
    for traj in trajs:
        width = 4.0 if is_burn(traj) else 1.2
        ax.plot(*traj.T[0:dims], color=COLORS[name], lw=width)
    ax.plot(*MOON[0:dims, None], "o", color="0.5", ms=7)
    ax.plot(*trajs[0][:1, 0:dims].T, "o", color=COLORS[name], mfc="w", mew=2, ms=10)
    ax.plot(*trajs[-1][-1:, 0:dims].T, "o", color=COLORS[name], ms=10)
    ax.set_aspect("equal")
    ax.set_title(f"{name}: {fuel(trajs[-1])[-1]:.1f} kg", color=COLORS[name])


def plot_comparison(transfers, orbits):
    fig = plt.figure(figsize=(11, 8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1.0])
    paths = top.subplots(1, 3, sharex=True, sharey=True)
    ax_fuel, ax_jacobi = bottom.subplots(1, 2)
    for ax, (name, trajs) in zip(paths, transfers.items()):
        plot_path(ax, name, trajs, orbits, 2)
        ax.set_xlabel("x (Earth-Moon distances)")
        days, used, jacobi = np.hstack(
            [[traj[:, TIME] / DAY, fuel(traj), jacobi_constant(traj)] for traj in trajs]
        )
        for axis, x, y in [(ax_fuel, days, used), (ax_jacobi, used, jacobi)]:
            axis.plot(x, y, color=COLORS[name], lw=2.5)
            axis.annotate(f"  {name}", (x[-1], y[-1]), color=COLORS[name], va="top")
    top.suptitle(
        "Thick line: burn, thin line: coast, open circle: departure, filled circle: "
        "arrival, gray: halo orbits and Moon"
    )
    paths[0].set_ylabel("y (Earth-Moon distances)")
    ax_fuel.set(xlabel="Time (days)", ylabel="Fuel used (kg)", xlim=(-2, 82))
    ax_jacobi.set(xlabel="Fuel used (kg)", ylabel="Jacobi constant", xlim=(-1, 32))


################################################################################

if __name__ == "__main__":
    l2_table = make_orbit_table(L2_STATE, L2_PERIOD)
    l1_table = make_orbit_table(L1_STATE, L1_PERIOD)

    transfers = {
        name: solve_transfer(name, guess, l2_table, l1_table)
        for name, guess in GUESSES.items()
    }

    orbits = [
        np.array([table(tau) for tau in np.linspace(0.0, period, 300)])
        for table, period in [(l2_table, L2_PERIOD), (l1_table, L1_PERIOD)]
    ]
    plot_comparison(transfers, orbits)
    ax = plt.figure(figsize=(8, 7)).add_subplot(projection="3d")
    plot_path(ax, "Two flybys", transfers["Two flybys"], orbits, 3)
    ax.set(xlabel="x", ylabel="y", zlabel="z")
    plt.show()
