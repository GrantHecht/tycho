# How to solve Lambert's problem

Given two position vectors and a time of flight, Lambert's problem asks for
the velocity at the departure point that puts a spacecraft on the two-body arc
connecting them.  This is the fundamental computation behind pork-chop plots,
impulsive $\Delta v$ budgets, and initial-guess generation for low-thrust
trajectories.  Tycho implements Izzo's algorithm, which is robust, fast, and
handles both single-revolution and multi-revolution transfers.

This recipe assumes you have departure and arrival position vectors in the same
coordinate frame and units as `mu`.  For the conceptual background on Lambert's
problem and the long-way vs. short-way distinction see
{doc}`Astrodynamics in Tycho </explanation/astrodynamics>`.

The code on this page consists of illustrative fragments — both the Python and
C++ snippets assume the surrounding setup shown in the first tab of each section
(the C++ tabs also assume the headers and `using namespace` lines) and are meant
to be read in order, not as standalone programs.

## Single-revolution transfer

`lambert_izzo` returns a tuple `(V1, V2)` of NumPy arrays of shape `(3,)` —
the departure and arrival velocity vectors:

::::{tab-set}
:::{tab-item} Python
```python
import numpy as np
from tychopy import astro

mu = 3.986004418e5   # km³/s² (Earth)

R1 = np.array([6778.0,  0.0, 0.0])    # departure position, km
R2 = np.array([0.0, 10000.0, 0.0])    # arrival position, km
dt = 3823.4                            # time of flight, s

# Short-way transfer (transfer angle < 180°)
V1_sw, V2_sw = astro.lambert_izzo(R1, R2, dt, mu, longway=False)

# Long-way transfer (transfer angle > 180°)
V1_lw, V2_lw = astro.lambert_izzo(R1, R2, dt, mu, longway=True)
```
:::
:::{tab-item} C++
```cpp
#include <tycho/tycho.h>
using namespace tycho;
using namespace tycho::astro;

double mu = 3.986004418e5;   // km^3/s^2 (Earth)

Vector3<double> R1(6778.0, 0.0, 0.0);    // departure position, km
Vector3<double> R2(0.0, 10000.0, 0.0);   // arrival position, km
double dt = 3823.4;                       // time of flight, s

// lambert_izzo returns std::array<Vector3<double>, 2> = {V1, V2}.
// Short-way transfer (transfer angle < 180 deg)
auto [V1_sw, V2_sw] = lambert_izzo(R1, R2, dt, mu, /*longway=*/false);

// Long-way transfer (transfer angle > 180 deg)
auto [V1_lw, V2_lw] = lambert_izzo(R1, R2, dt, mu, /*longway=*/true);
```
:::
::::

The `longway` flag selects between the two single-revolution solutions.
`False` is the short-way transfer (traversing the shorter arc between the
radius vectors); `True` is the long-way transfer (going the other direction,
transfer angle > 180°).  For a given `R1`, `R2`, and `dt` there is exactly
one solution in each sense.

## Multi-revolution transfer

When the time of flight is long enough for the spacecraft to complete one or
more full revolutions before arriving, additional solution families exist.
`lambert_izzo_multirev` (equivalently, the 7-argument overload of
`lambert_izzo`) adds `Nrevs` (the number of complete revolutions) and
`rightbranch` (which of the two branches for that revolution count):

::::{tab-set}
:::{tab-item} Python
```python
dt_multirev = 4 * np.pi * np.sqrt(((6778.0 + 10000.0) / 2)**3 / mu)

V1_mr, V2_mr = astro.lambert_izzo_multirev(
    R1, R2, dt_multirev, mu,
    longway=False,
    Nrevs=1,
    rightbranch=False,
)
```
:::
:::{tab-item} C++
```cpp
double dt_multirev =
    4.0 * M_PI * std::sqrt(std::pow((6778.0 + 10000.0) / 2.0, 3) / mu);

// In C++ the multi-revolution variant is the 7-argument overload of
// lambert_izzo: (R1, R2, dt, mu, longway, Nrevs, rightbranch).
auto [V1_mr, V2_mr] =
    lambert_izzo(R1, R2, dt_multirev, mu, /*longway=*/false,
                 /*Nrevs=*/1, /*rightbranch=*/false);
```
:::
::::

For a given `Nrevs ≥ 1` there are in general two solution branches (two
distinct orbits that complete exactly `Nrevs` revolutions in the requested
time), selected by `rightbranch=True` or `rightbranch=False`.  For
`Nrevs = 0` `rightbranch` is ignored and the result is identical to the
single-revolution overload.

## Visualizing the transfer arcs

The solver returns only the boundary velocities, but the *trajectory* is
implied: propagate the departure state `[R1, V1]` forward over the time of
flight and you trace out the actual transfer arc.  `propagate_cartesian`
(see {doc}`How to propagate a Keplerian orbit analytically </how_to/kepler_propagation>`)
samples the two-body motion at any intermediate time.  The figure below
propagates each Lambert solution and plots the resulting arcs in the orbit
plane.

The short-way and long-way solutions trace opposite arcs between the same two
points; the one-revolution solution loops the central body once before
arriving:

```{eval-rst}
.. plot::

   import numpy as np
   import matplotlib.pyplot as plt
   from tychopy import astro

   mu = 3.986004418e5   # km^3/s^2 (Earth)
   R1 = np.array([6778.0, 0.0, 0.0])
   R2 = np.array([0.0, 10000.0, 0.0])
   dt = 3823.4

   def arc(R1, V1, T, n=200):
       rv0 = np.concatenate([R1, V1])
       ts = np.linspace(0.0, T, n)
       return np.array([astro.propagate_cartesian(rv0, t, mu)[:3] for t in ts])

   V1_sw, _ = astro.lambert_izzo(R1, R2, dt, mu, longway=False)
   V1_lw, _ = astro.lambert_izzo(R1, R2, dt, mu, longway=True)
   sw = arc(R1, V1_sw, dt)
   lw = arc(R1, V1_lw, dt)

   dt_mr = 4 * np.pi * np.sqrt(((6778.0 + 10000.0) / 2) ** 3 / mu)
   V1_mr, _ = astro.lambert_izzo_multirev(
       R1, R2, dt_mr, mu, longway=False, Nrevs=1, rightbranch=False)
   mr = arc(R1, V1_mr, dt_mr, n=400)

   fig, (axL, axR) = plt.subplots(1, 2, figsize=(9, 4.5))
   for ax in (axL, axR):
       ax.plot(0, 0, marker="*", color=_brand.AMBER_BRIGHT, ms=15,
               mec=_brand.STEEL_DARK, mew=0.5, zorder=3)
       ax.plot(*R1[:2], "o", ms=6, color=_brand.STEEL_DARK, zorder=4)
       ax.plot(*R2[:2], "s", ms=6, color=_brand.STEEL_DARK, zorder=4)
       ax.annotate("R1", R1[:2], textcoords="offset points", xytext=(8, -4))
       ax.annotate("R2", R2[:2], textcoords="offset points", xytext=(8, 4))
       ax.set_aspect("equal")
       ax.set(xlabel="x [km]", ylabel="y [km]")

   axL.plot(sw[:, 0], sw[:, 1], color=_brand.AMBER, lw=1.8, label="short way")
   axL.plot(lw[:, 0], lw[:, 1], color=_brand.STEEL, lw=1.8, label="long way")
   axL.set_title("Single-revolution transfers")
   axL.legend(fontsize=8, loc="lower left")

   axR.plot(mr[:, 0], mr[:, 1], color=_brand.AMBER, lw=1.5, label="Nrevs=1, rightbranch=False")
   axR.set_title("Multi-revolution transfer")
   axR.legend(fontsize=8, loc="lower left")

   fig.tight_layout()
```

The gold marker is the gravitational focus (the central body), and the black
circle and square mark `R1` and `R2`.  Each arc begins at `R1` with the
corresponding Lambert departure velocity and passes exactly through `R2` at the
requested time of flight.

## Using the result

The returned `V1` and `V2` are inertial velocity vectors at the departure and
arrival points respectively.  The $\Delta v$ of the maneuver at departure is
`V1 - v_sc` where `v_sc` is the spacecraft's pre-maneuver velocity:

::::{tab-set}
:::{tab-item} Python
```python
# Departure delta-v (km/s)
v_sc_departure = np.array([0.0, 7.669, 0.0])   # circular LEO velocity
dv1 = np.linalg.norm(V1_sw - v_sc_departure)
```
:::
:::{tab-item} C++
```cpp
// Departure delta-v (km/s)
Vector3<double> v_sc_departure(0.0, 7.669, 0.0);   // circular LEO velocity
double dv1 = (V1_sw - v_sc_departure).norm();
```
:::
::::

To use the Lambert arc as an initial guess for an optimal-control phase,
construct a piecewise-linear or analytically propagated trajectory from `R1`
to `R2` using the departure velocity `V1`, then pass that trajectory to
`ode.phase(...)` as the initial guess.

## Non-convergence contract

The scalar overloads raise `RuntimeError` if Izzo's iteration does not
converge within 20 iterations.  This can happen when the problem is
ill-conditioned — for example, when `R1` and `R2` are nearly collinear (the
transfer angle is very close to 0° or 180°), or when `dt` is shorter than the
minimum possible flight time for the requested number of revolutions
(`Nrevs ≥ 1`).  In those cases adjust
the geometry or time of flight.

The vectorized batch overload
`lambert_izzo(R1s, R2s, dts, mu, longways, V1s, V2s, axis, vectorize)` writes
the velocity results into the pre-allocated matrices `V1s` and `V2s` in place.
All arguments are positional.  For `N` problems the four matrices have the shape
`(3, N)` with `axis=0` and `(N, 3)` with `axis=1`; `V1s` and `V2s` must be
`float64` arrays in C order, as `np.zeros` makes them, and `longways` is a list
of `bool`.  The call returns an array of integer exit codes, one per problem: 0
means converged; 1 means the iteration did not converge within 20 iterations or
a collinear geometry produced a non-finite result.  It does **not** raise on
those failures, so inspect the exit codes.

## See also

- {doc}`Python reference </reference/python/astrodynamics>` — complete
  signatures for `lambert_izzo` and `lambert_izzo_multirev`, including the
  batch overload for solving many problems simultaneously.
- {doc}`Astrodynamics in Tycho </explanation/astrodynamics>` — the conceptual
  background on Lambert's problem, the long-way vs. short-way distinction, and
  multi-revolution solutions.
- {doc}`How to propagate a Keplerian orbit analytically </how_to/kepler_propagation>` —
  analytic propagation as a complement to the Lambert solver for building
  initial guesses.
