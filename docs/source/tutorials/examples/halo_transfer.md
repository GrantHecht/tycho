(tutorials-examples-halo-transfer)=
# Halo transfer with lunar flybys

Fly a low-thrust spacecraft (2000 kg, 1.5 N, specific impulse 2000 s) from an L2
halo orbit to an L1 halo orbit in the Earth-Moon circular restricted three-body
problem (CRTBP) with the least fuel. The departure point, the arrival point, and
the transfer time are free. Each burn and each coast is a phase of its own: the
engine is at full thrust or off, and the solver finds the switching times, the
thrust direction, and the path. Three initial guesses lead to three local optima,
and the best one needs less than a third of the fuel of the direct transfer.

**Demonstrates:** phases with different dynamics and controls linked in a row
(`add_forward_link_equal_con`), end points that move along a periodic orbit
(`InterpFunction` with a static parameter), an initial guess and a first mesh from
the integrator, and a solve that first closes the gaps of the guess (`presolve`).

## Python

```{eval-rst}
.. plot:: ../../examples/python_examples/HaloTransfer.py
   :alt: Paths, fuel, and Jacobi constant of the three halo transfers
```

::::{dropdown} Show the whole program
```{literalinclude} ../../../../examples/python_examples/HaloTransfer.py
:language: python
```
::::

**Result:**

| Transfer   | Fuel     | Delta-v   | Time      |
| ---------- | -------- | --------- | --------- |
| Direct     | 27.51 kg | 271.8 m/s | 24.4 days |
| Extra loop | 21.39 kg | 211.0 m/s | 36.7 days |
| Two flybys | 7.65 kg  | 75.2 m/s  | 63.4 days |

Every transfer has to lower the Jacobi constant from 3.093 to 3.010. In the plot of
the Jacobi constant over the fuel, a steep line means that a burn does much per
kilogram. That is the case close to the Moon, where the spacecraft is fast: the third
transfer burns at 33,000 km from the center of the Moon and then during two flybys, at
19,000 and 15,000 km.

## The initial guess

The guess of each transfer is a short table of 8 to 17 rows, about one per week of
flight. A row has the time, the position, the velocity, and whether the engine is on
from there. The integrator fills the path between the rows, with the thrust along the
velocity. Its steps also set the first mesh, which is therefore fine close to the Moon.

The rows are rounded points of known solutions. The example shows how to compute the
transfers from such a table, not how to find them.

:::{note}
All three transfers are local optima. The number and the order of the burns are part
of the guess, so other guesses may lead to better transfers.
:::

The orbits and the spacecraft, and the direct transfer with free end points and free
time, are those of:

```{div} sd-fs-6
Hecht, G. R., LaSalle, D. M., & Botta, E. M. (2026). *Continuation With Stationary
Condition-Based Termination for Optimal Orbit Transfer Problems.* IEEE Transactions
on Aerospace and Electronic Systems, 62, 13394–13406.
[doi:10.1109/TAES.2026.3706327](https://doi.org/10.1109/TAES.2026.3706327)
```

The paper solves the problem with an indirect method and continuation; this example
uses direct collocation.

Full source: [Python](https://github.com/GrantHecht/tycho/blob/main/examples/python_examples/HaloTransfer.py)
