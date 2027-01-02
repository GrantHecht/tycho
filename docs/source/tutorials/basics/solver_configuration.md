(tutorial-solver-configuration)=
# Configuring the solver

Most problems solve without any solver setting. This tutorial is about one that
does not. You will take a small, famous problem from a failed solve to a
converged one, read the result at every step, and then find out which setting
made the difference. At the end you will see that a better start guess does more
than all the settings.

The problem has only three variables, so every solve is instantaneous. Nothing
here depends on that: a {doc}`phase </tutorials/basics/your_first_phase>` and an
{py:class}`~tychopy.optimal_control.OptimalControlProblem` have the same
`solve(engine, ...)` call, take the same engines and return the same result.

Every `{doctest}` block below (the ones showing `>>>` prompts) is executed as
part of Tycho's test suite, so the results shown are real. Each step builds on
the previous one; run them in order.

## Setup

`solvers` has the engines and the problem container, and `vector_functions`
(`vf`) is used to write the objective and the constraints.

```{doctest}
>>> import tychopy.solvers as slv
>>> from tychopy import vector_functions as vf
```

## 1. The problem

A. Wächter and L. T. Biegler constructed a small problem on which a whole class
of interior-point methods fails ("Failure of global convergence for a class of
interior point methods for nonlinear programming", Math. Program. 88(3):565–574,
2000). We use this instance of it:

$$
\min_{x} \; x_1 \quad \text{subject to} \quad
x_1^2 - x_2 - 1 = 0, \quad
x_1 - x_3 - 1 = 0, \quad
x_2 \ge 0, \; x_3 \ge 0.
$$

The second equation and $x_3 \ge 0$ force $x_1 \ge 1$, so the answer is
$x^\star = (1, 0, 0)$. The start guess is $(-2, 3, 1)$. It satisfies both
inequalities, but it lies on the wrong side: $x_1$ has to get from $-2$ to $1$,
and in between, for $-1 < x_1 < 1$, the first equation asks for a negative $x_2$.

`OptimizationProblem` is the container for a problem written directly with
VectorFunctions. Each function comes with the list of variables that it reads.
Inequalities have the form $g(x) \le 0$, so $x_2 \ge 0$ is written $-x_2 \le 0$.

```{doctest}
>>> def wachter_biegler(start=(-2.0, 3.0, 1.0)):
...     one, two = vf.Arguments(1), vf.Arguments(2)
...     prob = slv.OptimizationProblem()
...     prob.set_vars(list(start))
...     prob.add_objective(one[0], [0])
...     prob.add_equal_con(two[0] ** 2 - two[1] - 1.0, [0, 1])
...     prob.add_equal_con(two[0] - two[1] - 1.0, [0, 2])
...     prob.add_inequal_con(-one[0], [1])
...     prob.add_inequal_con(-one[0], [2])
...     prob.set_num_partitions(1)
...     return prob
```

A problem keeps the point where its last solve ended, and the next solve starts
there. To compare settings we therefore build the problem anew for every solve.

This helper prints a problem's variables, rounded to one decimal (adding `0.0`
turns `-0.0` into `0.0`):

```{doctest}
>>> def point(prob):
...     return [round(float(x), 1) + 0.0 for x in prob.return_vars()]
```

## 2. A first solve, and how to read it

Options are entries of a dict, with names such as `common.verbosity`. A
**preset** is a named set of options that belong together. You give both to the
engine; an option in the dict overrides the preset.

When you compare settings, name the preset every time, and take the parallelism
out: with several threads the last digits of a sum can differ from run to run.
`common.threads` is the thread count of the linear solver, and
`set_num_partitions` (above) splits the evaluation of the functions. We also
silence the iteration table; drop that entry to watch the solve.

```{doctest}
>>> quiet = {"common.verbosity": "kSilent", "common.threads": 1}
>>> prob = wachter_biegler()
>>> result = prob.solve(slv.IPM(quiet, preset="classic"))
>>> result.converged()
False
>>> result.status
SolveStatus.kDiverging
>>> print(result.message)
diverging: the iterates grew without bound
```

The status names the kind of failure and the message says it in words. The
details are in the stage, one entry of `result.stages` for each engine run:

```{doctest}
>>> stage = result.stages[-1]
>>> stage.eq_violation > 1.0
True
>>> stage.kkt_residual > 1e15
True
>>> round(float(prob.return_vars()[0]), 1)
-1.1
```

The equations are still violated by more than 1, and $x_1$ stands still at
$-1.1$, in front of the region where the first equation cannot be satisfied.
What grew without bound are the multipliers, and the optimality residual
`kkt_residual` with them.

## 3. A second preset fails in another way

`classic` accepts a step when a single merit value improves. `filter_l1` uses a
filter instead: a step may improve either the objective or the constraint
violation. When no step is acceptable, it runs *feasibility restoration*, which
sets the objective aside and only reduces the violation.

```{doctest}
>>> prob = wachter_biegler()
>>> result = prob.solve(slv.IPM(quiet, preset="filter_l1"))
>>> result.status
SolveStatus.kInfeasible
>>> print(result.message)
locally infeasible (uncertified: restoration reached a locally infeasible point)
>>> point(prob)
[-1.0, 0.0, -1.1]
```

This says more than the first failure did. The solver looked for a feasible point
and ended at $x_1 = -1$. There the first equation holds with $x_2 = 0$, but the
second one asks for $x_3 = -2$. A small step to the right costs more in the first
equation than it gains in the second, so no small step helps.

"Locally infeasible" is a statement about this point and its neighborhood. It
does **not** say that the problem has no solution: we know that it has one.

The engine reports how often it entered restoration. After such an end there are
no multipliers and no warm start, and `engine_notes` says why:

```{doctest}
>>> stage = result.stages[-1]
>>> stage.engine_details["restoration_entries"] > 0
True
>>> result.warm.empty()
True
>>> sorted(stage.engine_notes)
['multipliers', 'residuals']
```

## 4. A preset that solves it

There are five presets. `soc_proximal` solves this problem:

```{doctest}
>>> prob = wachter_biegler()
>>> result = prob.solve(slv.IPM(quiet, preset="soc_proximal"))
>>> result.status
SolveStatus.kOptimal
>>> point(prob)
[1.0, 0.0, 0.0]
>>> slow = result.iterations()
```

It takes about 150 iterations, a lot for three variables. We come back to that in
step 6.

## 5. Which setting did it?

A preset only sets options, so you can compare two presets entry by entry:

```{doctest}
>>> classic = slv.IPM(preset="classic").options.to_dict()
>>> tuned = slv.IPM(preset="soc_proximal").options.to_dict()
>>> changed = [name for name in classic if classic[name] != tuned[name]]
>>> for name in changed:
...     print(name, classic[name], "->", tuned[name])
advanced.barrier_governor_mode kClassicAdaptive -> kMonitored
advanced.restoration_mode kOff -> kProximalSwitch
advanced.inertia_mode kClassic -> kProximalRegularization
advanced.max_second_order_corrections 0 -> 4
```

Four differences. The counters in `engine_details` tell you which mechanisms
*ran*, but not which one was needed. To find that out, put the options back one
at a time and solve again:

```{doctest}
>>> for name in changed:
...     ipm = slv.IPM({**quiet, name: classic[name]}, preset="soc_proximal")
...     print(name, wachter_biegler().solve(ipm).status)
advanced.barrier_governor_mode SolveStatus.kOptimal
advanced.restoration_mode SolveStatus.kOptimal
advanced.inertia_mode SolveStatus.kDiverging
advanced.max_second_order_corrections SolveStatus.kOptimal
```

Only `advanced.inertia_mode` is needed. The test in the other direction confirms
it: that one option, added to `classic`, is enough.

```{doctest}
>>> ipm = slv.IPM(
...     {**quiet, "advanced.inertia_mode": "kProximalRegularization"},
...     preset="classic",
... )
>>> wachter_biegler().solve(ipm).status
SolveStatus.kOptimal
```

With this value the engine adds a small shift to its linear system in every
iteration, not only when the factorization demands one. That keeps the system
solvable where constraints depend on each other. Here they do: with $x_2$ and $x_3$
both at zero, four constraints act on three variables.

:::{note}
This option rescued *this* problem; it is not a better default. Added to
`filter_l1` it does not help here, and `ipm.options.describe("advanced.inertia_mode")`
says that no class of problems is known on which it wins. Do not carry a setting
from one problem to the next without testing it there.
:::

## 6. A better guess does more than a setting

The failure in step 3 named the real trouble: the solve started on the wrong side.
Start on the right side, and both presets that failed solve the problem, in a
fraction of the iterations:

```{doctest}
>>> for name in ("classic", "filter_l1"):
...     prob = wachter_biegler(start=(2.0, 3.0, 1.0))
...     result = prob.solve(slv.IPM(quiet, preset=name))
...     print(name, result.status, point(prob), result.iterations() < slow / 5)
classic SolveStatus.kOptimal [1.0, 0.0, 0.0] True
filter_l1 SolveStatus.kOptimal [1.0, 0.0, 0.0] True
```

If you have no better guess, let the solver look for one. `presolve=True` first
runs a stage that only solves the constraints, and the main stage starts from the
point it finds. Here that is enough, from the original guess:

```{doctest}
>>> prob = wachter_biegler()
>>> result = prob.solve(slv.IPM(quiet, preset="filter_l1"), presolve=True)
>>> [stage.role for stage in result.stages]
['presolve', 'main']
>>> result.status, point(prob)
(SolveStatus.kOptimal, [1.0, 0.0, 0.0])
```

## What you learned

- `result.status` and `result.message` say how a solve ended;
  `result.stages[-1]` has the residuals, the counters (`engine_details`) and the
  notes (`engine_notes`).
- "Locally infeasible" means that there is no feasible point near this one. It does
  not mean that the problem has no solution.
- A preset is a set of ordinary options. `options.to_dict()` shows them, and an
  entry in the dict you pass to the engine overrides the preset.
- To learn which setting matters, change one at a time and solve again. The
  counters show what ran, not what was needed.
- Before you compare, name the preset and set `common.threads` and the number of
  partitions to 1.
- Look at the model and the start guess before you look at the settings.

## Next steps

- {doc}`How to troubleshoot a solve that fails or is slow
  </how_to/solver_troubleshooting>` — what to check, in which order, and what each
  failure looks like.
- {doc}`Solvers reference </reference/python/solvers>` — engines, options, presets,
  the `solve()` call and the result in full.
- {doc}`How to scale variables and constraints </how_to/scaling>` — often the real
  fix where residuals do not fall.
- {doc}`Setting up a phase </tutorials/basics/your_first_phase>` — the same
  `solve()` call on an optimal-control problem.
