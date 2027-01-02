# How to troubleshoot a solve that fails or is slow

Tycho adds no limits by itself and does not warn about missing ones, so this page says
what to check. Try the eight steps in this order: the problem first, the solver settings
last. [Look up a status](#look-up-a-status) has the details for each way a solve can end.

The samples assume a `phase` with constraints and an objective; an
{py:class}`~tychopy.optimal_control.OptimalControlProblem` has the same `solve()` call.
The figures come from small test problems and show what can happen.

## 1. Look at the result

A solve that fails does not raise. It returns a result that says how it ended:

```python
import tychopy.solvers as slv

ipm = slv.IPM()
result = phase.solve(ipm)

print(result.status, "-", result.message)
# The stages: presolve, main (one for each mesh), polish
for stage in result.stages:
    print(stage.role, stage.status, stage.stop_reason)
    print("  iterations:", stage.iterations)
    print("  violations:", stage.eq_violation, stage.iq_violation)
```

`result.status` is the status of the last stage; look for the first one that went wrong.
A presolve stage at the iteration limit is no failure by itself: the main stage runs all
the same.

| Status | What it means for you |
| --- | --- |
| `kOptimal` | The first-order conditions hold on this mesh. The point need not be the best solution, or even a minimum: if it looks wrong, try another guess. The [error between the nodes](#the-mesh-refinement-stops) is a separate question. |
| `kAcceptable` | The same, but only to looser tolerances (by default 1e-4, not 1e-6). `result.converged()` is true here too. |
| `kInfeasible` | The solver is stuck at a point that violates the constraints. This does **not** say that the problem has no solution. |
| `kIterationLimit` | The iterations were used up. The trajectory is not a solution. |

Then plot `phase.return_traj()`, which holds the last point also after a failure. Look
for a negative final time, an extreme value, or an end point that was not reached.

Last, read the printed iterations ([all columns](#the-iteration-table)):

- The residual that does not fall is the one to explain: `feas_scl` for the
  constraints, `stat_scl` for optimality.
- `alpha_pr` stays near zero: a limit is in the way, or the solver rejects every longer
  step.
- The objective or `step` keeps growing: a variable is running away for want of a limit.

## 2. Limit the length of the phase

Where the final time is free, always give the phase a shortest length, above zero and
safely below the time you expect, and a longest one if you know it:

```python
phase.add_lower_delta_time_bound(1.0)
phase.add_upper_delta_time_bound(50.0)
```

Without the lower limit the solver can shrink the phase to nothing or make its length
negative, and the defects then no longer say how to reach the target. Of 36 solves of a
minimum-time phase, from different guesses and with different settings, 11 ended with a
negative final time. With the limit all 36 converged.

The length can still fall below the limit during the solve (step 3 says why), so let the
guess last longer than the limit.

## 3. Limit the states and controls

Keep every variable where the model is valid:

```python
# Radius: above zero
phase.add_lower_var_bound("Path", 0, 0.1)
# Flight path angle: away from 90 degrees
phase.add_lu_var_bound("Path", 2, -1.5, 1.5)
# Mass: not below the dry mass
phase.add_lower_var_bound("Path", 3, dry_mass)
```

Limit what you divide by, angles that have a singularity, and the input of a data table,
which has no value outside its range. Give the other variables the range that is
physically possible. Without a limit on the mass, a small ascent problem ended with
`kOptimal` and no mass left; with one, 71 % was left.

The interior-point engine keeps its iterates inside limits on *variables*. Limits on
*functions*, such as `add_upper_squared_norm_bound` or the length of a phase, hold only at
the solution. If you limit the norm of a thrust vector, limit its components too. And
leave some room, because the dynamics are also evaluated between the nodes, where no limit
applies.

## 4. Scale the problem

Variables and constraints should have values near 1. Write the model in such units, or
give Tycho the units and turn on automatic scaling:

```python
# In the order of the phase's variables: states, time, controls
phase.set_units([length, speed, speed, time, 1.0, 1.0])
phase.set_auto_scaling(True)
```

Use the two together. `set_units` alone changes nothing in the solve, and automatic
scaling alone does not know the size of your variables. An orbit transfer in meters and
seconds took 239 iterations without scaling and 31 with both. A problem whose values are
already moderate may gain nothing.
{doc}`How to scale variables and constraints </how_to/scaling>` has the details.

## 5. Improve the start guess

**Start from something physical.** The solver finds a solution near its start. Let the
guess end where the solution should end, and let it take about the right time. An orbit
transfer whose best time is 56 took 88 iterations from a guess that lasts 50, and 489 from
one that lasts 5.

**Begin with a coarse mesh.** Solve there first, and then turn on
{doc}`adaptive refinement </how_to/mesh_refinement>`:

```python
result = phase.solve(ipm)
if result.converged():
    phase.set_adaptive_mesh(True)
    # Starts from the coarse solution
    result = phase.solve(ipm)
```

If the coarse mesh does not converge, try refinement all the same. It goes on after a
solve that ended at the iteration limit or at an infeasible point, and a finer mesh can
sometimes get past it.

**Solve for the constraints first.** With `presolve=True` a first stage solves only the
constraints, and the main stage starts from the point it found:

```python
result = phase.solve(ipm, presolve=True)
```

This can rescue a rough guess, as in
{doc}`Configuring the solver </tutorials/basics/solver_configuration>`. But the first
stage ignores the objective, so its point can also be a worse start. We saw this where
only the norm of the thrust was limited: two of four solves ended with `kOptimal` at a
worse transfer, and one failed. With the components limited too, all four found the best
one. `phase.solve(ipm, mode="feasible")` runs the first stage alone; if it converges, the
constraints can be met, but a failure does not prove that they cannot.

**Go there in steps.** Solve an easier problem first: a nearer target, more thrust, a
smoother objective. The phase keeps its last trajectory, so each solve starts from the one
before. Here the objective comes closer to the norm of the thrust in each step:

```python
import tychopy.vector_functions as vf

u = vf.Arguments(2)
controls = [4, 5]    # after three states and the time
index = None
for eps in (1.0, 0.1, 0.01, 0.001):
    if index is not None:
        phase.remove_integral_objective(index)
    smooth_norm = vf.sqrt(u.squared_norm() + eps**2)
    index = phase.add_integral_objective(smooth_norm, controls)
    result = phase.solve(ipm)
    if not result.converged():
        break    # a smaller step is needed here
```

With 32 segments the last of these objectives converged in steps and not directly. This
does not always help: with 64 segments it was the other way round.

## 6. Replace functions that are not smooth

The solver uses first and second derivatives. Where they jump, the solve can hop from one
side to the other without end.

| Instead of | Use |
| --- | --- |
| `vf.abs(u)` in an objective | Two controls `up` and `um`, both from 0 to the limit, with `up - um` in the dynamics and `up + um` in the objective |
| `max(a, b) <= c` or `abs(a) <= c` | Two constraints: `a <= c` and `b <= c`, or `a <= c` and `-a <= c` |
| `u.norm()` where `u` can be zero | `vf.sqrt(u.squared_norm() + eps**2)`. `add_upper_norm_bound` has the same problem; use `add_upper_squared_norm_bound`. |
| A table with `kind="linear"` | `kind="cubic"`, the default. Plot it: it can overshoot next to a jump in the data. |
| `vf.ifelse` or `vf.sign` for an engine that switches | One phase for each setting of the engine, {doc}`linked </how_to/multi_phase_linkage>`, as in the {doc}`halo transfer </tutorials/examples/halo_transfer>` |

In our trials a minimum-fuel phase with `vf.abs(u)` never converged; with two controls it
took at most 19 iterations. With linear tables the example `MinimumTimeToClimb.py` did
not converge in 1,000 iterations; with cubic ones its first mesh takes 42.

The norm has no derivative at zero, so a guess without thrust fails at once
(`kNonFiniteStart`):

```{doctest}
>>> u = vf.Arguments(2)
>>> u.norm().jacobian([0.0, 0.0]).tolist()
[[nan, nan]]
>>> vf.sqrt(u.squared_norm() + 0.01**2).jacobian([0.0, 0.0]).tolist()
[[0.0, 0.0]]
```

Start with an `eps` of about 1 % of the largest `u`. Much smaller values are harder to
solve.

**A control that jumps from node to node**, although the status is `kOptimal`, can mean a
singular arc: the control enters the problem only linearly. Hold it constant over each
segment with `phase.set_control_mode("BlockConstant")`, or add a small integral of its
square to the objective. On two small problems the control jumped in 43 of 80 solves, but
in none with constant segments or with an integral of about 0.4 % of the objective.

## 7. Change the solver settings

**Try another preset.** If the default settings fail or need many iterations, try
`classic` next, and the other way round: they fail on different problems. See also
[Presets and options](#presets-and-options).

```python
result = phase.solve(slv.IPM(preset="classic"))
```

**Set the number of threads.** By default the linear solver uses as many threads as the
machine has cores, at most 8. For a small problem try 1 or 2:

```python
from tychopy import utils

# Threads that evaluate the functions
utils.set_num_threads(2)
# Threads of the linear solver
ipm = slv.IPM({"common.threads": 2})
```

If your process may use only a few of the cores (a batch job, a container, `taskset`),
always set both to that number, because the defaults count all cores. With 2 usable CPUs
of 8 cores, the example `Delta3Launch.py` took 5.1 s with the default and 0.14 s with 2
solver threads.

## 8. Report a bug

If the model is right and nothing here helps, open an
[issue on GitHub](https://github.com/GrantHecht/tycho/issues) with:

- a small script that runs by itself, with the guess in a file if another program made it
  (`np.save("guess.npy", phase.return_traj())` before the solve);
- the output of `tychopy.software_info()`, your operating system, and how you installed
  Tycho;
- the whole printed output with `common.verbosity` at `"kIterations"`, the preset, and
  `ipm.options.changed()`;
- what you expected, and whether it also happens with both thread numbers at 1, for
  {ref}`repeatable runs <identical-results-from-run-to-run>`.

## Look up a status

This part is about Tycho's own two engines. Ipopt has its own section in the
{ref}`Solvers reference <solvers-python>`.

| Status | Go to |
| --- | --- |
| `kIterationLimit`, `kStalled` | [The iteration limit, or a stall](#the-iteration-limit-or-a-stall) |
| `kDiverging` | [The solve diverges](#the-solve-diverges) |
| `kInfeasible` | [Locally infeasible](#locally-infeasible) |
| `kNumericalError` with `kNonFiniteStart`, `kNonFiniteIterate` or `kEvaluationFailure` | [The model has no value](#the-model-has-no-value) |
| `kNumericalError` with another stop reason | [Numerical errors and rank deficiency](#numerical-errors-and-rank-deficiency) |
| `kTimeLimit`, `kWorkLimit` | You set `common.time_limit_seconds` or `common.max_factorizations`, and the solve reached it. |
| A long solve with the SQP engine | [The SQP engine runs for a very long time](#the-sqp-engine-runs-for-a-very-long-time) |
| `kOptimal`, but `phase.mesh_converged` is false | [The mesh refinement stops](#the-mesh-refinement-stops) |
| An exception | [The solve raises](#the-solve-raises) |

Each stage also has `engine_details`, the engine's counters and measures, and
`engine_notes`, its remarks in words.
{ref}`The reference <diagnostics-of-the-last-solve>` lists all keys. A violation of
`NaN` means that the engine did not measure it. `eq_violation` and `iq_violation` do not
cover the limits on variables; `engine_details["feasibility"]` does.

### The iteration table

The option `common.verbosity` controls what the engine prints: `kSilent`, `kWarnings`
(warnings and the last line), `kSummary`, `kIterations` (the default, one row for each
iteration) or `kDetail`. These are rows from a phase that has no solution (shortened):

```text
 iter t      objective stat_scl feas_scl comp_scl     step  lgmu alpha_pr alpha_du ls lg(rg) codes
    0 B  0.0000000e+00 0.00e+00 1.00e+00 1.00e+00        -  -1.0        -        -  -      -
    1 B  4.3244417e-01 9.73e+00 8.19e-01 8.50e-01 9.90e-01  -1.7 1.81e-01 1.54e-01  0      -
    4 B  8.7484637e-01 1.25e+04 7.55e-01 2.40e+00 5.49e-03  -1.7 7.73e-04 2.35e-01  0      -
    5 B  8.7499846e-01 1.90e+08 7.55e-01 3.69e+02 3.09e-04  -1.7 3.43e-05 5.24e-01  0      -
    6 B  9.9169695e-01 1.00e+07 6.54e-02 3.68e+00 7.29e-01  -1.7 1.00e+00 9.94e-01  0   -4.0 i
      - restoration entered at iter 8: theta 9.1e-01
   10 R  7.9523997e+02 9.96e+02 5.16e-04 1.23e-01 1.08e-01  -1.2 4.32e-03 2.65e-02  0      -
   17 R  7.5520838e+02 3.34e-09 6.03e-14 7.75e-07 6.74e-04  -6.4 1.00e+00 1.00e+00  0      -
      ! restoration exited at iter 17: locally_infeasible, theta 8.1e-02, threshold 1.0e-04
exit        Infeasible (restoration_locally_infeasible) -- locally infeasible (uncertified: restoration reached a locally infeasible point)
```

| Column | Meaning |
| --- | --- |
| `t` | `B`: a normal step. `R`: a step of feasibility restoration, which sets the objective aside and only reduces the violation. |
| `objective` | Your objective; in an `R` row, the objective of restoration. |
| `stat_scl`, `feas_scl`, `comp_scl` | Optimality, constraint violation and complementarity. The solve is done when all three are below their tolerances. |
| `step` | The largest change of a variable in the step that led to this row. |
| `lgmu` | Logarithm (base 10) of the barrier parameter. |
| `alpha_pr`, `alpha_du` | Step lengths. 1 is a full step. |
| `ls` | How often the step was shortened because it was not accepted. |
| `lg(rg)` | Logarithm of the shift that was added to the linear system; `-` where none was needed. |
| `codes` | `s` second-order correction, `k` step shortened, `m` step rejected, `i` shift added, `x` the model had no value, `w` watchdog, `r` rollback. |

The SQP engine prints other step columns: `radius` is its trust region, and `v` says
whether the step was accepted (`F`, `H`), was rejected (`J`), or led to feasibility
restoration (`Q`).

### Presets and options

| Preset | What it is |
| --- | --- |
| none | Filter search with second-order corrections and feasibility restoration. Can report "locally infeasible". |
| `filter_l1` | The same without second-order corrections. |
| `classic` | A simple merit search without restoration. Strong when the guess is good. |
| `soc_proximal` | The merit search with second-order corrections, a simple form of restoration and a shift in every iteration. For constraints that depend on each other. |
| `soc_recovery_l1` | Like `soc_proximal`, with the restoration of `filter_l1` and more ways to recover from rejected steps. |
| `merit_l1` | A newer merit test with the restoration of `filter_l1`. |

Change single options one at a time. `ipm.options.describe(name)` explains each of them,
and {doc}`Configuring the solver </tutorials/basics/solver_configuration>` shows how to
find out which one matters.

| Option | When |
| --- | --- |
| `common.max_iterations` | The residuals were still falling at the limit. |
| `barrier_initial` | `1e-3` or smaller for a start that is very close to the solution. From a rough guess it can make the solve much slower. |
| `experimental.ipm.violation_limit_factor` | The filter search takes very many short steps. Tycho sets 1.1, a tight limit on constraint violations; compare with hven's own value, `1e4`. `classic`, `soc_proximal` and `soc_recovery_l1` refuse the option. |
| `advanced.max_second_order_corrections` | Set it to 4 if a preset has it at 0 and good steps are rejected (`k` and `m` in many rows). |
| `advanced.inertia_mode` | `"kProximalRegularization"` adds the shift of `soc_proximal` to another preset. |
| `common.feasibility_tol`, `common.optimality_tol` | Last. A looser tolerance changes the answer, not the difficulty. |

On a small problem it is also worth trying the other engine, `slv.SQP()`, which fails on
different problems. On a large phase and from a rough guess it is slow; its strength is a
start close to the solution. It has no presets and cannot run the presolve stage, but an
interior-point engine can run that stage for it: `phase.solve(slv.SQP(), presolve=ipm)`.
{doc}`The reference </reference/python/solvers>` says which engine is for what.

### The iteration limit, or a stall

`kIterationLimit`: the solve used up `common.max_iterations`. `kStalled`: the iteration
stopped making progress before that. Look at the last rows of the table and at the
trajectory.

- *The residuals were still falling.* Continue from the last point:

  ```python
  if result.status == slv.SolveStatus.kIterationLimit:
      ipm.options["common.max_iterations"] = 3000
      result = phase.solve(ipm, warm=result)
  ```

- *A variable has run away*, for example to a final time of $-10^7$. More iterations
  will not help. Give it a [limit](#2-limit-the-length-of-the-phase).
- *Most iterations were spent in restoration*
  (`engine_details["restoration_iters"]`). The solver was looking for a feasible point
  and did not find one. Treat it as [locally infeasible](#locally-infeasible).
- *A residual stands still slightly above its tolerance.* The tolerances are absolute,
  so a badly scaled problem can stop at its rounding level.
  [Scale it](#4-scale-the-problem) before you loosen a tolerance.

By default the engine returns the last iterate. With `common.return_best` set to
`"kOnLimit"` it returns the best iterate when it stops at an iteration, work or time
limit. With `"kOnAnyNonOptimal"` it also does so for every other status except
`kOptimal`, `kInfeasible` and `kInterrupted`. The message then says so.

(the-sqp-engine-runs-for-a-very-long-time)=
### The SQP engine runs for a very long time

A solve with `SqpSolver` runs long, or ends with `kIterationLimit` where more iterations
do not help.

hven's default SQP method keeps a dense matrix whose size is the number of free
directions: the variables minus the active constraints (equality constraints, and limits
that hold exactly at the current point). It gets slow from about 2,000 free directions.
Its built-in size limit is 3,000; past it a solve can run for a very long time, and no
time limit is set by default. In a collocation problem the defect constraints fix the
states, so the free directions are roughly the control values at the nodes that are not
at a limit, plus free parameters and free times.

- Solve with the interior-point engine, `IpmSolver`.
- Or select hven's other active-set method, the walk, by setting
  `experimental.sqp.active_set_kernel` to `False`. The option is experimental: hven can
  change or remove it in any release. On macOS the walk can need very much memory on a
  large problem, until the system ends the process without a status; leave
  `qp.max_iterations` unset with the walk, or use `IpmSolver`.
- Set `common.time_limit_seconds`. The solve then ends with `kTimeLimit`. The limit
  counts for each stage and each mesh iteration, not for the whole `solve()` call. A main
  stage that reaches it ends the mesh loop, and a `polish=` stage after it still runs.
  The walk checks the limit only between iterations, so its solve can run past it.

```python
sqp = slv.SQP({
    "experimental.sqp.active_set_kernel": False,
    "common.time_limit_seconds": 60.0,
})
result = phase.solve(sqp)
```

### The solve diverges

Only the interior-point engine reports `kDiverging`. A residual or the step is no longer
finite, a variable has become extremely large, or a residual stayed above its
`termination.divergence_*_tol`.

Either a variable runs away because nothing limits it, or the violation cannot be reduced
any further and the multipliers grow instead. Look at the trajectory for the variable
that ran away and [give it a limit](#3-limit-the-states-and-controls). If no variable
did, and the preset was `classic`, solve once with the default settings. `classic` has no
restoration and never reports `kInfeasible`; the default tells you whether the solve is
stuck at an infeasible point.

### Locally infeasible

There is no feasible point *near this one*, as far as the solver can see.

First find out which constraints are in the way. The trajectory often shows it. The
constraint values show it exactly, but the interior-point engine does not measure them at
such a point: `eq_violation` is `NaN`, and the methods that return constraint values raise
`ValueError`. Let the SQP engine measure them there, without a step:

```python
import numpy as np

# With refinement on, this solve would change the mesh
phase.set_adaptive_mesh(False)
check = phase.solve(slv.SQP({"common.max_iterations": 0}))
print(check.stages[-1].eq_violation)
# The largest defect of each state; the last column is the time
print(np.abs(phase.return_traj_error())[:, :-1].max(axis=0))
# The values of the first equality constraint
print(phase.return_equal_con_vals(0))
```

The status is then `kIterationLimit`; only the values matter, and the trajectory stays as
it is. Look at the defects first: all boundary values can hold while the dynamics are
violated. `return_inequal_con_vals(i)` gives the values of an inequality constraint.

A full solve with the SQP engine can take much longer. It can add a proof about this one
point: `engine_details["infeasibility_certified"]` is 1.0 when the constraints, linearized
there, have no solution within the variable limits. That proves something about the whole
problem only if the equality constraints are linear and the inequality constraints convex.

Then check the model. Common causes are boundary values that contradict each other, a
control too weak for the time or distance, a path limit that the boundary values do not
respect, and a free phase length [without a lower
limit](#2-limit-the-length-of-the-phase). Take one group of constraints out at a time
until the problem solves.

If the model is right, try another start guess. Load it before you solve again, because
the phase still holds the point where the last solve ended:

```python
phase.set_traj(new_guess, 32)
result = phase.solve(ipm)
```

### The model has no value

A model has no value where it divides by zero, takes the root or logarithm of a
negative number, or leaves a data table.

**At the start point.** The stop reason is `kNonFiniteStart`, and the message says what
was not finite. Repair the guess. A phase uses the dynamics to put your guess on its
mesh, so a bad guess can give `NaN` before any solve:

```python
import numpy as np

print(np.isfinite(phase.return_traj()).all())
```

With such a trajectory the SQP engine raises `ValueError`. If all values are finite, a
derivative is not: look for a [norm or a root at
zero](#6-replace-functions-that-are-not-smooth).

**At a trial point.** The engine rejects the point and tries a shorter step. It counts
these points in `engine_details["evaluation_errors"]` and keeps the last reason in
`engine_notes["last_evaluation_error"]`. Both keys are there only if it happened. In a
solve that converged they need no action.

If no step gets around the bad region, the solve ends `kNumericalError` with
`kNonFiniteIterate` or `kEvaluationFailure`, or `kStalled` with a high count. The cure is
a [limit](#3-limit-the-states-and-controls) that keeps the variable where the model has a
value. `classic` gives up sooner here than the other presets: it tries only a few shorter
steps and has no restoration.

### Numerical errors and rank deficiency

The engine could not factorize its linear system: `kNumericalError` with stop reason
`kNone` and the message "numerical error". Earlier signs are the warning `KKT matrix may
be rank deficient`, and a number in `lg(rg)` with the code `i` in most rows.
`engine_details["inertia_corrections"]` counts these shifts. A few of them are normal.

Usually constraints depend on each other: one is given twice, the boundary values say
more than the dynamics leave open, or a control has no effect. Or a variable ran away, or
something that the model divides by is close to zero.

1. Look for the constraint that is there twice. The solve can converge all the same,
   but the multipliers of such constraints are not unique.
2. Look at the trajectory for a variable with an extreme value, and
   [give it a limit](#3-limit-the-states-and-controls).
3. [Scale the problem](#4-scale-the-problem).
4. Try `soc_proximal` or `soc_recovery_l1`. Their shift makes the linear system solvable
   when constraints depend on each other. They do not repair the model.

The SQP engine has more stop reasons for this status. Those that begin with
`kRestoration` mean that it looked for a feasible point and could neither find one nor
report the problem as infeasible. Treat them as [locally infeasible](#locally-infeasible).

### The mesh refinement stops

With an adaptive mesh there are two answers, and you need both: `result.status` for the
last solve, and `phase.mesh_converged` for the mesh.

```python
result = phase.solve(ipm)
print(result.status, phase.mesh_converged)
print([stage.engine_notes.get("mesh_check") for stage in result.stages])
```

- *`kOptimal`, but the mesh did not converge.* Refinement reached `max_mesh_iters`.
  Allow more iterations with `phase.set_max_mesh_iters(n)`, start with more segments,
  or ask for less with `phase.set_mesh_tol(tol)`.
- *There is a note `mesh_check`.* The trajectory of that stage could not be used to
  check or refine the mesh, and the note says why. If the stage had converged, the
  model has no value somewhere on the way between the nodes; limit the variable
  [as above](#the-model-has-no-value). If it had not, find out first why the solve
  failed.
- *Refinement goes on although a solve failed.* This is intended: a problem can fail on a
  coarse mesh and converge on a finer one. Refinement stops at `kDiverging` and
  `kNumericalError`, and when a main stage reaches its time limit, but not at
  `kInfeasible` or at the iteration limit. To stop at every solve that does not converge:

  ```python
  phase.mesh_abort_status = slv.SolveStatus.kIterationLimit
  ```

### The solve raises

`solve()` raises in these cases:

- **An exception from your own Python function** passes through unchanged.
- **Limits that contradict each other** raise `ValueError`. The message names the phase,
  the region and the variable.
- **Arguments that do not fit together**, for example `presolve=True` with the SQP
  engine, or a `warm=` from a different problem, raise `ValueError`.
  {ref}`The reference <solvers-python>` has the list.
- **An error in the mesh check** after a solve that converged raises too, unless the
  model just had no value.

A wrong option raises earlier, when you set it: `KeyError` for an unknown name,
`TypeError` for a wrong type, `ValueError` for a bad value or for two options that do not
fit together.

## See also

- {doc}`Configuring the solver </tutorials/basics/solver_configuration>` — one failing
  problem taken to a solution, step by step.
- {doc}`Solvers reference </reference/python/solvers>` — engines, options, results, warm
  starts, and the literature behind the methods.
- {doc}`How to control parallelism and threading </how_to/threading_model>`
- {doc}`Direct collocation in Tycho </explanation/direct_collocation>` — how the problem
  that the solver sees is assembled.
