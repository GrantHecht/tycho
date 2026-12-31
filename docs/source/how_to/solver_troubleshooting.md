# How to troubleshoot a failing solve

A solve that fails does not raise. It returns a result that says how it ended.
This page starts from what you see in that result and says what to do about it.
It is about the two built-in engines, the interior point engine and the SQP
engine; Ipopt has its own section in the {ref}`Solvers reference <solvers-python>`.
{doc}`Configuring the solver </tutorials/basics/solver_configuration>` shows the
same steps on one small problem that you can run.

The samples assume a `phase` with constraints and an objective. An
{py:class}`~tychopy.optimal_control.OptimalControlProblem` has the same `solve()`
call and returns the same result.

## Read the result

```python
import tychopy.solvers as slv

ipm = slv.IPM(preset="filter_l1")
result = phase.solve(ipm)

for stage in result.stages:
    print(stage.role, stage.engine_name, stage.status, stage.stop_reason, stage.iterations)
    print("  message:   ", stage.message)
    print("  violations:", stage.eq_violation, stage.iq_violation)
    print("  optimality:", stage.kkt_residual)
    print("  details:   ", stage.engine_details)
    print("  notes:     ", stage.engine_notes)
```

- **`result.status`** names the kind of ending. `result.converged()`, or
  `bool(result)`, is true for `kOptimal` and `kAcceptable`.
- **`stop_reason`** says which exit produced the status. It is `kNone` where the
  status already says it.
- **`message`** says the same in a sentence. It is written for people; compare
  statuses in a program, not messages.
- **`stages`** has one entry for each engine run: presolve, main (one for each mesh
  iteration) and polish. `result.status` is the status of the last one. Look for the
  first stage that went wrong.
- **`eq_violation`** and **`iq_violation`** are the largest violations of the
  equality and inequality constraints at the returned point. `NaN` means that the
  engine did not measure them. `engine_details["feasibility"]` also covers the
  limits on the variables.
- **`engine_details`** has the engine's counters and measures, **`engine_notes`** its
  remarks in words, for example why there are no multipliers.
  {ref}`The reference <diagnostics-of-the-last-solve>` lists all keys.

| Status | Go to |
| --- | --- |
| `kIterationLimit`, `kStalled` | [The iteration limit, or a stall](#the-iteration-limit-or-a-stall) |
| `kDiverging` | [The solve diverges](#the-solve-diverges) |
| `kInfeasible` | [Locally infeasible](#locally-infeasible) |
| `kNumericalError` with `kNonFiniteStart`, `kNonFiniteIterate` or `kEvaluationFailure` | [The model has no value](#the-model-has-no-value) |
| `kNumericalError` with another stop reason | [Numerical errors and rank deficiency](#numerical-errors-and-rank-deficiency) |
| `kTimeLimit`, `kWorkLimit` | You set `common.time_limit_seconds` or `common.max_factorizations`, and the solve reached it. |
| A long solve with the SQP engine | [The SQP engine runs for a very long time](#the-sqp-engine-runs-for-a-very-long-time) |

`kOptimal` has its limits too. It says that the first-order conditions hold on this
mesh. The point need not be the best solution, or even a minimum. If the answer looks
wrong, solve again from another guess.

## Watch the iterations

The option `common.verbosity` controls what the engine prints. Each level adds to
the one before it: `kSilent`, `kWarnings` (warnings and the last line), `kSummary`,
`kIterations` (one row for each iteration), `kDetail`.

```python
ipm.options["common.verbosity"] = "kIterations"
```

These are rows from a phase that has no solution (shortened):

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

What to look for:

- The residual that does not fall is the one to explain. In the rows above it is
  `feas_scl`, which stands still at 0.755.
- `alpha_pr` near zero in row after row: a limit or the acceptance test blocks every
  step.
- An objective or a `step` that keeps growing: a variable is running away, and the
  model lacks a [limit](#1-the-model).

The SQP engine prints other step columns: `radius` is its trust region, and `v` says
whether the step was accepted (`F`, `H`), was rejected (`J`), or led to feasibility
restoration (`Q`).

## The iteration limit, or a stall

**What you see.** `kIterationLimit`: the solve used up `common.max_iterations`. Or
`kStalled`: the iteration stopped making progress before that.

**What to do.** Look at the last rows of the table and at the trajectory.

- *The residuals were still falling.* The solve needs more iterations. The phase
  holds the last point, so continue from there:

  ```python
  if result.status == slv.SolveStatus.kIterationLimit:
      ipm.options["common.max_iterations"] = 3000
      result = phase.solve(ipm, warm=result)
  ```

- *The solve used the SQP engine on a large problem.* See
  [The SQP engine runs for a very long time](#the-sqp-engine-runs-for-a-very-long-time).
- *A variable has run away*, for example to a final time of $-10^7$. More iterations
  will not help. Give it a [limit](#1-the-model).
- *Most iterations were spent in restoration*
  (`engine_details["restoration_iters"]`). The solver was looking for a feasible point
  and did not find one. Treat it as [locally infeasible](#locally-infeasible).
- *A residual stands still slightly above its tolerance.* The tolerances are absolute,
  so a badly scaled problem can stop at its rounding level. Scale it before you loosen
  a tolerance.
- *Nothing of this fits.* Go through [What to change](#what-to-change-in-this-order).

By default the engine returns the last iterate. With `common.return_best` set to
`"kOnLimit"` it returns the best iterate when it stops at an iteration, work or time
limit. With `"kOnAnyNonOptimal"` it also does so for every other status except `kOptimal`,
`kInfeasible` and `kInterrupted`. The message then says so.

*Very many iterations with short steps.* By default Tycho limits constraint violations
tightly (see [The preset](#4-the-preset)), which can slow a solve down. Use a smaller
`barrier_initial` when the start guess is good, or set
`experimental.ipm.violation_limit_factor` to a larger value, up to 1e4 (hven's own value).

(the-sqp-engine-runs-for-a-very-long-time)=
## The SQP engine runs for a very long time

**What you see.** A solve with `SqpSolver` runs long, ends with `kIterationLimit`
where more iterations do not help, or ends with `kTimeLimit` after you set
`common.time_limit_seconds`.

**Why.** hven's default SQP method keeps a dense matrix whose size is the number
of free directions: the variables minus the active constraints (equality
constraints, and limits that hold exactly at the current point). Its built-in
size limit for this matrix is 3,000. It gets slow from about 2,000 free
directions, and past 3,000 a solve can run for a very long time; no time limit
is set by default. What counts is the number of free directions, not the number
of variables: a large problem with many active limits can still be quick. In a
collocation problem the defect constraints fix the states, so the free
directions are roughly the control values at the nodes that are not at a limit,
plus free parameters and free times.

**What to do.**

- Solve with the interior-point engine, `IpmSolver`.
- Select hven's other active-set method, the walk, by setting
  `experimental.sqp.active_set_kernel` to `False`. The option is experimental: hven
  can change or remove it in any release. On macOS the walk can need very much
  memory on a large problem, until the system ends the process without a status; leave
  `qp.max_iterations` unset with the walk, or use `IpmSolver`.
- Set `common.time_limit_seconds`. The solve then ends with the status
  `kTimeLimit` when it reaches the limit. The limit counts for each stage
  (presolve, main, polish) and each mesh iteration, not for the whole `solve()`
  call; a main stage that reaches it ends the mesh loop, and a `polish=` stage
  after it still runs. The walk checks the limit only between iterations, so its
  solve can run past it.

```python
sqp = slv.SQP({
    "experimental.sqp.active_set_kernel": False,
    "common.time_limit_seconds": 60.0,
})
result = phase.solve(sqp)
```

## The solve diverges

**What you see.** `kDiverging`, from the interior-point engine only. A residual or the
step is no longer finite, a variable has become extremely large, or a residual stayed
above its `termination.divergence_*_tol`.

**What it usually means.** Either a variable runs away because nothing limits it, or
the violation cannot be reduced any further and the multipliers grow instead.
The preset `classic` has no feasibility restoration and never reports
`kInfeasible`. It can end this way where another preset ends "locally infeasible".

**What to do.** Look at the trajectory for the variable that ran away and give it a
limit. If no variable did, solve once with `filter_l1`: it tells you whether the
solve is stuck at an infeasible point.

## Locally infeasible

**What you see.** `kInfeasible`, with a message that begins with "locally
infeasible". The interior-point engine adds the stop reason
`kRestorationLocallyInfeasible`.

**What it means.** The solver stopped at a point that violates the constraints and
found no way to reduce the violation from there. There is no feasible point *near this
one*, as far as the solver can see. It does **not** say that the problem has no
solution.

The SQP engine can add a proof about this one point:
`engine_details["infeasibility_certified"]` is 1.0 when the constraints, linearized
there, have no solution within the variable limits. That proves something about the
whole problem only if the equality constraints are linear and the inequality
constraints convex.

**What you can still read:**

| | Interior-point engine | SQP engine |
| --- | --- | --- |
| The point: `phase.return_traj()` | yes | yes |
| Constraint values: `eq_violation`, `phase.return_equal_con_vals(i)`, `phase.return_inequal_con_vals(i)`, `phase.return_traj_error()` | no (`NaN`; the methods raise `ValueError`) | yes |
| Multipliers and `result.warm` | no | no |

An empty `result.warm` does no harm: a solve that gets it as `warm=` starts without
it and says so in `engine_notes["warm_payload"]`.

**What to do.** First find out which constraints are in the way. The trajectory often
shows it: a control at its limit all the way, or an end point that was not reached. The
constraint values show it exactly. After an interior-point solve, run the SQP engine
from the point where it ended:

```python
check = phase.solve(slv.SQP())
print(check.status, check.stages[-1].eq_violation)
print(phase.return_equal_con_vals(0))   # values of the first equality constraint
```

Then check the model. Common causes are boundary values that contradict each other, a
control too weak for the time or distance, a path limit that the boundary values do not
respect, and a free phase length [without a lower limit](#1-the-model). Take one
group of constraints out at a time until the problem solves.

If the model is right, try another start guess. Load it before you solve again,
because the phase still holds the point where the last solve ended:

```python
phase.set_traj(new_guess, 32)
result = phase.solve(ipm)
```

## The model has no value

A model has no value where it divides by zero, takes the root or logarithm of a
negative number, or leaves a data table.

**At the start point.** The status is `kNumericalError` with stop reason
`kNonFiniteStart`, and the message says what was not finite. Repair the guess. A phase
uses the dynamics to put your guess on its mesh, so a bad guess can give `NaN` before
any solve:

```python
import numpy as np

print(np.isfinite(phase.return_traj()).all())
```

The SQP engine does not start from a `NaN`. It raises `ValueError`.

**At a trial point.** The engine rejects the point and tries a shorter step. It counts
these points in `engine_details["evaluation_errors"]` and keeps the last reason in
`engine_notes["last_evaluation_error"]`. Both keys are there only if it happened. In a
solve that converged they need no action.

If no step gets around the bad region, the solve ends `kNumericalError` with
`kNonFiniteIterate` or `kEvaluationFailure`, or `kStalled` with a high count. The cure is
a limit that keeps the variable where the model has a value:

```python
phase.add_lower_var_bound("Path", 0, 0.1)   # state 0 stays above 0.1
```

The interior-point engine keeps its iterates inside such limits on variables. It
does not do that for limits on functions, such as `add_lower_func_bound`: those
hold only at the solution. Leave some room, because the dynamics are also evaluated
between the nodes, where no limit applies.

`classic` gives up sooner than the other presets here: it tries only a few shorter steps
and has no restoration.

By default Tycho limits constraint violations tightly (see [The preset](#4-the-preset)).
Near such a point this can slow the solve down or leave it stuck, with very many
iterations and short steps. Use a smaller `barrier_initial` when the start guess is
good, or set `experimental.ipm.violation_limit_factor` to a larger value, up to 1e4
(hven's own value).

## Numerical errors and rank deficiency

**What you see.** `kNumericalError` with stop reason `kNone` and the message "numerical
error": the engine could not factorize its linear system. Or earlier signs in the
table: the warning `KKT matrix may be rank deficient`, and a number in `lg(rg)` with
the code `i` in most rows. `engine_details["inertia_corrections"]` counts these shifts.
A few of them are normal.

**What it usually means.** Constraints depend on each other: one is given twice, the
boundary values say more than the dynamics leave open, or a control has no effect. Or
the iterates went to a place where the numbers are extreme: a variable ran away, or
something that the model divides by is close to zero.

**What to do.**

1. Look for the constraint that is there twice. The solve can converge all the same,
   but the multipliers of such constraints are not unique.
2. Look at the trajectory for a variable with an extreme value, and give it a
   [limit](#1-the-model).
3. Scale the problem.
4. Try `soc_proximal` or `soc_recovery_l1`. Both add a small shift to the linear system
   in every iteration, which makes it solvable when constraints depend on each other.
   They do not repair the model.

The SQP engine has more stop reasons for this status. Those that begin with
`kRestoration` mean that it looked for a feasible point and could neither find one nor
report the problem as infeasible. Treat them as [locally infeasible](#locally-infeasible).

## The mesh refinement stops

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
- *Refinement goes on although the solves fail.* It stops at `kDiverging` and
  `kNumericalError`, and when a main stage reaches its time limit, but not at
  `kInfeasible` or at the iteration limit. To stop at every solve that does not converge:

  ```python
  phase.mesh_abort_status = slv.SolveStatus.kIterationLimit
  ```

{doc}`How to refine the mesh adaptively </how_to/mesh_refinement>` has the settings.

## The solve raises

`solve()` raises in these cases:

- **An exception from your own Python function** passes through unchanged.
- **A wrong option** raises when you set it: `KeyError` for an unknown name, `TypeError`
  for a wrong type, `ValueError` for a bad value or for two options that do not fit
  together.
- **Limits that contradict each other** raise `ValueError`. The message names the phase,
  the region and the variable.
- **Arguments that do not fit together**, for example `presolve=True` with the SQP
  engine, or a `warm=` from a different problem, raise `ValueError`.
  {ref}`The reference <solvers-python>` has the list.
- **An error in the mesh check** after a solve that converged raises too, unless the
  model just had no value.

## What to change, in this order

### 1. The model

Tycho adds no limits by itself and does not warn about missing ones. Limits are the
change that helps most, and they cost one line each.

**A lower limit on a free phase length.** Where the final time is free, always add one,
above zero and safely below the time you expect:

```python
phase.add_lower_delta_time_bound(0.1)
```

Without it the solver can shrink the phase to nothing. There every small step raises
the violation, and a problem that has a solution ends "locally infeasible". Or the time
becomes negative and runs away. We solved a minimum-time phase (a point mass moved from
rest to rest) from nine start guesses, with `filter_l1` and `classic`, with and without
presolve. Without the limit, 10 of the 36 solves ended at the iteration limit with a
negative final time, most of them below $-10^6$. With it, all 36 converged.

**Limits that follow from the physics.** Give a state or control the range that it can
have, even a generous one. This matters most where the objective can improve without end
while the constraints are violated: the search then follows the objective far away from
every feasible point.

```python
phase.add_lu_var_bound("Path", 0, 0.0, 10.0)
```

**A lower limit above zero on what you divide by**, such as a mass or a radius. From a
poor guess the solver can otherwise end at zero or below, and even call that point
optimal. We solved a small ascent problem from three guesses that ended with a negative
mass. Without a limit, two of the three solves reported `kOptimal` for a trajectory whose
mass falls to zero. With a lower limit of 0.1 on the mass, all three found the same trajectory,
whose mass never falls below 0.71.

**Scaling.** Variables and constraints should have values near 1. See
{doc}`How to scale variables and constraints </how_to/scaling>`.

```python
phase.set_auto_scaling(True)
```

### 2. The start guess

The solver finds a solution near its start. The end of the guess matters most: let
it end where the solution should end. A guess that stops beside the target, with an
obstacle in between, can leave the solver at a place where no small step helps.

### 3. Presolve

```python
result = phase.solve(ipm, presolve=True)
```

The presolve stage solves the constraints only, and the main stage starts from the point
it found. That helps when the guess is rough. The stage does not look at the objective,
so its point can also be a worse start. Try both. A presolve stage that reaches the
iteration limit is no failure by itself: the main stage runs all the same.

### 4. The preset

| Preset | What it is |
| --- | --- |
| `filter_l1` | Filter search with feasibility restoration. Can report "locally infeasible". Needs good limits on the variables. |
| `classic` | A simple merit search without restoration. Strong when the guess is good. |
| `soc_proximal` | The merit search with second-order corrections, a simple form of restoration and a shift in every iteration. For constraints that depend on each other. |
| `soc_recovery_l1` | Like `soc_proximal`, with the restoration of `filter_l1` and more ways to recover from rejected steps. |
| `merit_l1` | A newer merit test with the restoration of `filter_l1`. |

Without `preset=` the engine uses hven's default search, which is `filter_l1` with
second-order corrections, and a tight limit on constraint violations (factor 1.1)
that Tycho adds. The limit works in the filter search only: the default and
`preset="filter_l1"`. `merit_l1` ignores it. `classic`, `soc_proximal` and
`soc_recovery_l1` refuse the key. To get hven's own behaviour on a search
that uses the limit, set `"experimental.ipm.violation_limit_factor": 1e4` (hven's
default).

A tight limit can slow a solve down: you see very many iterations with short
steps. If the start guess is good, a smaller `barrier_initial` avoids that; or use
a larger factor, up to 1e4 (hven's own value).

If one of the default search and `classic` fails, try the other next. With Tycho's limit the two
solve about as many of Tycho's own example problems, but not the same ones. From a good guess
`classic` often needs fewer iterations. With a good guess, a smaller first barrier parameter can
also save many iterations, with either search; with a poor one it does not help:

```python
ipm = slv.IPM({"barrier_initial": 1e-3})
```

### 5. The other engine

The two engines fail on different problems, so on a small problem it is worth trying the
other one. On a large phase and from a rough guess the SQP engine is slow; its strength is a
start close to the solution.
{doc}`The reference </reference/python/solvers>` says which engine is for what. The SQP
engine has no presets, and it cannot run the presolve stage. An interior-point
engine can run that stage for it:

```python
result = phase.solve(slv.SQP())
result = phase.solve(slv.SQP(), presolve=ipm)
```

### 6. Single options

Change one option at a time, and only when you know what it should do.
`ipm.options.describe(name)` explains each of them.

| Option | When |
| --- | --- |
| `common.max_iterations` | The residuals were still falling at the limit. |
| `barrier_initial` | Smaller for a good guess or a warm start. |
| `advanced.max_second_order_corrections` | Set it to 4 if a preset has it at 0 and good steps are rejected (`k` and `m` in many rows). |
| `advanced.inertia_mode` | `"kProximalRegularization"` adds the shift of `soc_proximal` to another preset. |
| `common.feasibility_tol`, `common.optimality_tol` | Last. A looser tolerance changes the answer, not the difficulty. |

## Literature

The methods behind the options, for readers who want the details:

- **Filter search, second-order correction, restoration, and the barrier schedule of
  the filter search:** A. Wächter and L. T. Biegler, "On the implementation of an
  interior-point filter line-search algorithm for large-scale nonlinear programming",
  Math. Program. 106(1):25–57 (2006).
- **Funnel** (`advanced.acceptance_mode = "kFunnel"`, and the SQP engine):
  D. Kiessling, S. Leyffer and C. Vanaret, "A Unified Funnel Restoration SQP
  Algorithm", arXiv:2409.09208.
- **The merit test of `merit_l1`:** R. A. Waltz, J. L. Morales, J. Nocedal and D. Orban,
  "An interior algorithm for nonlinear optimization that combines line search and trust
  region steps", Math. Program. 107:391–408 (2006). Its variant `kFlexible`: F. E. Curtis
  and J. Nocedal, "Flexible penalty functions for nonlinear constrained optimization",
  IMA J. Numer. Anal. 28(4):749–769 (2008).
- **Watchdog** (in `soc_recovery_l1`): R. M. Chamberlain, M. J. D. Powell,
  C. Lemaréchal and H. C. Pedersen, "The watchdog technique for forcing convergence in
  algorithms for constrained optimization", Math. Program. Study 16:1–17 (1982).
- **The shift of `soc_proximal` and `soc_recovery_l1`:** S. Cipolla and J. Gondzio,
  arXiv:2205.01775, for its lower limit; the shift on the constraints follows the
  solver Ipopt.

## See also

- {doc}`Configuring the solver </tutorials/basics/solver_configuration>` — one failing
  problem taken to a solution, step by step.
- {doc}`Solvers reference </reference/python/solvers>` — engines, options, results and
  warm starts in full.
- {doc}`How to scale variables and constraints </how_to/scaling>`
- {doc}`How to refine the mesh adaptively </how_to/mesh_refinement>`
- {doc}`Direct collocation in Tycho </explanation/direct_collocation>` — how the problem
  that the solver sees is assembled.
