(solvers-python)=
# Solvers

`tychopy.solvers` is the Python face of Tycho's solver subsystem: the three
solve **engines** — `IpmSolver` (alias `IPM`), the interior-point engine;
`SqpSolver` (alias `SQP`), the sequential-quadratic-programming engine; and
`IpoptSolver`, a peer engine wrapping a linked Ipopt installation — the
`solve()` call every problem container exposes, the result and warm-start
value types, and the enumerations they use. Every symbol below is a
nanobind-bound C++ type or function, or a Python alias to one.

```{eval-rst}
.. currentmodule:: tychopy.solvers
```

```python
import tychopy.solvers as slv
```

## Engines

You construct an engine and hand it to a container's `solve()` method. An
engine is a reusable handle: it holds no problem, and the same instance can
serve any number of solves on the same or different problems, with its
options persisting between calls. An engine is also single-use at a time: a
second `solve()` on an engine that is already inside one (as the main,
presolve or polish engine of that call) raises `ValueError` ("this engine
instance is already inside a solve; engines serve solves sequentially"). Using
the same engine object in two roles within one call is allowed. A problem or
phase is also single-use at a time: solving it while it is already inside a
solve, in another thread or from a callback of its own solve, raises
`ValueError` ("this phase or problem is already being solved, in another thread
or from a callback of its own solve; use a copy for each thread"); an
`OptimalControlProblem` holds its phases for the duration, so a phase cannot be
solved alone while the problem holding it is being solved.

`IpmSolver`/`IPM` owns a live interior-point engine and keeps its matrix
analysis (the symbolic analysis of the KKT sparsity pattern) between solves of
the same structure. `SqpSolver`/`SQP` owns only its options. `IpoptSolver()`
raises `RuntimeError` naming `ENABLE_IPOPT` when the build lacks Ipopt support
(see [The Ipopt backend](#the-ipopt-backend) below).

Which one to use:

- **`IpmSolver`** is the first choice for a collocation problem, above all from a
  rough guess. Its work per iteration hardly depends on how many variables lie
  between their limits.
- **`SqpSolver`** is for problems whose solution is nearly known: to polish a
  solution (`polish=`), to follow a solution while a parameter changes
  (continuation, with `warm=`), and to solve again after mesh refinement. From a rough
  guess it is slow on a large collocation problem, because its work grows with
  the number of free directions: the variables minus the active constraints. In a
  collocation problem these are roughly the control values that are not at a limit.
  It gets slow from about 2,000 of them, and past 3,000 a solve can run for a very
  long time (see {ref}`what to do then <the-sqp-engine-runs-for-a-very-long-time>`).
  It solves its quadratic subproblems with an active-set method, warm-started from
  the previous subproblem's working set; a warm start supplies the initial active set
  when it carries one.
  Setting the option `experimental.sqp.active_set_kernel` to `False` selects
  hven's other active-set method, called the walk in its docs. The option is
  experimental: hven can change or remove it in any release. On macOS the walk can
  need very much memory on a large problem, until the system ends the process without
  a status; leave `qp.max_iterations` unset with the walk
  (see {ref}`what to do then <the-sqp-engine-runs-for-a-very-long-time>`).

Engines are built with a dict of options keyed by hven's names; enum options
take the enumerator name as a string:

```python
ipm = slv.IPM({
    "common.max_iterations": 300,
    "common.verbosity": "kSummary",
    "advanced.acceptance_mode": "kFilter",
})
sqp = slv.SQP({"common.optimality_tol": 1e-8})
```

`IpmSolver` also accepts `preset=` (see [Presets](#configuration-presets)),
applied first so that entries in the same call override it. An unknown option
raises `KeyError`, a wrong type `TypeError`, and a bad value or enum name
`ValueError`.

## Options

Option names, defaults and limits are hven's: nested options are spelled with
dots (`common.optimality_tol`, `termination.complementarity_tol`,
`linear.ordering`, `advanced.acceptance_mode`, `experimental.*`). An
enumeration is read and written by its enumerator name as a string; an unset
optional reads as `None`. Experimental options (`experimental.`) may be added,
changed or removed in any hven release. An experimental option that is not set
reads as `None` too: the value the solver then uses can depend on the other
options, and `describe()` shows its default. Writing `None` unsets it.

`ipm.options` is an `EngineOptions` view pointing into the engine:

```python
ipm.options["common.optimality_tol"] = 1e-8
ipm.options.update({"common.max_iterations": 200, "linear.ordering": "kMinimumDegree"})
ipm.options["common.optimality_tol"]            # read one value
ipm.options["common.time_limit_seconds"]        # None when unset
ipm.options.keys()                              # names in hven's order
ipm.options.describe("common.optimality_tol")   # name, type, default, accepted, tier, text
ipm.options.changed()                           # options differing from hven's defaults
ipm.options.to_dict()                           # every option as a dict
```

Reading or writing an unknown name, or an option of the other engine, raises
`KeyError`; a wrong Python type raises `TypeError`; a value out of range, an
unrecognized enum name, or a failed cross-field validation raises `ValueError`.
Callback options are not exposed in `keys()`, `items()` or `to_dict()`, and
touching one raises `TypeError`. `phases` is not exposed there either, and
writing it raises `ValueError`: every solve sets it from its `mode=` and
`presolve=` arguments. A write is applied to a copy, validated, and only then
assigned, so a rejected write leaves the options unchanged; `update()` does the
same for the whole dict at once. Writing while a solve runs on the engine raises
`ValueError`. Assigning a dict to `ipm.options` is equivalent to `update()`.
`changed()` compares against hven's defaults, not Tycho's — a fresh engine's
`common.verbosity` differs because Tycho defaults it to `kIterations`, and
`common.threads` differs on a machine with fewer than 8 physical cores.
It lists an experimental option whenever it is set, also when it is set to its
default.

**What Tycho changes.** Tycho sets the experimental key
`experimental.ipm.violation_limit_factor` to `1.1` at the start of each
interior-point solve, unless you have set it or the preset refuses it. The
limit works in the filter search only: the default and `filter_l1`. `merit_l1`
ignores it. `classic`, `soc_proximal` and `soc_recovery_l1` refuse the key. It is
applied to a copy of the options that the stage runs with, so `ipm.options`
reads `None` for it. To choose another value, set it before the solve:
`ipm.options["experimental.ipm.violation_limit_factor"] = 1e3` (hven's default
is `1e4`). A tight limit can slow a solve down: you see very many iterations
with short steps. A smaller `barrier_initial` when the start guess is good, or
a larger factor up to `1e4`, hven's own value, avoids that. The key is
experimental and may change with an hven release.

Options people set most (defaults from hven's table; Tycho sets
`IpmSolver`/`SqpSolver` verbosity to `kIterations`):

| Option | Meaning | Default |
| --- | --- | --- |
| `common.optimality_tol` | Optimality tolerance: the KKT (dual) measure on the interior-point engine, stationarity and NLP complementarity on SQP. Finite, > 0. | `1e-6` |
| `common.feasibility_tol` | Equality and inequality residuals and declared bound violation; SQP's bound-activity tolerance. Finite, > 0. | `1e-6` |
| `termination.complementarity_tol` | Barrier complementarity tolerance; `None` uses `common.optimality_tol` (IPM). Finite, > 0, or `None`. | `None` |
| `common.max_iterations` | Iteration cap: per phase on the IPM, subproblems on SQP. IPM >= 1; SQP >= 0. | `1000` |
| `common.time_limit_seconds` | Wall-clock limit (`kTimeLimit`) for each stage (presolve, main, polish) and each mesh iteration, not for the whole `solve()` call; a main stage that reaches it ends the mesh loop, and a `polish=` stage after it still runs. `None` is no limit. > 0, or `None`. Not reproducible. | `None` |
| `common.threads` | Threads of the linear solver. You can set any count, also above 8. With MKL, a sparse factorization uses at most 6 of them, see [the linear solver's threads](#linear-solver-threads); on macOS the option has no effect. SQP `0` leaves the process default; IPM must be >= 1. | IPM: number of physical cores, at most `8`; SQP `0` |
| `common.verbosity` | Console output: `kSilent`, `kWarnings`, `kSummary`, `kIterations`, `kDetail`. | hven `kSilent`; Tycho `kIterations` |
| `termination.acceptable_iterations` | Consecutive iterates inside the acceptable tolerances before `kAcceptable`. >= 1 (IPM). | `15` |
| `termination.acceptable_stationarity_tol` | Acceptable-tier stationarity tolerance. Finite, > 0. | `1e-4` |
| `termination.acceptable_equality_tol` | Acceptable-tier equality tolerance. Finite, > 0. | `1e-4` |
| `termination.acceptable_inequality_tol` | Acceptable-tier inequality tolerance, declared bounds included. Finite, > 0. | `1e-4` |
| `termination.acceptable_complementarity_tol` | Acceptable-tier complementarity tolerance. Finite, > 0. | `1e-4` |
| `fraction_to_boundary` | Fraction-to-the-boundary factor. In (0, 1) (IPM). | `0.99` |
| `barrier_initial` | Initial barrier parameter, within [`barrier_min`, `barrier_max`]. Finite, > 0 (IPM). | `0.1` |
| `linear.ordering` | Fill-reducing ordering of the KKT factorization: `kMinimumDegree`, `kNestedDissection`, `kParallelNestedDissection` (IPM). | `kNestedDissection` |
| `linear.solve_parallelism` | Forward and backward solve with the sparse factors: `kSequential`, `kAdaptivePartitioning` (parallel); Pardiso only (IPM). See [the linear solver's threads](#linear-solver-threads). | `kSequential` |
| `linear.conditional_reproducibility` | MKL's mode for reproducible factorizations at a fixed `common.threads`, not across thread counts; Pardiso only; requires `linear.dense_policy = "kNever"` and `linear.ordering = "kNestedDissection"` (IPM). | `False` |
| `advanced.acceptance_mode` | Step-acceptance test: `kClassicMerit`, `kMerit`, `kFunnel`, `kFilter` (IPM, advanced tier). | `kFilter` |
| `advanced.solve_line_search_mode` | Line search in the feasibility (`kSolve`) phase: `kAugmentedLagrangian`, `kLagrangian`, `kL1`, `kNone`. Read only in a feasibility stage: `mode="feasible"` or a presolve stage (IPM, advanced tier). | `kNone` |

For every other option, call `engine.options.describe(name)`, and see hven's
options reference at `dep/hven/docs/options-reference.md` in the source tree.

(configuration-presets)=
Presets are hven's: `classic`, `filter_l1`, `soc_recovery_l1`, `soc_proximal`
and `merit_l1`. `slv.IPM(preset="filter_l1")` starts from the named preset; its
verbosity and thread count are set to Tycho's engine defaults (`kIterations`
and the number of physical cores, at most 8), and the default configuration needs
no preset. An unrecognized name raises `ValueError` listing the valid names.

## The `solve()` call

Every problem container's `solve()` runs an optional Feasible presolve stage,
a main stage, and an optional Optimal polish stage, in that order, and returns
a {py:class}`~tychopy.solvers.SolveResult`:

```python
result = phase.solve(
    slv.IPM(),              # engine: IpmSolver | SqpSolver | IpoptSolver
    mode="optimal",         # Mode.Optimal/"optimal" (default) or Mode.Feasible/"feasible"
    presolve=False,         # False/None: no presolve; True: Feasible presolve on `engine` itself;
                            #   an engine instance: presolve on that engine instead
    polish=None,            # None: no polish stage; an engine instance: Optimal polish on it
    warm=None,              # SolveResult | WarmStart | None: seeds the first stage that runs
)
```

A stage is one full engine run. `result.stages` lists every stage that ran in
order, each tagged `role` `"presolve"`, `"main"` or `"polish"`; an
adaptive-mesh problem runs its mesh loop inside the main stage and appends one
`"main"` stage per mesh iteration. Every stage runs and reports its
outcome as a value, even when an earlier stage did not converge; the one
exception is a stage that ends `kInterrupted`, after which no later stage
starts. A polish stage also does not run when a mesh update or the
re-transcription after it fails after a stage without a solution; the last
stage's `engine_notes["polish"]` says so. `result.status` mirrors the final
(last) stage's status.

Stages may mix engines: `solve(ipm, polish=sqp)` runs the interior-point
engine and then refines with SQP. Each engine solves its own hven problem
built from the same transcription, and the problem is re-transcribed before
every stage, so no layout one engine leaves behind reaches the next.

The `warm=` value seeds only the first stage that runs (presolve if requested,
else main); see [Warm starts](#warm-starts). Between stages inside one call:
a presolve stage runs the feasibility algorithm and hands the main stage its
**point** only — written back onto the problem by the stage's result — and not
its multipliers, which price the feasibility measure rather than the
objective. The main stage's own export seeds a `polish=` stage in full,
multipliers included. After a polish stage the problem holds the polish
stage's iterate and `result.status` is the polish stage's status; a polish
stage reports whatever it found, even when worse than the main stage's, so
read the stage with role `"main"` in `result.stages` when that is the outcome
you want.

The following raise `ValueError`, before any stage runs where the combination
is visible up front:

- `polish=` together with `mode="feasible"`.
- `presolve=` (True or an engine) together with `mode="feasible"`.
- a presolve stage asked of `SqpSolver` or `IpoptSolver` (`presolve=True` on
  such a main engine, or that engine as `presolve=`).
- `mode="feasible"` on an `SqpSolver` or `IpoptSolver`: neither has a
  feasibility-only mode.
- an adaptive-mesh problem with an `IpoptSolver` as the main engine.
- an engine named in any role that is already inside a solve.
- a problem or phase that is already inside a solve, in another thread or from a
  callback of its own solve (including a phase of a problem being solved).
- a `warm=` payload whose declaration-identity stamp differs from the current
  transcription's (naming both digests; see below).
- an argument of the wrong type, or an unrecognized `mode=` string.

## Results

A solve returns a {py:class}`~tychopy.solvers.SolveResult`:

| Property or method | Meaning |
| --- | --- |
| `status` | The deciding `SolveStatus`, from the last stage. |
| `stop_reason` / `message` | The last stage's `StopReason` and one-line message. |
| `stages` | `list[StageResult]`, in run order: presolve?, main, polish?. |
| `phases` | `list[PhaseResult]`, index-keyed like the OCP; empty for a bare VF problem. |
| `warm` | The `WarmStart` from the final deciding stage. |
| `structure_key` | The `DeclarationKey` that `warm` was taken under. |
| `eq_lmults`, `iq_lmults`, `bound_lmults` | The deciding stage's declared-space row and bound multipliers; empty when it reported none. After `mode="feasible"` they are not the problem's prices. |
| `converged()` / `bool(result)` | True for `kOptimal` or `kAcceptable`. |
| `objective()` / `iterations()` | The final stage's objective value and iteration count. |

The statuses that count as converged are `SolveStatus.kOptimal` (to the
requested tolerances) and `SolveStatus.kAcceptable` (to the acceptable
tolerance ladder; still a usable answer). Every other status —
`kIterationLimit`, `kInfeasible`, `kStalled`, `kDiverging`, `kNumericalError`,
`kInterrupted`, `kWorkLimit`, `kTimeLimit` — is not converged.
`StopReason` says which exit produced the status beside it; `kNone` means the
status names the cause on its own.

**End messages.** `message` says in words how the stage ended. Compare statuses in
a program, not messages. For four statuses the message says more than the name:

| Status | Interior-point engine | SQP engine |
| --- | --- | --- |
| `kOptimal` | `converged: optimality and feasibility tolerances met`. After a feasibility stage: `converged: feasibility tolerance met by a feasibility phase (IpmPhase::kSolve); optimality was not tested`. | The same first words. It can add `second order not verified` or `second order passed a test in double precision, not proved`. Where a test found a direction of negative curvature that leads down, it adds that the point `may be no local minimizer`. |
| `kAcceptable` | `converged to an acceptable level: the acceptable tolerances were met`, then the number of consecutive iterates or what stopped the solve. | `converged to an acceptable level: the solve stopped at a point inside the acceptable tolerances`, then the reason why it stopped there. |
| `kInfeasible` | `locally infeasible`, usually with `(uncertified: restoration reached a locally infeasible point)`. | Begins with `locally infeasible`, or with `locally infeasible to first order only` where the second-order check could not decide. It says whether it is `certified` that the constraints, linearized at the point, have no solution within the variable bounds. It adds `the point passed the second-order check` where that is so. |
| `kStalled` | `stalled: the iteration stopped making progress`, sometimes with the reason. | Begins with `stalled:` and gives the reason. |

The interior-point engine reports no second-order check. The SQP engine can go on
from an optimal point where its test found a direction of negative curvature that
leads down. If it then ends with another status, the message gives the objective at
that point and says that the solve has reached feasible points with a lower
objective since.

Each stage's {py:class}`~tychopy.solvers.StageResult` carries `role`,
`engine_name` (`"IpmSolver"`, `"SqpSolver"` or `"Ipopt"`), `mode` (which
objective the stage pursued), `status`, `stop_reason`, `message`, `iterations`,
`objective`, `kkt_residual`, `eq_violation`, `iq_violation` (max-norm; NaN when
unmeasured), `wall_time_s`, and two annex dicts for engine-specific
diagnostics: `engine_details` (`dict[str, float]`) and `engine_notes`
(`dict[str, str]`). `PhaseResult` carries one phase's slice: `index`,
`var_start`/`var_count`, `eq_start`/`eq_count`, `iq_start`/`iq_count`, and
the declared-space multiplier slices `eq_lmults`, `iq_lmults` and
`bound_lmults` (signed `z = zL - zU`).

(diagnostics-of-the-last-solve)=
`engine_details` keys by engine:

| Key | Engine | Meaning |
| --- | --- | --- |
| `feasibility`, `complementarity` | IpmSolver, SqpSolver | The engine's constraint-feasibility and complementarity measures. |
| `evaluation_errors` | all engines, when nonzero | Trial points where the model could not be evaluated. |
| `preprocessing_seconds`, `evaluation_seconds`, `kkt_seconds` | IpmSolver | Wall-clock seconds spent in setup/preprocessing, model evaluation, and KKT assembly/factorization/solve. |
| `factorizations` | IpmSolver, SqpSolver | KKT factorizations performed. |
| `symbolic_analyses` | IpmSolver | Symbolic matrix analyses performed. |
| `restoration_entries`, `restoration_iters` | IpmSolver, SqpSolver | Times feasibility restoration was entered and iterations spent in it. |
| `soc_steps` | IpmSolver, SqpSolver | Second-order corrections performed. |
| `watchdog_activations` | IpmSolver | Times the watchdog armed. |
| `inertia_corrections` | IpmSolver | Inertia-correction shifts applied. |
| `factor_memory`, `factor_flops` | IpmSolver | Memory and flops reported by the last factorization. |
| `funnel_width`, `filter_size`, `filter_resets`, `monotone_switches`, `monotone_iterations` | IpmSolver, when the mechanism ran | Final funnel width; stored filter pairs; filter resets; free-to-monotone switches; monotone iterations. |
| `proximal_regularization_primal`, `proximal_regularization_dual` | IpmSolver, when the mechanism ran | Proximal-regularization base shifts at the last factorized iteration. |
| `qp_minor_iters` | SqpSolver | Minor iterations of the QP kernel. |
| `steps_accepted`, `rejected_steps` | SqpSolver | Trial steps accepted and rejected. |
| `infeasibility_certified` | SqpSolver, when certified | `1.0` when the engine certified infeasibility. |
| `constraint_violation` | Ipopt | Ipopt's combined constraint violation. |

When evaluating the start point raises, for example outside a data table,
`engine_details` has no engine counters. When the start point only gives `NaN` or
infinity, the counters are there.

Multipliers are empty when a stage ended without prices for the caller's
constraints — an infeasible exit, a stop inside restoration, or a numerical
failure that measured none (and, for Ipopt, when it returned restoration
multipliers or none). Then `eq_lmults`, `iq_lmults`, `bound_lmults` (and the
phase slices cut from them), and `warm`, are empty, and
`engine_notes["multipliers"]` says why. The constraint values at the returned
point stay readable whenever the engine measured them, and show which
constraints block the solution: `return_equal_con_vals`,
`return_inequal_con_vals`, `return_u_spline_con_vals`, `return_traj_error`, and
`return_link_equal_con_vals`/`return_link_inequal_con_vals`. The SQP engine
measures them at an infeasible point too; the interior-point engine does not,
and `engine_notes["residuals"]` then says so.
`engine_notes` also carries `warm_payload`, `warm_handoff`, `warm_export`,
`last_evaluation_error`, `mesh_check`, `polish`, `objective_rescale`, and Ipopt's
`status`, `normalized`, `residuals` and `tolerance_baseline`.

## Warm starts

A previous {py:class}`~tychopy.solvers.SolveResult`, or its
{py:class}`~tychopy.solvers.WarmStart` payload, passes as `warm=` to
`solve()` or `set_jet_job()`:

```python
r1 = phase.solve(slv.IPM())
r2 = phase.solve(slv.IPM(), warm=r1)
r3 = phase.solve(slv.IPM(), warm=r1.warm)
```

The value is read, not consumed. The solve starts from the point in the payload,
not from the trajectory set with `set_traj()`: after a new start guess, leave
`warm=` out, or the solver may return the old solution again. A `WarmStart` holds the declared-width primal
`x`, the bound multipliers `z = zL - zU`, the `DeclarationKey` `key` it was
taken under, and opaque per-engine `extensions` (tag plus payload bytes); the
row multipliers are read from the `SolveResult`. `WarmStart` is obtained from
a solve; its fields are read-only.

The declaration key is the protection against seeding from a different
declared problem: it covers the declared variable and row counts and bounds,
so a changed transcription (a mesh refinement, say) produces a different key.
A usable payload whose key does not match the current transcription's raises
`ValueError` naming both digests.

A payload that is *empty*, or that carries a non-finite value in any block, is
not an error: the first stage runs cold from the problem's current point and
records why in `engine_notes["warm_payload"]`. An empty payload skips the key
check; a non-finite payload is still key-checked first. This keeps the retry
idiom working — a diverged solve's export is exactly the payload most likely
to be non-finite. A payload taken from a solve whose deciding stage ran
`Mode.Feasible` seeds an optimality stage's **primal only** (the feasibility
stage's multipliers price a different objective), recorded in the same note; a
bare `WarmStart` carries no mode record and is taken as given. Inside one call,
a `polish=` stage is seeded from the main stage's export, multipliers
included; when that export is unusable — or the two engines read the problem's
bounds differently because their `common.infinite_bound` options differ — the
polish stage runs cold and records why in `engine_notes["warm_handoff"]`.

`SolveResult`, `StageResult`, `PhaseResult`, `WarmStart`, `WarmExtension` and
`DeclarationKey` are picklable, so a warm-start payload can be saved and
reloaded in another process.

## Problem containers

`OptimizationProblemBase` is the shared base of every solvable object: the
optimal-control {py:class}`~tychopy.optimal_control.PhaseInterface` and
{py:class}`~tychopy.optimal_control.OptimalControlProblem`, and the bare
`OptimizationProblem` container for a hand-assembled NLP. It owns no engine.

| Property or method | Meaning |
| --- | --- |
| `num_partitions` | Number of NLP matrix partitions. Assignment raises `ValueError` below 1. |
| `set_num_partitions(n)` | Sets the partition count. The linear solver's thread count is the engine option `common.threads`. |
| `solve(engine, mode="optimal", presolve=False, polish=None, warm=None)` | Runs a staged solve and returns a `SolveResult`. |
| `set_jet_job(prototype, mode="optimal", presolve=False, polish=None, warm=None)` | Stages a batched solve for `Jet.map`, with the same arguments as `solve()`. |

`OptimizationProblem` adds the bare-NLP construction surface: `set_vars`,
`return_vars`, `add_equal_con`, `add_inequal_con`, and `add_objective`, for
problems written directly against VectorFunctions. `set_jet_job` checks the
refusal matrix eagerly and keeps the named engines alive as long as the
problem is; the warm payload is copied into the problem's own storage.

`Jet.map` runs a batch of problems, either from a prepared list or from a
factory callable plus an argument sequence, with an optional verbose flag.
Each problem runs whichever solve `set_jet_job` staged on it, on a fresh clone
of each named engine: interior-point and SQP clones run with one thread and
silently, while an Ipopt clone copies its option map. A generator that returns
no problem raises `ValueError`, naming the job number counted from 0. Example (adapted from
`examples/python_examples/HangingChain.py`):

```python
def Job(target_length):
    phase = build_phase(target_length)
    phase.set_jet_job(slv.IPM({"common.verbosity": "kSilent"}), presolve=True)
    return phase

results = slv.Jet.map(Job, job_args, True)
```

## The Ipopt backend

Builds configured with `ENABLE_IPOPT` can hand the identical transcribed NLP
to a linked Ipopt installation. `IpoptSolver` is constructed with no
arguments and passed to `solve()`/`set_jet_job()` like any other engine;
`ipopt.options` is a `dict[str, str]` forwarded verbatim to Ipopt after a
matched-tolerance baseline (read from a default-constructed hven
interior-point option set: `tol`, `constr_viol_tol`, `acceptable_tol`,
`acceptable_constr_viol_tol`, `max_iter`), so entries win. Reading the
property returns a copy; assign a whole dict to change it.

```python
ipopt_available = slv.ipopt_available()   # True iff this build has Ipopt support
ipopt = slv.IpoptSolver()                 # raises RuntimeError naming ENABLE_IPOPT if absent
ipopt.options = {"tol": "1e-8"}
result = phase.solve(ipopt)
```

The backend always performs a single NLP solve of the full objective-bearing
problem. `mode="feasible"` on an `IpoptSolver` raises `ValueError`, as does an
adaptive-mesh problem with an `IpoptSolver` as the main engine. A stage run by
Ipopt reports `engine_name == "Ipopt"`, `status` mapped from Ipopt's return
status, `stop_reason == kNone`, `message` as the raw Ipopt status name with
` (Ipopt delivered no solution)` added when Ipopt returned none, NaN
residuals (Ipopt reports one combined `constraint_violation` in
`engine_details` and no stationarity measure), and the annex notes listed
above.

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

## Class and enumeration reference

```{eval-rst}
.. autoclass:: IpmSolver
   :members:

.. autoclass:: SqpSolver
   :members:

.. autoclass:: IpoptSolver
   :members:

.. autofunction:: ipopt_available

.. autoclass:: EngineOptions
   :members:

.. autoclass:: SolveResult
   :members:

.. autoclass:: StageResult
   :members:

.. autoclass:: PhaseResult
   :members:

.. autoclass:: WarmStart
   :members:

.. autoclass:: WarmExtension
   :members:

.. autoclass:: DeclarationKey
   :members:

.. autoclass:: SolveStatus
   :members:

.. autoclass:: StopReason
   :members:

.. autoclass:: Mode
   :members:

.. autoclass:: OptimizationProblem
   :members:

.. autoclass:: Jet
   :members:
```
