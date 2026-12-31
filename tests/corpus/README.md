# Solver robustness corpus

A corpus of optimal-control / NLP problems where the solver is expected to
struggle (poor scaling, redundant/conflicting constraints, cold-started or
degraded initial guesses, classic literature counterexamples for interior-
point / SQP methods, ...), plus a scoring harness (`scripts/run_corpus.py`)
that runs every problem and records how the solver's defaults behave on it.

**The corpus never gates anything.** Problems here are *expected* to fail,
diverge, or time out on current defaults — that is the point. Every
globalization/robustness change uses this corpus + harness as its evidence
engine for whether the change helps, by diffing two scorecards (`--diff`).
The only thing that *does* gate is the smoke test
(`tychopy/test/test_corpus_smoke.py`), which checks that every problem
module honors the contract below and that the harness runs end-to-end on two
fixed problems — it does not score or gate the rest of the corpus.

## Running

```bash
conda activate tycho
# Or: conda run -n tycho python scripts/run_corpus.py ...

python scripts/run_corpus.py                                   # run everything registered
python scripts/run_corpus.py --filter deg                      # only modules matching a substring
python scripts/run_corpus.py --out results.jsonl                # custom output path
python scripts/run_corpus.py --config common.max_iterations=200 # tweak engine options
python scripts/run_corpus.py --preset classic                 # named ipm preset
python scripts/run_corpus.py --cbwr --repeat 2                 # determinism check
python scripts/run_corpus.py --diff a.jsonl b.jsonl             # compare two runs
python scripts/run_corpus.py --backend sqp --filter hard_       # drive the hard tier through SQP
python scripts/run_corpus.py --backend ipopt --filter lit_      # drive the literature tier through Ipopt
python scripts/run_corpus.py --backend ipopt --config linear_solver=pardisomkl  # Ipopt options (verbatim strings)
```

On `--backend sqp`, the SQP engine has no feasibility mode, so the driver does
not pass `presolve` and does not run the `feasible_fallback` retry; it records
this in `notes`.

`--backend ipopt` requires a Tycho build configured with `-DENABLE_IPOPT=ON`;
the harness checks `tychopy.solvers.ipopt_available()` up front and fails
fast (before spawning any child) if that build support is missing.

Run from the repo root, in the `tycho` conda environment. **Stale user-site
trap:** if you have ever `pip install --user`-ed a tychopy build, Python's
user-site directory can shadow the conda env's `_tychopy` extension module.
Before trusting any run, verify with:

```bash
conda run -n tycho python -c "import tychopy, _tychopy; print(tychopy.__file__); print(_tychopy.__file__)"
```

`_tychopy.__file__` should point into `<conda env>/lib/python*/site-packages/`,
not `~/.local/lib/python*/site-packages/`.

## The problem-module contract

Every module under `tests/corpus/problems/` defines exactly:

```python
TIER = "degenerate" | "hard" | "literature"
TIMEOUT = <int seconds>          # subprocess kill ceiling
SOLVE_CALL = {"mode": "optimal", ...}   # kwargs for prob.solve(engine, **SOLVE_CALL)

def build():
    """Construct the problem (fully, but unsolved) and return it -- a
    Phase or an OptimizationProblem. Both expose `.solve(engine, mode=,
    presolve=, polish=, warm=)`, the one entry point for every solve shape;
    there is no per-problem `.optimizer`/engine -- the engine is built and
    owned by the driver (see below). Must not call `.solve()` itself, must
    not plot, must not write files, must not read wall clock."""
```

and, optionally, at most one of:

```python
NOTES = "<static string>"          # most modules omit this (implicit "")

def POST_SOLVE(prob) -> str:
    """Called on the ipm and sqp backends only, after the SOLVE_CALL-driven
    solve(s) have run, to compute notes that depend on post-solve state
    (e.g. hard_hypersens_stiff's `phase.mesh_converged` check -- the one
    module in the corpus that needs this)."""
```

- `TIER` groups problems by why they're hard: `"degenerate"` (structurally
  ill-posed: redundant/conflicting constraints, zero objectives, near-
  infeasibility), `"hard"` (realistic in-tree examples perturbed into a
  strained regime), `"literature"` (small classic NLP counterexamples for
  interior-point/SQP methods, verified against their cited source).
- `TIMEOUT` is a plain `int` (seconds); the harness passes it straight to
  `subprocess.run(..., timeout=TIMEOUT)` for the child process running this
  problem.
- `SOLVE_CALL` is a plain kwargs dict dispatched as
  `prob.solve(engine, **SOLVE_CALL)`. `presolve`, `polish`, and `warm`
  forward straight through to `solve()`. `mode` is `"optimal"` or
  `"feasible"`. `feasible_fallback` is consumed by the driver: when true and
  the first result's status is not exactly `SolveStatus.kOptimal`, the
  driver runs a second `prob.solve(engine, mode="feasible", warm=result)`.
  The recorded status and metrics are the first solve's; the retry's status
  goes in `fallback_status` (`"error"` if the retry raises, with the
  exception's type and text in `notes`) and `notes` states how the
  optimality solve and the retry each ended. On the `sqp`
  backend the retry does not run and `presolve` is not passed. See
  `tests/corpus/driver.py`'s module docstring for the full convention.
- `build()` constructs the ODE/dynamics, the phase or `OptimizationProblem`,
  and boundary values/bounds/objective, and returns the unsolved problem
  object. Engine settings the problem itself owns go in `OPTIONS`, since the
  engine does not exist until the driver constructs it.
- `OPTIONS` is a dict of option names to values. On the `ipm` and `sqp`
  backends, each entry whose name is in `engine.options.keys()` is assigned
  with `engine.options[name] = value` before the harness `--config`
  overrides are applied, so a CLI override still wins. Names the engine does
  not expose are collected in the notes as
  `not options of this engine: ...`. On the `ipopt` backend `OPTIONS` is not
  used.
- `NOTES` and `POST_SOLVE` are mutually exclusive. On the `ipopt` backend
  `NOTES` is included but `POST_SOLVE` is skipped.
- `build()` (and `POST_SOLVE`, if defined) must be silent w.r.t. side
  effects that would make corpus runs non-reproducible or slow: no plotting,
  no file writes, no wall-clock reads.
- A problem module cannot select or refuse a backend — that is exclusively
  the harness's `--backend` flag.

`registry.py` exposes `ALL_PROBLEMS: list[str]` — the tier-grouped list of
module names (no package prefix) that both the harness and the smoke test
import as the single source of truth for "what's in the corpus."

## Driver result keys

`tests/corpus/driver.py::run(module, configure, backend="ipm",
backend_options=None, call_shape="module", preset=None)` builds, solves, and
returns:

| key | value |
| --- | --- |
| `solve_status` | the optimality solve's status name (e.g. `"kOptimal"`) |
| `fallback_status` | the feasibility retry's status name, `"error"` when it raised, or `None` when there was no retry |
| `stop_reason` | the optimality solve's stop-reason name, falling back to its final stage |
| `message` | the optimality solve's message, falling back to its final stage |
| `objective` | `None` when not finite |
| `iterations` | the sum of `stage.iterations` over all stages of the optimality solve |
| `notes` | module notes, plus backend/driver notes (e.g. unsupported `OPTIONS`) |
| `backend` | `"ipm"`, `"sqp"`, or `"ipopt"` |
| `call_shape` | `"module"` or `"optimize"` |

## Statuses

The harness maps the solver's `SolveStatus` name to a JSONL `status`
exhaustively:

| `SolveStatus` member | harness `status` |
| --- | --- |
| `kOptimal` | `converged` |
| `kAcceptable` | `acceptable` |
| `kInfeasible` | `infeasible` |
| `kStalled` | `stalled` |
| `kIterationLimit` | `iteration_limit` |
| `kWorkLimit` | `work_limit` |
| `kTimeLimit` | `time_limit` |
| `kInterrupted` | `interrupted` |
| `kDiverging` | `diverged` |
| `kNumericalError` | `numerical_error` |
| *(anything else)* | `error` (with the unrecognized name recorded in `notes`) |

Three more `status` values are synthesized entirely by the harness:
`feasible` (the module's `SOLVE_CALL` asked for `"mode": "feasible"` and the
solve succeeded, ending `kOptimal` or `kAcceptable`: a feasibility success is
not an optimality success), `timeout` (the child was killed after exceeding
`TIMEOUT`), and `error` (nonzero child exit code, missing/malformed result
file — including valid JSON that is not an object or has no string
`solve_status` — or an uncaught exception).

## Backends

Every problem module's `build()` is identical regardless of backend — only
the driver's dispatch after `build()` returns changes:

- **ipm** (default) and **sqp** share one branch and differ only in the
  engine built (`IPM` or `SQP`). On `ipm` the driver first applies any
  `--preset` to the `IpmSolver` constructor, then applies the module's
  `OPTIONS` entries the engine exposes, then the harness `configure(engine)`
  (from `--config`), then dispatches the selected solve.
  The SQP engine has no feasibility mode, so on this backend the driver does
  not pass `presolve` and does not run the `feasible_fallback` retry; the
  notes say so.
- **ipopt** requires a Tycho build configured with `-DENABLE_IPOPT=ON` and
  constructs an `IpoptSolver` engine, assigns the `--config` mapping to its
  `.options` dict verbatim as strings, and always runs one
  `prob.solve(engine)` — regardless of `SOLVE_CALL` and `call_shape`
  (recorded in `notes` instead). `OPTIONS`, the harness `configure` callback,
  and `POST_SOLVE` are not used; `NOTES` is still included.

On the `ipm`/`sqp` path the engine is an `IpmSolver` or
`SqpSolver` instance the driver constructs and passes to `solve()`; there is
no per-problem `.optimizer`/engine.

## The harness CLI (`scripts/run_corpus.py`)

This file is *also* its own subprocess child entry point — there is no
separate child script. Per-problem execution:

1. The parent imports `problems.<name>` just far enough to read its `TIER`
   and `TIMEOUT` (module-level constants only; `build()` is not called in
   the parent process).
2. The parent spawns
   `python scripts/run_corpus.py --_child <name> --_config <json> --_result-file <path> --_backend <ipm|sqp|ipopt> --_call-shape <module|optimize> [--_preset <name>]`
   and waits up to `TIMEOUT` seconds.
3. The child imports the module and `tests/corpus/driver.py`, calls
   `driver.run(module, configure, backend=..., backend_options=..., call_shape=..., preset=...)`
   (`--_config`'s JSON doubles as both the ipm/sqp `configure` source and
   the ipopt `backend_options`), and writes the returned dict as JSON to
   `--_result-file`.
4. The parent reads that file (if the child exited 0 and it exists), maps
   the solve status to a status, and builds the JSONL record.

### Why the result is a file, not a printed line

The solver's C++ console output goes through its own buffered stdio stream;
when the subprocess's stdout is captured through a pipe (not a tty), that
buffer flushes on a schedule independent of Python's own `sys.stdout`
buffer. The two streams interleave at the *byte* level, not the *line*
level — printing JSON to stdout can land in the middle of a still-buffered
solver output line, corrupting both. Writing the result to a dedicated file
next to (not through) the child's stdout sidesteps the race entirely: the
parent only reads that file after the child process has fully exited (so it
has definitely been closed/flushed). The child's captured output is used
only for failure notes.

### `--config KEY=VALUE ...`

On the **ipm** and **sqp** backends, each `VALUE` is parsed as `int`, then
`float`, then `true`/`false` (any case) as `bool`, then left as plain text
(first cast that works wins) — e.g.
`--config common.max_iterations=200 common.feasibility_tol=1e-8` sets an int
and a float. `KEY` must name an option the engine exposes in `.options` (see
`IPM().options.keys()` for the list); an error assigning it inside the child
is recorded by the parent as `status: "error"`.

On the **ipopt** backend, each `VALUE` stays a plain string (no int/float
casting — Ipopt's own option parser does its own type coercion) and the
whole `{KEY: VALUE}` mapping populates the `IpoptSolver` engine's `.options`
dict verbatim (e.g. `--config linear_solver=pardisomkl tol=1e-8`).

### Other CLI flags

- `--preset NAME` names an `IpmSolver` preset (e.g. `classic`, `filter_l1`,
  `soc_recovery_l1`, `soc_proximal`, `merit_l1`) and is allowed only with
  `--backend ipm`; any other backend raises a clear `SystemExit`. The preset
  replaces the engine's defaults except verbosity; the problem's `OPTIONS`
  then apply, then `--config`. An unknown preset name is rejected by hven
  and recorded as an `error`.
- `--call-shape {module,optimize}` (default `module`): `module` runs the
  module's declared `SOLVE_CALL`; `optimize` always runs a single
  `{"mode": "optimal"}` solve on the ipm/sqp backends.
- `--filter SUBSTRING` runs only problems whose module name (as it appears
  in `registry.ALL_PROBLEMS`) contains `SUBSTRING`.
- `--cbwr` sets `MKL_CBWR=AUTO,STRICT` in every child's environment, for
  bitwise-reproducible MKL reductions across repeats/machines.
- `--repeat N` runs every selected problem `N` times (default 1), appending
  one JSONL record per run — used to check repeat-to-repeat determinism
  before trusting a scorecard as a baseline.
- `--out PATH` selects the output JSONL path (default `corpus_results.jsonl`
  in the current directory).

### `--diff A.jsonl B.jsonl`

Prints a per-problem table of backend, status, and iteration-count changes
between two previously recorded JSONL files, plus summary counts
(`unchanged`, `changed`, `changed objective`, `improved`, `regressed`,
`only-in-a`, `only-in-b`, `not comparable`). If a file has multiple records
for the same problem (e.g. from `--repeat`), the diff compares each file's
*last* recorded run per problem. Does not run anything; exits after printing.

Status changes are ranked lower-is-better as
`converged < acceptable < feasible < infeasible = stalled = iteration_limit = work_limit = time_limit = failed < interrupted < diverged < numerical_error = singular_kkt < timeout < error`;
a lower rank is an improvement. A status change within the failed rank group
is printed as `changed` and counted as changed, never improved or regressed.
Equal ranks outside that group count as unchanged (unrecognized statuses rank
99). For converged against converged, an objective difference above 1e-4
(relative, or absolute when the old objective has magnitude below 1) is
printed as `changed objective` and counted. An old record (backend `"psiopt"`
or absent, and no `fallback_status`) of a problem whose module uses
`feasible_fallback` may hold the retry's result: it is annotated that the old
status may be the retry's, counted on the `not comparable` line, and left out
of the comparison totals.

Older files still load because `--diff` reads only the problem name,
backend, status, iterations, and objective (so missing `preset`/`config`
fields are harmless): a missing `backend` or the old name `"psiopt"` is
treated as `"ipm"`, and the retired statuses `"failed"` and `"singular_kkt"`
remain in the rank table.

## JSONL schema

One JSON object per line, one line per (problem, repeat):

```json
{"problem": "...", "tier": "...", "status": "converged|acceptable|feasible|infeasible|stalled|iteration_limit|work_limit|time_limit|interrupted|diverged|numerical_error|timeout|error",
 "solve_status": "..." | null, "fallback_status": "..." | null,
 "stop_reason": "..." | null, "message": "..." | null,
 "iterations": <int, -1 if unavailable>, "wall_s": <float>,
 "objective": <float | null>, "returncode": <int | null>, "notes": "...",
 "backend": "ipm|sqp|ipopt", "call_shape": "module|optimize",
 "preset": <str | null>, "config": {...}}
```

- `solve_status`, `stop_reason`, `message`, `objective`, and `iterations`
  come from the optimality solve's driver result; they are `null` for
  `timeout` and for `error` cases that never produced a result.
  `fallback_status` is the feasibility retry's solve status, `"error"` when it
  raised, or `null` when there was no retry; older records may omit it.
- `iterations` is the driver's stage-iteration sum for the optimality solve;
  it is `-1` for `timeout` and whenever the child result has no integer
  `iterations` (the note records that it was unavailable).
- `wall_s` is measured by the parent around the child subprocess call
  (`time.monotonic()` before/after `subprocess.run`) — this is the one
  wall-clock read in the whole system, and it lives in the parent, never in
  a problem module's `build()`.
- `returncode` is `null` only for `timeout`; otherwise it is the child's
  exit code (which can be `0` for an `error` record when no result file was
  written).
- `objective` is `null` when the driver found it non-finite, and for
  `timeout`/`error`.
- `notes` holds module notes, driver notes (e.g. unsupported `OPTIONS`), or
  the timeout/error reason.
- `backend` and `call_shape` record the flags selected for this run.
- `preset` is the `--preset` name or `null`, and `config` is the parsed
  `--config` overrides as a dict. Older files may omit both.

## Literature tier

The literature tier's problems (`lit_*.py`) are small, static (dynamics-free)
NLPs from the optimization literature, each chosen because a specific class
of NLP algorithm is documented to struggle on it (jamming, the Maratos
effect, a failed constraint qualification, bad scaling, merit-function
cycling). Every `lit_*` module uses
`tychopy.solvers.OptimizationProblem` directly instead of a workaround phase:

```python
prob = tychopy.solvers.OptimizationProblem()
prob.set_vars([...])                          # initial guess, plain list/ndarray
prob.add_objective(scalar_func, [indices])     # optional -- omit entirely for
                                                # a pure-feasibility problem
prob.add_equal_con(vector_func, [indices])     # g(x) == 0
prob.add_inequal_con(vector_func, [indices])   # g(x) <= 0  (see below)
result = prob.solve(tychopy.solvers.IPM())
prob.return_vars()
```

`add_objective`/`add_equal_con`/`add_inequal_con` each take a
`tychopy.vector_functions` expression (built from `Arguments(n)`, exactly
as in phase-based constraints) and a list of variable indices into the flat
vector passed to `set_vars`; the expression's input width must equal
`len(indices)`. There is no separate variable-bounds API on
`OptimizationProblem` (unlike `Phase`'s `add_lu_var_bound` etc.) — simple
bounds like `x_i >= 0` are encoded as ordinary inequality constraints
(`-x_i <= 0`).

**Inequality sign convention**: `add_inequal_con` (both on `Phase` and on
`OptimizationProblem`) requires the constraint function to be `<= 0` at a
feasible point — confirmed in `doc-legacy/tutorials/PhaseGuide.rst`,
"Inequality Constraints" section: "we assume our function is in the feasible
region whenever its value is negative." A literature-problem constraint
stated as `h(x) >= 0` in its source is therefore encoded here as
`-h(x) <= 0`.

Every `lit_*` module's docstring records the full citation for its source,
the verified formulation, where it was verified, and any correction made
after checking the source. `lit_cycling.py` (the Chamberlain, Powell,
Lemarechal, Pedersen 1982 watchdog-paper cycling example) is **not**
present: the paper is paywalled with no accessible preprint, and no
secondary source reproduces its motivating example. Literature-tier problems
are verified against an accessible source rather than implemented from
memory, so it was skipped. The corpus has 17 problems (within the 15-25
target range).

## Smoke-test end-to-end case

`test_harness_end_to_end_fast_problems` runs the harness end-to-end on two
fast real problems: `deg_dup_equality` (expected `converged`) and
`deg_conflicting_equality` (expected `infeasible` or another failure, never
`converged` or `acceptable`). It checks the records' shape and statuses, not
that corpus problems converge generally.

## Recorded sweep data

`tests/corpus/campaign/` holds the results of a July 2026 sweep over the
globalization settings of an earlier interior-point solver (aggregate CSV and
JSON, and the example runs). The analysis is in
`docs/dev/analysis/2026-07-e2-g8-campaign.md`. The solver's defaults are now
chosen and tested in hven.
