# How to control parallelism and threading

Tycho maintains a process-global thread pool that is shared by all parallel
work: batch integrations, Jacobian evaluations, and the optimizer's NLP
partition passes. The default pool size is the machine's hardware concurrency,
which is usually the right choice — but you may need to pin it lower when
running Tycho inside a larger multi-process job, or raise it selectively for a
batch integration sweep. This recipe shows how to read and set the thread count,
how to exploit parallelism across many independent integrations, and how to
configure the optimizer's NLP partition count without conflating it with the
linear-solver thread count.

This recipe assumes you have already constructed an integrator — see
{doc}`Choosing an integrator </how_to/choosing_an_integrator>`.

The C++ tabs show the equivalent calls — illustrative fragments that assume
`integ`, `ode`, and `phase` already in scope plus the headers and
`using namespace` lines shown in the first tab, not standalone programs.

## How it works

A few facts about the threading model explain the behavior of the calls below:

- **One process-global pool.** Tycho owns a single work-stealing thread pool,
  created lazily the first time parallel work is requested and sized to the
  machine's hardware concurrency. Every parallel operation — batch integration,
  the optimizer's Jacobian partitions, internal dispatch — draws from this same
  pool. Resizing it with `set_num_threads(n)` changes the budget for *all*
  parallel work at once, which is why it is meant to be called once at startup.
- **Parallelism pays off in batches, not single runs.** Distributing work to the
  pool has overhead. A single short integration or a single small solve will not
  recover that cost — the win comes when you have many independent units of work
  (a grid of initial conditions, a Monte-Carlo sweep, a manifold fan-out), where
  each worker stays busy on its own trajectory with no shared mutable state.
- **Threads and SIMD are different axes.** The thread pool spreads *separate*
  trajectories across cores. Orthogonally, Tycho's SuperScalar (SIMD)
  vectorization packs several trajectories' arithmetic into one wide instruction
  inside a single worker — the batched state-transition-matrix paths use this.
  The two compose, and SIMD is automatic where the dynamics support it. In Python,
  `integ.vectorize_batch_calls = False` turns it off for batches of trajectories,
  and `integ.enable_vectorization = False` for the state-transition matrix of a
  single trajectory.
- **A problem or phase solves alone.** A `solve()` latches its problem object —
  an `OptimalControlProblem` also latches each of its phases — so a second solve
  of the same problem or phase from another thread, or from a callback of its
  own solve, raises `ValueError`; use a copy for each thread.

## Query and set the thread count

The utilities submodule exposes three functions for thread management:

::::{tab-set}
:::{tab-item} Python
```python
from tychopy import utils

cores = utils.get_core_count()     # physical CPU cores
n     = utils.get_num_threads()    # current pool size (default: hardware_concurrency)

utils.set_num_threads(4)           # resize to 4 worker threads
```
:::
:::{tab-item} C++
```cpp
#include <tycho/tycho.h>
using namespace tycho;
using namespace tycho::oc;
using namespace tycho::solvers;

int cores = utils::get_core_count();    // physical CPU cores
int n     = utils::get_num_threads();   // current pool size (default: hardware_concurrency)

utils::set_num_threads(4);              // resize to 4 worker threads
```
:::
::::

`set_num_threads(n)` is a process-global call intended to be made once at
startup, before any parallel work begins. Do not call it from inside a parallel
region or from a worker thread.

Passing `n <= 1` (including zero or negative values) selects single-threaded
mode: the pool stays alive but all work runs inline on the calling thread. This
is useful for reproducible profiling and for checking whether a result changes
under serial execution — see
{ref}`Get identical results from run to run <identical-results-from-run-to-run>`:

::::{tab-set}
:::{tab-item} Python
```python
utils.set_num_threads(1)   # single-threaded — pool bypassed, work runs inline
```
:::
:::{tab-item} C++
```cpp
utils::set_num_threads(1);   // single-threaded — pool bypassed, work runs inline
```
:::
::::

Tycho does not clamp `n` to the core count. If you set it higher than the
number of physical cores, the pool will still work correctly — the operating
system scheduler handles over-subscription. Whether that is beneficial depends
on your workload.

## Parallelize a batch of independent integrations

A single short integration does not benefit from multi-threading — the overhead
of distributing work to the pool dominates. Parallelism pays when you have many
independent initial conditions to propagate, such as a grid of departure
conditions, a Monte Carlo uncertainty sweep, or a manifold computation that
fans out from a periodic orbit.

Prepare a list of initial-condition vectors and a matching array of final times,
then call `integrate_parallel`:

::::{tab-set}
:::{tab-item} Python
```python
import numpy as np
from tychopy import utils

# Representative initial condition. The integrator's input vector is the ODE
# state (6 dynamical components here) followed by the initial-time slot, so it
# has length 7 — which is why the perturbation below draws randn(7).
x0_base = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

x0s = [x0_base + np.random.randn(7) * 1e-4 for _ in range(500)]
tfs  = np.full(500, 10.0)

results = integ.integrate_parallel(x0s, tfs, threads=utils.get_num_threads())
# results[i] is the final state-and-time vector for x0s[i]
```
:::
:::{tab-item} C++
```cpp
// x0s: std::vector<Eigen::VectorXd> of initial states; tfs: Eigen::VectorXd.
// The third argument is the partition count (the C++ analogue of threads=).
auto results = integ.integrate_parallel(x0s, tfs, utils::get_num_threads());
// results[i] is the final state-and-time vector for x0s[i]
```
:::
::::

For trajectory output use `integrate_dense_parallel`:

::::{tab-set}
:::{tab-item} Python
```python
trajs = integ.integrate_dense_parallel(x0s, tfs, threads=utils.get_num_threads())
# trajs[i] is the dense trajectory for x0s[i]
```
:::
:::{tab-item} C++
```cpp
auto trajs = integ.integrate_dense_parallel(x0s, tfs, utils::get_num_threads());
// trajs[i] is the dense trajectory for x0s[i]
```
:::
::::

Both methods release the GIL for the duration of the parallel work, so they are
safe to call from a Python thread without blocking other threads. The `threads`
argument sets how many blocks the batch is split into and dispatched onto the
**global** pool — it does *not* create new threads or resize the pool. The actual
concurrency is therefore bounded by the global pool size: if you have called
`set_num_threads(1)` (single-threaded mode), parallel calls run serially
regardless of the `threads` value, and a `threads` value larger than the pool
size simply queues more blocks onto the same workers. Size the pool with
`set_num_threads(n)` first to control how much parallelism these calls can use.

A worked example that uses `integrate_dense_parallel` to fan out from a
heteroclinic trajectory is `examples/python_examples/Heteroclinic.py`.

## Set optimizer NLP partitions

The optimizer's NLP Jacobian can be computed in parallel by splitting the
collocation defects into partitions, each evaluated on a separate thread:

::::{tab-set}
:::{tab-item} Python
```python
phase.set_num_partitions(4)   # split the NLP into 4 partitions
```
:::
:::{tab-item} C++
```cpp
phase.set_num_partitions(4);   // split the NLP into 4 partitions
```
:::
::::

The partition count and the Pardiso linear-solver thread count are distinct
resources and are set independently. Set the latter on the engine you pass to
`solve()`, and only when you specifically need to pin it:

::::{tab-set}
:::{tab-item} Python
```python
from tychopy import solvers as slv

phase.set_num_partitions(4)
ipm = slv.IPM({"common.threads": 2})
phase.solve(ipm)
```
:::
:::{tab-item} C++
```cpp
phase.set_num_partitions(4);
IpmSolver ipm;
ipm.options().common.threads = 2;
phase.solve(ipm);
```
:::
::::

The partition count is also available as the read-write attribute
`phase.num_partitions`.

(linear-solver-threads)=
### What the linear solver does with its threads

With MKL, a sparse factorization uses at most 6 threads, even if you set
`common.threads` to a higher count. The forward and backward solves with the
factors run on one thread. Both limits come from hven, because MKL's Pardiso was
observed to return wrong results on some matrices without reporting an error:
factorizations on 8 threads, and parallel solves on 4 threads or more. On 4 to 7
threads, a wrong factorization was seen on one matrix only, an exactly singular
one (a dependent constraint).

A small KKT matrix is factorized as a dense one, on one thread (see
`linear.dense_policy`). The dense factorizations of the SQP engine's active-set
kernel use the count you set.

On large problems the serial solves cost some time. On the interior-point engine
you can set `linear.solve_parallelism` to `"kAdaptivePartitioning"` to run them in
parallel again; the SQP engine has no such option. With 4 threads or more, a solve
can then return a wrong result without an error.

### Idle linear-solver threads

Normally nothing needs to be done: Tycho sets a short wait time when it is
imported. This section explains what the linear solver's threads do after the
parallel step of a factorization, and how to change it.

By default, Intel's threads keep spinning for up to 200 ms before they sleep.
This takes time from Tycho's own threads, which evaluate the functions in
between on the same cores. On Linux and Windows, `import tychopy` sets
`KMP_BLOCKTIME=1` (1 ms), unless `KMP_BLOCKTIME`, `OMP_WAIT_POLICY`, or
`KMP_LIBRARY` is already set. On macOS Tycho uses no OpenMP library.

Measured on 8 cores with 8 evaluation threads and 6 solver threads over 14
example problems, 1 ms gave a time per iteration 4.4 % lower on average
(geometric mean), from 24 % lower to 3 % higher.

To choose another value, set the variable before the import, in the shell or
through `os.environ`. `200` gives Intel's usual value.

```python
import os

os.environ["KMP_BLOCKTIME"] = "10"
import tychopy
```

`KMP_BLOCKTIME` also applies to other packages in the process that use the same
library, for example NumPy built with MKL. If such a package has already
started the library before the import, the running process keeps its old value.
Child processes inherit the variable; there it takes precedence over
`OMP_WAIT_POLICY`, also if that is set later. For C++ programs Tycho sets
nothing; they can set the variable themselves before the library starts.

(identical-results-from-run-to-run)=
## Get identical results from run to run

With several threads, the last digits of a solve can differ from one run to the
next, because sums are formed in a different order. This holds for Tycho's
threads and for the threads of the linear solver, each on its own. On most
problems only the last digits of the result change. On a sensitive problem, the
number of iterations can change too, and a solve can even end with another
status.

To remove this cause on the same machine and the same build, use one thread in
both places: call `utils.set_num_threads(1)` and set the engine option
`common.threads` to 1. Keep environment variables such as `MKL_NUM_THREADS` the
same in all runs you compare, because their values can change the last digits too.
On macOS the factorization stores `common.threads` and does not apply it, so set
`VECLIB_MAXIMUM_THREADS=1` in the environment before the program starts. Even
with one thread, the runs are not guaranteed to be identical: the last digits,
and in rare cases a counter, can still differ.

::::{tab-set}
:::{tab-item} Python
```python
from tychopy import solvers as slv, utils

utils.set_num_threads(1)
ipm = slv.IPM({"common.threads": 1})
phase.solve(ipm)
```
:::
:::{tab-item} C++
```cpp
utils::set_num_threads(1);
IpmSolver ipm;
ipm.options().common.threads = 1;
phase.solve(ipm);
```
:::
::::

This costs speed. Use it for debugging and for comparing two versions.
A solve inside `Jet.map` already uses one partition and one linear-solver thread,
so it needs none of this.

## Parallel work inside a `Jet.map` generator

With more than one thread, `Jet.map` runs its jobs, including each call to the
generator, on pool workers. A worker cannot spread further work over the same
pool, so work that the generator starts itself behaves differently there:

- A single-trajectory `integrate_stm_parallel` runs its segments inline on the
  worker, one after another. The result is unchanged.
- A batch `integrate_parallel`, `integrate_dense_parallel`, or
  `integrate_stm_parallel` that splits more than one trajectory into more than
  one block raises `RuntimeError` ("nested dispatch from pool worker"). Pass
  `threads=1` to run the batch inline.
- A `solve()` on a problem that uses more than one partition raises the same
  error. A problem asks for several partitions by default and keeps only as many
  as its size supports (about 1000 Jacobian and Hessian entries each), so a
  small problem solves while a larger one raises. Call `set_num_partitions(1)`
  before solving inside a generator.
- A nested `Jet.map` runs its jobs inline on the worker, in order, stopping at
  the first one that fails, and prints no progress.

When a `Jet.map` job raises, the pool still runs the remaining jobs and raises
the first error in job order; an inline map stops at the first error.

The solve that `Jet.map` runs on the problem a generator returns is not affected:
it always uses one partition.

## Coordinate thread budgets

When combining batch integration with an optimizer solve in the same script, be
aware that both consume the same pool. A common pattern is to use a high thread
count for the initial-guess sweep and then let the optimizer run at the same
count for its Jacobian partitions:

::::{tab-set}
:::{tab-item} Python
```python
utils.set_num_threads(utils.get_core_count())

# Generate initial guesses in parallel
trajs = integ.integrate_dense_parallel(x0s, tfs, threads=utils.get_num_threads())

# Pick the most promising sweep result as the optimizer's initial guess
# (here just the first; in practice you would score the trajectories).
best_idx = 0

# Build and solve the phase — the engine uses the same global pool
from tychopy import solvers as slv

phase = ode.phase("LGL3", trajs[best_idx], 50)
phase.set_num_partitions(utils.get_num_threads())
phase.solve(slv.IPM())
```
:::
:::{tab-item} C++
```cpp
utils::set_num_threads(utils::get_core_count());

// Generate initial guesses in parallel
auto trajs = integ.integrate_dense_parallel(x0s, tfs, utils::get_num_threads());

// Build and solve the phase — the engine uses the same global pool
auto phase = ode.phase(TranscriptionModes::LGL3, trajs[best_idx], 50);
phase.set_num_partitions(utils::get_num_threads());
IpmSolver ipm;
phase.solve(ipm);
```
:::
::::

If you are running Tycho inside a larger parallel job (e.g. a SLURM task that
already allocates multiple processes), reduce both thread counts, Tycho's pool and
the engine option `common.threads`, to the cores allocated to your process. The
defaults follow the cores of the whole machine, and too many threads on a few cores
make a solve many times slower. This step reads a process environment variable, so
it is shown in Python only; in C++ read it with `std::getenv`:

```python
import os
allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", utils.get_core_count()))
utils.set_num_threads(allocated)
ipm = slv.IPM({"common.threads": min(8, allocated)})
```

## See also

- {doc}`Python reference </reference/python/utilities>` — `utils.set_num_threads`,
  `utils.get_num_threads`, `utils.get_core_count`, and `BumpAllocator`.
- {doc}`Python reference </reference/python/integrators>` — `integrate_parallel`,
  `integrate_dense_parallel`, `integrate_stm_parallel`, and all batch methods.
- {doc}`Choosing an integrator </how_to/choosing_an_integrator>` — how to pick
  an algorithm and configure tolerances before running a parallel batch.
