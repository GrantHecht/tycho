# Tycho — Claude Code Memory

## Project Overview

Tycho is an independently maintained fork of [ASSET (AlabamaASRL/asset_asrl)](https://github.com/AlabamaASRL/asset_asrl),
a high-performance C++/Python library for trajectory design and optimal control.
The core use cases are general optimal control problems (solved via direct collocation)
and space trajectory optimization. The built-in optimizer is hven's
**IpmSolver** (a high-performance interior-point solver, part of the
`hven` NLP solver library tycho consumes as a submodule).

The Python-facing module is `_tychopy` (nanobind extension) imported via the `tychopy` package.
The top-level C++ namespace is `tycho`.

## A Word of Caution for Multi-Agent Workloads

Compiling tycho is very computationally expensive, and you MUST therefore be careful about
how many parallel jobs are being used in any given build, and how many agents are building
simultaneously.

As a rule of thumb:
- macOS (Apple Silicon): ALWAYS use -j6 for builds
- Linux / Windows (32 GB+): ALWAYS use -j6 for builds
- DO NOT PERFORM MORE THAN 2 SIMULTANEOUS BUILDS AT ONCE
- **NEVER launch a second build if one is already running** — not even in the background.
  If you started a build with `run_in_background`, WAIT for the completion notification
  before running any other `ninja` or `cmake --build` command. Two concurrent builds WILL
  OOM the system. This applies within a single conversation, not just across agents.

## Repository Structure

Top-level files of note: `CMakeLists.txt` (root build), `CMakePresets.json`, `CMakeSettings.json` (MSVC),
`pyproject.toml` (Python packaging).

```
include/                Public C++ API headers
  tycho/
    tycho.h             Master umbrella — includes all public modules
    vector_functions.h  VectorFunction subsystem umbrella
    typedefs.h          Eigen type aliases umbrella
    utils.h             Utilities umbrella
    integrators.h       Integrators umbrella
    optimal_control.h   Optimal control umbrella
    solvers.h           Solvers umbrella
    astro.h             Astrodynamics umbrella
    detail/             Template implementation bodies (included automatically)
      utils/            Threading, math helpers, type utilities
      typedefs/         Eigen type aliases
      vf/               VectorFunction implementation (core/ — incl. the CRTP base,
                          ComputableBase/DenseFunctionBase in core/computable_base.h
                          and core/dense_function_base.h — expressions/, operators/,
                          derivatives/, scaling/, type_erasure/, common/)
      integrators/      RK steppers and coefficients
      optimal_control/  Phase/ODE transcription (core/, phase/, transcription/,
                          interp/, builder/)
      astro/            Astrodynamics models

      solvers/          Tycho's own solver-side headers (the engine itself
                          lives in hven — see dep/hven below):
        engines.h       engine handles (IpmSolver, SqpSolver, IpoptSolver) and stage dispatch
        solve_types.h   solve status, result and option types
        nlp_backend.h   problem base and Ipopt backend entry points
        jet.h           batched solve driver
        ipopt/          Ipopt TNLP adapter (tnlp_adapter.h)
      solvers_vf/       OptimizationProblem's declaration (optimization_problem.h),
                          the VectorFunction-coupled convenience layer over the
                          solver — its implementation lives in src/solvers/
      hven_namespaces.h Name bridge to hven: keeps tycho::solvers::X /
                          tycho::utils::X / tycho::X naming what it always did,
                          now that the definitions live in hven

src/                    C++ source code (private implementation)
  tycho_internal.h      Internal aggregate (forwards to include/tycho/tycho.h)
  pch.h / pch.cpp       Precompiled header
  bindings/             ALL Python binding code — nanobind .cpp files, *_bind.h
                          headers, function_registry.h (TychoBind<T> trait),
                          type_casters.h, tycho_module.cpp
  vf/                   tycho_vector_functions.h aggregate + function_domains.cpp
  optimal_control/      tycho_optimal_control.h aggregate + snake_case .cpp files
  solvers/              solver-side sources (target solvers_vf; links hven::hven):
    tycho_solvers.h     aggregate
    optimization_problem.cpp  OptimizationProblem convenience layer
    solve_pipeline.cpp  staged solve() pipeline
    solve_types.cpp     solve status and result helpers
    engines.cpp         engine handles and stage dispatch
    ipopt_tnlp_adapter.cpp    Ipopt TNLP adapter
    ipopt_backend_stub.cpp    no-Ipopt stub
    transcribed_problem.cpp   TranscribedProblem
    transcription_declaration.cpp  declaration helpers
    pieces_nlp.cpp      hven::Nlp view over the transcribed pieces
  astro/                tycho_astro.h aggregate + snake_case .cpp files
  integrators/          tycho_integrators.h aggregate (header-only)
  utils/                tycho_utils.h aggregate + private utility .cpp files
  typedefs/             tycho_typedefs.h aggregate (header-only)

psiopt/                 The interior-point engine's former in-tree home.
                          FROZEN and UN-BUILT: the engine now lives in hven
                          (dep/hven), the root build no longer adds this
                          directory, and nothing in tycho includes from it.
                          Kept for reference only, until it is removed.

tychopy/                Python package (pure-Python layer over _tychopy extension)
  vector_functions/     Python-side VectorFunction utilities
  optimal_control/      Pure-Python ODE base class, mesh-error plotting
  solvers/              Python solver helpers
  astro/                Astrodynamics helpers — frames, models, constants,
                          SPICE read, date utilities, Lambert wrappers
  utils/                Python utility helpers
  extensions/           Python extension helpers
  test/                 Test suite (pytest-style, organised by subsystem)

dep/                    Vendored submodule dependencies
  eigen/                Eigen (MPL-2.0)
  fmt/                  {fmt} (MIT)
  nanobind/             nanobind (BSD)
  pocketfft/            pocketfft (BSD-3)
  hven/                 hven (Apache-2.0) — the NLP solver library: the
                          interior-point engine (IpmSolver), the SQP engine
                          (SqpSolver), the sparse-KKT backends, the solver-neutral
                          Nlp/Problem interface, and the runtime support layer
                          they need. Consumed as a CMake subdirectory (target
                          hven::hven); TYCHO_HVEN_DIR points the build at a
                          different checkout. It carries nested submodules of
                          its own (eigen, fmt, lusol-cpp), so it needs
                          `--recursive` to initialise.

tests/                  C++ unit tests (Google Test, organised by subsystem)
bench/                  Benchmark suite and tracking
  MACBENCH.md           macOS benchmarking procedure
  WINBENCH.md           Windows benchmarking procedure
  bench_track.sh        Benchmark tracking script (record, compare, list)
  cpp/                  Google Benchmark source files

extensions/             Optional extension module (Tycho_Extensions.cpp/.h)
examples/               Example programs
  cpp_examples/         C++ example programs
  python_examples/      Python example scripts (34 examples)
docs/                   Documentation source tree
  source/               Public Sphinx site source (Markdown + RST)
  dev/                  Internal engineering notes (raw markdown, not rendered)
    notes/              EnzymeAD work, build perf, design rationales
    analysis/           Performance analyses
    plans/              Engineering work plans
  superpowers/specs/    Brainstorm specs (gitignored, local-only)
doc-legacy/             Archived asset_asrl carryover (frozen, not rendered)
notices/                Third-party license notices — DO NOT modify or delete
```

## Key Concepts

- **VectorFunction** — the core DSL for defining dynamics, constraints, and objectives.
  Everything in the problem definition layer is expressed as a VectorFunction.
  This is the central abstraction of the library; treat it with care.
- **Phase** — the core optimal control object. Multiple phases can be linked together
  for multi-phase trajectory problems.
- **IpmSolver** — the interior-point nonlinear optimizer, supplied by hven
  (`dep/hven`) and reached through `tycho::solvers::IpmSolver`. The second engine
  is `SqpSolver`, reached through `tycho::solvers::SqpSolver`.
- **Collocation** — the transcription method used to convert continuous optimal control
  problems into finite-dimensional NLPs.
- **Astrodynamics** — the primary application domain, though the library is general.

## Technical Details

- **VectorFunction implementation:** `docs/dev/notes/VectorFunction.md`
- **Python bindings (nanobind):** `docs/dev/notes/Bindings.md`

## Build System

This is a CMake + nanobind project. The output is a nanobind shared library
(`_tychopy.cpython-<ver>-<platform>.so`) plus the pure-Python `tychopy/` package, both
installed directly into the active Python environment's site-packages by the build step.

**Always use the `tycho` conda environment** for all Python and build operations.
Activate it before configuring — CMake auto-detects Python from `$PATH`:

```bash
conda activate tycho
```

Each platform has a corresponding CMake preset in `CMakePresets.json`. **Always use the
preset for your platform** — do not configure manually.

| Platform         | Configure preset            | Build parallelism |
| ---------------- | --------------------------- | ----------------- |
| macOS (Apple Si) | `macos-llvm-release`        | `-j6`             |
| Linux / WSL2     | `linux-clang-conda`         | `-j6`             |
| Windows x64      | `x64-Clang-Release`         | `-j6`             |

**Linux preset choice:** `linux-clang-conda` uses the conda-forge clang
toolchain installed into the `tycho` env (`clangxx_linux-64` +
`libstdcxx-devel_linux-64` + `sysroot_linux-64`); the resulting `.so`
links against conda's libstdc++ so it is guaranteed import-compatible
with the conda env on any distro. This is the recommended default and is
required for `pip wheel .` on bleeding-edge distros (Fedora 44+, anywhere
the system GCC/libstdc++ is newer than what conda-forge ships). The
legacy `linux-clang-release` preset (system `/usr/bin/clang++`) remains
available — use it when (a) you specifically need system libstdc++
features, (b) you are building with `ENABLE_ENZYME_AD=ON` and your
Enzyme plugin was built against a specific system-clang version, or
(c) conda-forge's clang is too old for some feature you need. On older
distros where the system libstdc++ is already ≤ conda's, both presets
produce equivalent wheels.

**Note:** The `-j` values above are upper bounds — use lower values on
RAM-constrained systems. The `heavy_compile` ninja job pool auto-throttles
heavy TUs (1 slot per 10 GB RAM), so higher `-j` values are safe: light TUs
fill extra slots while heavy TUs are limited. The pool
depth is 6 on 64 GB, 3 on 32 GB and 1 on 16 GB; on 16 GB, use `-j4`.

**Build memory and ninja job pools:** Many binding, test, benchmark, and example
TUs consume 3-8 GB RAM each due to heavy template instantiation. A ninja job
pool named `heavy_compile` limits concurrent compilation of these TUs so they
cannot OOM the system. The pool depth is **auto-detected** from system RAM
(1 slot per 10 GB, minimum 1) and can be overridden:

```bash
cmake --preset <preset> -DTYCHO_HEAVY_COMPILE_JOBS=3   # e.g. for a 36 GB machine
```

Light TUs (~200 MB - 1 GB) run at the full `-j` level. This means you can
safely use higher `-j` values — ninja automatically throttles the heavy TUs
while keeping light TUs parallel.

```bash
cd build && ninja -j6 all      # safe — pool limits heavy TUs automatically
                               # use -j6 on 32 GB and more, -j4 on 16 GB
```

The `dep/` submodules (eigen, fmt, nanobind, pocketfft, hven) must be
initialised before the first build. `hven` has nested submodules of its own, so
the initialisation must be recursive:

```bash
git submodule update --init --recursive
```

A fresh clone can do the same with `git clone --recursive`. The `ninja
tycho-git-submodule-update` target runs the recursive update for an existing
checkout. To build against an hven working copy somewhere else, configure with
`-DTYCHO_HVEN_DIR=/path/to/hven`.

**Python environment — conda env named `tycho`:**
```bash
conda create -n tycho python=3.13
conda activate tycho
pip install numpy scipy matplotlib spiceypy

# Linux only: install the conda-forge clang toolchain. Used by the
# linux-clang-conda preset and required for pip wheel . on bleeding-edge
# distros (anywhere system libstdc++ is newer than conda-forge ships).
conda install -c conda-forge \
  clangxx_linux-64 clang_linux-64 \
  libstdcxx-devel_linux-64 sysroot_linux-64
```

**Local wheel builds** (`pip wheel .`) drive CMake via scikit-build-core
and build the `_tychopy` extension `.so`; the committed nanobind stub
snapshot under `tychopy/_stubs/` is shipped via `install(FILES …)` —
stubs are *not* regenerated by the wheel build. The runtime `.so` must
still be import-compatible with the libstdc++ that originally produced
the snapshot, which is guaranteed when the `tycho` conda env is active
and the conda clang toolchain (above) is installed: scikit-build-core
picks up `CC`/`CXX` from the activated env and links against conda's
libstdc++. The wheel build does *not* go through `CMakePresets.json`
(scikit-build-core ignores presets), so toolchain selection is by env
var, not preset name. To regenerate stubs after a binding source
change, run `cmake --build build --target tychopy_stubs_snapshot` from
a conda-toolchain build directory and commit the diff.

### macOS (Apple Silicon)

**System tools:** `brew install llvm ninja ccache jq`

**Sparse solver:** Apple Accelerate (ships with macOS, detected automatically).

**First-time build:**
```bash
mkdir build && conda activate tycho
cmake --preset macos-llvm-release
cd build && ninja -j6 all
```

### Linux / WSL2 (Ubuntu)

**System tools:** `sudo apt install clang llvm llvm-dev libomp-dev lld ninja-build ccache`

**Sparse solver — Intel MKL (via oneAPI):**
```bash
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update && sudo apt install intel-oneapi-mkl-devel
source /opt/intel/oneapi/setvars.sh   # add to ~/.bashrc
```

**First-time build:**
```bash
mkdir build && conda activate tycho
cmake --preset linux-clang-conda      # recommended; uses conda toolchain
cd build && ninja -j6 all
```

To build with the system clang instead (e.g. for Enzyme), use
`linux-clang-release` — see the "Linux preset choice" note above.

### Windows x64

Uses LLVM/Clang with clang-cl frontend. Preset: `x64-Clang-Release`.
See `CMakePresets.json` for compiler paths. Sparse solver: Intel MKL.

### Subsequent builds (all platforms)

```bash
cd build && ninja -j<N> all    # N = 6 on all platforms (4 on RAM-constrained 16 GB)
```

### ccache and the precompiled header

The build auto-detects ccache. `-Xclang -fno-pch-timestamp` (clang only) is a
**ccache requirement**, not a tuning knob: ccache's manual is explicit that
using ccache with a clang-produced PCH requires compiling that PCH with this
flag (clang otherwise embeds a build timestamp in the PCH, which defeats
ccache's ability to reuse it across builds at all). The PCH targets pass it
for exactly that reason. That requirement only pays off with this user-level
`~/.config/ccache/ccache.conf`:

```ini
max_size = 40G                          # one full build writes several GiB;
                                        # the 5G default thrashes
sloppiness = pch_defines,time_macros    # allow caching PCH-consuming compiles
```

`sloppiness = pch_defines,time_macros` is what makes PCH-consuming compiles
cacheable at all — without it, ccache refuses them outright (they were ~94%
of this tree's uncacheable calls). Do **not** add `pch_external_checksum`:
it does not make ccache hash the PCH's content (hashing the PCH is already
ccache's default behavior) — it tells ccache to hash a `<pch>.sum` sidecar
file *instead of* the PCH itself, whenever one exists, purely as a
performance workaround for very large precompiled headers. Nothing in this
build emits a `.sum` file, so the setting is inert here, and it plays no
role in gating PCH-consuming compiles — `sloppiness` alone does that. (An
earlier revision of this doc recommended `pch_external_checksum` under a
misreading of the manual; the config above is the correction.)

See hven's `docs/build.md` (`dep/hven/docs/build.md`) for the fuller
treatment of this project's own PCH — same ccache settings, same
`-fno-pch-timestamp` requirement, plus the byte-identity discipline that
governs which translation units are allowed to use it.

### Enzyme AD (experimental)

`EnzymeAD` is an opt-in derivative mode for `VectorFunction`, gated by the
CMake option `ENABLE_ENZYME_AD` (default `OFF`). Enabling it requires:

1. A Clang installation matching the LLVM major version that Enzyme was built
   against.
2. The Enzyme Clang plugin available at a path discoverable via
   `CMAKE_PREFIX_PATH` (Enzyme ships an `EnzymeConfig.cmake`).

Default-`OFF` builds, the precompiled header, the Python bindings, and all
existing examples/tests are unaffected by this option.

**Override invocation (current dev machine — Linux):**

```bash
cmake --preset linux-clang-release \
  -DCMAKE_CXX_COMPILER=$HOME/Software/llvm-project/install/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$HOME/Software/Enzyme/install \
  -DENABLE_ENZYME_AD=ON \
  -DBUILD_CPP_TESTS=ON
# Add -DBUILD_CPP_BENCHMARKS=ON for benchmarks.
cd build && ninja -j6 tycho_enzyme_tests
ctest --test-dir tests/cpp/enzyme --output-on-failure
```

**Mode constraints (Phase 1):**

- `<EnzymeAD, FDiffFwd>` is the supported mixed pairing (Enzyme Jacobian + finite-difference Hessian).

**Mode constraints (Phase 2):**

- `<EnzymeAD, EnzymeAD>` is supported. The Hessian path uses Enzyme
  Forward-over-Reverse (`__enzyme_fwddiff(__enzyme_autodiff(...))`).
  FoR was selected over an early FoF prototype (4–9× faster on
  Hessian micro-cases); FoF is no longer cmake-selectable — see the
  Phase 7/7+ archive block below for revival conditions.

**Batched forward-mode Jacobian (Phase 3):**

The EnzymeAD Jacobian path uses `__enzyme_fwddiff` with `enzyme_width=W`
to propagate `W` tangent vectors per call (`enzyme_dupv` with a byte
stride for the shadow buffers, SoA-by-lane layout via column-major
`Eigen::Matrix<double, IR, W>`).  `TYCHO_ENZYME_BATCH_WIDTH` selects
`W` at configure time:

- `W=1` (Phase 1 fallback) — one tangent per call.
- `W=4` (default) — wins on every test case; Brach 1.17×, CR3BP 16×,
  MEE 1.97× faster than scalar.
- `W=8` — best for IR ≥ 8 workloads (MEE: **60× faster than the FDiff reference**);
  silently falls back to `W=1` tail loop when IR < 8.

The Hessian path is unaffected (it still uses scalar `__enzyme_fwddiff`
calls for the FoR outer pass; the inner pass is a separate `__enzyme_autodiff`
that batching does not apply to).  Hessian wins on CR3BP/MEE come from the
nested-AD strategy, not from `enzyme_width`.

**Non-templated `compute_impl` (Phase 4):**

When paired with `<EnzymeAD, EnzymeAD>` (or `<EnzymeAD, FDiffFwd>`), a
user dynamics struct may declare `compute_impl` with concrete-typed Eigen
`Map` arguments instead of the templated `<class InType, class OutType>`
form. The signature must match what the EnzymeAD wrapper passes:

```cpp
inline void compute_impl(
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 1>> x,
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>> fx) const {
    // ordinary double-typed arithmetic only
}
```

The user's body then uses ordinary `double` arithmetic — no need for the
dual-number-friendly templated form that templated derivative modes require.

Constraints:
- A non-templated `compute_impl` is supported only under the `<EnzymeAD, EnzymeAD>`
  pairing. FD modes (`FDiffFwd`, `FDiffCentArray`) require the templated form because
  their `compute_jacobian_impl` calls `compute()` with an `Eigen::Array`-typed Scalar
  for SuperScalar dispatch, which a concrete-`double` signature cannot accept.
- A non-templated `compute_impl` cannot be marked
  `Vectorizable<Derived>=true`. SuperScalar dispatch's `VectorImpl()`
  path requires templated `compute_impl`; this is a fundamental dispatch
  constraint, not Enzyme-specific.
- The non-templated form supports only the EnzymeAD-routed methods
  (`compute_jacobian`, `compute_jacobian_adjointgradient_adjointhessian`).
  Calling `.compute()` directly on a non-templated VF is a separate
  signature mismatch — use the templated form if `.compute()` is needed.

**Vectorizable VFs with EnzymeAD (Phase 5a + 5b):**

A VectorFunction with `static constexpr bool is_vectorizable = true;` may
be paired with `EnzymeAD`.  When invoked with `Eigen::Array<double, W, 1>`
SuperScalar Scalar:

- **Jacobian (Phase 5b — direct SIMD):** the templated `compute_impl`
  body is differentiated by Enzyme directly under the SuperScalar
  arithmetic.  One `__enzyme_fwddiff` call per input dim produces W
  per-lane tangents simultaneously via SIMD ops.  Per-lane speedup
  ~1.78× on Brach (small body, scalar arithmetic) and ~1.58× on CR3BP
  (`sqrt`-only, vectorises via `vsqrtpd`).
- **Hessian (Phase 6 — direct SIMD FoR, opt-out per VF):** the outer
  `__enzyme_fwddiff` over `enzyme_for_outer_wrapper_simd` propagates W
  lane-local Hessian columns per call; the inner `__enzyme_autodiff`
  runs reverse mode on SuperScalar arithmetic.  Gated at configure time
  by `TYCHO_ENZYME_SIMD_HESSIAN` (default ON); `OFF` falls back to the
  Phase 5a scalarize-per-lane Hessian.  A per-VF opt-out is available
  by inheriting from `tycho::vf::EnzymeSimdHessianUnsupported` (see
  `enzyme_simd_hessian_supported_v` for the predicate); use it for VFs
  whose body trips Enzyme's SS reverse-mode IR analysis (composite
  trig+sqrt+division — currently MEE-class bodies).
- **Hessian (Phase 7 / 7+ — FoF strategy, archived research path):**
  Forward-over-Forward direct-SIMD Hessian (with combined J+H output and
  doubly-batched variant) is **retained as a working but un-tested,
  un-benched reference** in `dense_enzyme.h` and is **no longer
  cmake-selectable** — CMakeLists.txt unconditionally defines
  `TYCHO_ENZYME_HESSIAN_STRATEGY_ForwardOverReverse` and never defines
  the FoF strategy macro; there is no cache variable or `-D` flag a user
  can pass to switch.  Bench results
  at the time of archival (BW=4): FoR-SIMD wins ~2× on Brach (1038 vs
  2102 ns) and ~5× on CR3BP (291 vs 1545 ns).  *(Both FoR-SIMD and
  FoF-SIMD lose to Phase 5a on Brach — see the rule-of-thumb section
  below for the regression context.)*  FoF's only qualitative
  advantage was on MEE-class composites (cos/sin/sqrt/division) where
  FoR-SIMD's inner reverse pass fails Enzyme TypeAnalysis — but no
  real IpmSolver workload has surfaced that case.  Doubly-batched variant
  proves nested `__enzyme_fwddiff(enzyme_width)` composition works but
  yields only a ~5% speedup over singly-batched (per-call overhead is
  not the dominant cost; body work dominates).  See the heavy archive
  docstring at the top of the FoF block in `dense_enzyme.h` for
  revival conditions.

**Trig-bearing bodies under Phase 5b (Eigen 5 + opt-in `tycho::math`):**

Eigen 5 ships vectorised `pcos<Packet4d>` / `psin<Packet4d>` (and
friends), but the lowered IR uses x86 round intrinsics + packed bitwise
sign-bit tricks that Enzyme cannot currently differentiate (upstream
issues [#689](https://github.com/EnzymeAD/Enzyme/issues/689),
[#2679](https://github.com/EnzymeAD/Enzyme/issues/2679),
[#2794](https://github.com/EnzymeAD/Enzyme/issues/2794)).  To use
Phase 5b SIMD primal evaluation on a VF that calls `sin`/`cos` under
EnzymeAD, route those calls through the wrapper API:

```cpp
#include <tycho/math.h>

template <class InType, class OutType>
inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
    using tycho::math::cos;   // ADL hits double (-> std::cos) and
    using tycho::math::sin;   // Eigen::Array<double,W,1> (-> per-lane libm).
    // ...
}
```

The SuperScalar overloads (`Eigen::Array<double, W, 1>` for W ∈ {2, 4, 8})
manually unroll into `W` scalar `std::cos(double)` / `std::sin(double)`
calls.  Each lowers to `@llvm.cos.f64` / `@llvm.sin.f64`, which Enzyme's
built-in handler differentiates cleanly under any `enzyme_width`.  Phase
3 batched tangents and Phase 5b SIMD primal compose naturally — the
surrounding arithmetic in `compute_impl` still vectorises across the W
lanes; only the trig itself is per-lane scalar.

Code paths that are NOT differentiated by Enzyme should keep using Eigen
directly — the analytic-integration path (e.g.
`include/tycho/detail/astro/mee_dynamics.h`) benefits from Eigen 5 SIMD
trig (`pcos<Packet4d>`) without going through this layer.

```cpp
struct MyVF : tycho::vf::VectorFunction<MyVF, IR, OR, EnzymeAD, ...> {
    static constexpr bool is_vectorizable = true;   // no other flags needed
    // ...
};
```

**Rule of thumb (post Eigen 5 + Phase 6):**

Bench numbers below: 2026-04-28, BW=4, AVX2; reproducible via
`bench/cpp/bench_enzyme.cpp` + `bench/bench_track.sh`.

- **Arithmetic / `sqrt`-only VFs, IR ≥ 6** (e.g. CR3BP-class): leave
  `is_vectorizable = true`.  Gets full Phase 3 + 5b Jacobian SIMD AND
  Phase 6 Hessian SIMD.  Hessian wins ~12× on CR3BP (291 ns Phase 6 vs
  3672 ns Phase 5a per SuperScalar call) — the per-call Enzyme overhead
  is amortised across 4 lanes via the SIMD reverse pass.
- **Tiny trig-bearing VFs, IR ≤ 5** (e.g. Brach-class): `is_vectorizable
  = true`; route trig through `tycho::math::cos/sin`.  Phase 5b Jacobian
  wins per-lane; **Phase 6 Hessian regresses** vs Phase 5a (~12× slower
  on Brach: 1038 ns vs 87 ns) because the SS reverse-mode tape overhead
  dwarfs the body cost.  Acceptable — IpmSolver vectorizable workloads run
  CR3BP/MEE-class bodies, not toy Brach.
- **Composite trig+sqrt+division VFs** (e.g. MEE-class):
  `is_vectorizable = true` AND inherit from
  `tycho::vf::EnzymeSimdHessianUnsupported`.  Phase 5b handles the
  Jacobian; Phase 6 SIMD Hessian falls back to Phase 5a (the marker
  forces it).  An archived FoF SIMD path exists in
  `dense_enzyme.h` and could in principle handle MEE-class Hessians at
  SIMD; not currently tested or benched, see the FoF archive block in
  the header for revival.
- **Trig-bearing VFs evaluated one trajectory at a time:** either
  approach works; `tycho::math::*` with `is_vectorizable = true` is
  consistent across single- and multi-trajectory call sites.

A Vectorizable VF invoked with plain `double` Scalar still goes through
the scalar Jacobian path (Phase 1 / Phase 3 batched), unchanged — the
double-Scalar `tycho::math::cos/sin` overloads forward to `std::cos` /
`std::sin` directly.

Phase 3 (enzyme_width batched tangents) and Phase 5b (SIMD primal) are
orthogonal axes.  In current bench numbers the two don't compose
materially — per-call Enzyme overhead is small once cached, so reducing
call count via Phase 3 doesn't help when Phase 5b is already SIMD-
saturated.

For the design rationale, see
`docs/superpowers/specs/2026-04-25-claude-enzyme-ad-support-design.md`.

**Upstream canary — when can we drop the scalar-libm wrapper?**

The two upstream gaps that forced the per-lane scalar libm design are
tracked by a pair of compile-time canaries under
`scripts/upstream_canary/`:

  * Test A — `Eigen::Array<>::cos()` differentiable by Enzyme at
    `enzyme_width > 1`. If this passes, drop `simd_math.h`'s manual
    unrolling and call `x.cos() / x.sin()` directly.
  * Test B — Enzyme custom-registered derivative composes with
    `enzyme_width > 1`. If this passes, an alternative architecture
    (custom derivative + SIMD packet trig + Phase 3 batching) becomes
    viable.

Run before bumping the Enzyme submodule, the Eigen submodule, or system
clang/LLVM:

```bash
scripts/upstream_canary/check.sh
```

Exit 0 = status quo (both still fail). Non-zero = upstream changed,
revisit `simd_math.h` and the rule-of-thumb above.

| Last run | Toolchain | Result |
|---|---|---|
| 2026-04-27 | clang 21.1.8 / Enzyme tip (`cecf3492`) / Eigen 5.0.1 | both fail (status quo) |
| 2026-04-30 | clang 21.1.8 / Enzyme plugin (`ClangEnzyme-21.so` mtime 2026-04-27) / Eigen 5.0.1 | both fail (status quo) |

### Key CMake variables

| Variable                      | Purpose                                                                                      |
| ----------------------------- | -------------------------------------------------------------------------------------------- |
| `Python_EXECUTABLE`           | Path to Python interpreter to build against                                                  |
| `PYTHON_LOCAL_INSTALL_DIR`    | Site-packages directory to install into; defaults to `python -m site --user-site` if not set |
| `TYCHO_FP_MODE`               | Floating-point mode of tycho and hven: `STRICT` or `SAFER_FAST` (default `SAFER_FAST`)      |
| `TYCHO_SIMD_ARCH`             | Processor level of tycho and hven: `native` (default, this machine), an `-march` value such as `x86-64-v3` (AVX2), or an Apple `-mcpu` value such as `apple-m1`. A module for other machines needs a fixed level. |
| `BUILD_SPHINX_DOCS`           | `ON` to also build documentation (requires Doxygen and the packages in `docs/requirements-docs.txt`) |
| `BUILD_CPP_EXAMPLES`          | `ON` to build C++ example programs under `examples/cpp_examples/` (default OFF)              |
| `BUILD_CPP_TESTS`             | `ON` to build C++ unit tests via Google Test (fetched via FetchContent)                       |
| `BUILD_CPP_BENCHMARKS`        | `ON` to build C++ benchmarks via Google Benchmark (fetched via FetchContent)                  |
| `BUILD_CPP_BENCHMARKS_LEGACY` | `ON` to build legacy hand-rolled benchmark executables                                        |
| `TYCHO_HEAVY_COMPILE_JOBS`    | Max concurrent heavy TU compiles; auto-detected (1 per 10 GB RAM). Override for your system.  |
| `ENABLE_IPOPT`                | `ON` to link an installed Ipopt (pkg-config discovery) and enable the alternative NLP solver backend (default OFF) |

## Code Style

All source code is formatted by automated tools. **Always run the formatter before
committing.** Do not introduce new external dependencies without discussion.
Prefer modifying existing files over creating new ones unless the feature is
clearly self-contained.

### Naming Conventions

- Types and classes: `PascalCase` (e.g., `DenseFunction`, `ODEPhase`)
- Member functions: `snake_case` (e.g., `set_io_rows()`, `add_equal_con()`)
- Member variables: `snake_case_` with trailing underscore (e.g., `num_defects_`)
- Free functions: `snake_case`
- Compile-time constants: `kPascalCase` (e.g., `kRKWeightTol`, `kStumpffTaylorEps`)
- Macros: `TYCHO_UPPER_SNAKE` (e.g., `TYCHO_ALWAYS_INLINE`, `TYCHO_NOINLINE`)

**Python API:** All method and property names exposed via nanobind use `snake_case`,
matching the C++ member function names (e.g., `phase.add_boundary_value()`,
`ocp.return_traj()`). Grandfathered exceptions: `"adjointgradient"`, `"adjointhessian"`,
`"computeall"`.

Do **not** bulk find-and-replace remaining `asset_asrl` or `ASSET` identifiers without
explicit instruction — residual uses may be load-bearing (CMake targets, internal type
names) and require coordinated changes.

### Error Handling and Boundary Validation

- **Python boundary (T5):** every nanobind `_bind` definition that reaches
  an unchecked `operator[]`/indexing path must validate sizes, bounds, and
  dtypes at the boundary. Eigen's own asserts are compiled out under
  `NDEBUG` (the Release default) and must never be the only guard.
- **Errors (T6):** library code (`src/`, `include/tycho/`) never calls
  `exit()`; never prints a diagnostic it doesn't also fold into the thrown
  exception's message (`throw std::invalid_argument(fmt::format(...))`);
  never constructs an exception without throwing it. nanobind translates
  `std::invalid_argument` → `ValueError` and `std::runtime_error` →
  `RuntimeError`.

### C++ — clang-format (LLVM style)

Config: `.clang-format` at the repo root (LLVM base, 4-space indent, 100-column limit).
The CMake `clang-format` target applies it to `src/`, `extensions/`, and `include/tycho/detail/`.

```bash
cd build && ninja clang-format
```

Do **not** add or modify `.clang-format` files inside `src/` — the root config is
authoritative. Do not reformat `dep/` vendored dependencies.

### Python — ruff (Black-compatible format + isort)

Config: `pyproject.toml` at the repo root.

```bash
conda run -n tycho ruff format .
conda run -n tycho ruff check --select I --fix .
```

Line length: 88 (Black default). `dep/` and `build/` are excluded automatically.

### Commit Conventions

Use descriptive commit messages with these prefixes:

| Prefix | Use for |
| ------ | ------- |
| `feat:` | New features or capabilities |
| `fix:` | Bug fixes |
| `refactor:` | Code restructuring without behavior change |
| `docs:` | Documentation-only changes |
| `chore:` | Build system, CI, dependency, or tooling changes |
| `build:` | Changes to the CMake build, presets, or scikit-build |
| `ci:` | Changes to GitHub Actions workflows |
| `test:` | New or updated tests |

## License and Notices

The project is licensed under **Apache 2.0**. The `notices/` directory contains
copyright and license notices for all bundled third-party libraries.

**Never delete or modify files in `notices/`.** If a new dependency is added, its
license notice must be added to `notices/` as well. Preserve copyright headers in
original source files.

Key obligations:
- **Eigen** (MPL-2.0) — any Eigen *source files* directly modified must remain MPL-2.0
- **Intel MKL** (Intel Simplified Software License) — redistribution has specific terms;
  flag any changes touching MKL integration for manual review
- **Nanobind** (BSD), **fmt** (MIT) — all permissive, just preserve notices
- **boost-threads** (Boost Software License 1.0), **rubber_types** (MIT), **kepler propagator** (MIT),
  **lambert** (MIT), **ctpl** (Apache 2.0) — all permissive; see `notices/` for full list

## Things to Flag for Human Review

Changes in the following areas require explicit human review before merging:

- **IpmSolver internals** — algorithmic changes can silently degrade convergence
- **Intel MKL / Apple Accelerate integration** — redistribution terms and initialization are sensitive
- **Public API changes** — any Python-facing rename or removal breaks downstream user code
- **New third-party dependencies** — must add license notice to `notices/` and get approval
- **PyPI / packaging** — changes to `pyproject.toml` or wheel metadata

## Testing

### C++ unit tests (Google Test)

```bash
cmake --preset <preset> -DBUILD_CPP_TESTS=ON   # one-time reconfigure
cd build && ninja -j<N> tycho_tests tycho_tests_light
ctest --output-on-failure
```

### Fast iteration: isolated correctness probes

Touching a widely-included header (`function_domains.h`, `common_functions.h`,
`dense_function_base.h`, …) invalidates dozens of unity TUs (8-12 GB each, all
pulling `tycho.h`), so `ninja tycho_tests` takes 20-40 min. To verify a
**correctness property of a VectorFunction expression** (Jacobian/Hessian vs
finite differences, domain behavior, an operator's math) while iterating, don't
pay for that — the VF library is header-only templates, so a standalone
single-TU probe compiles in **~4 seconds**:

```bash
conda activate tycho
$CXX -std=c++20 -O2 -I include -I dep/eigen -I dep/fmt/include probe.cpp -o probe
```

Inside `probe.cpp`: `#include <tycho/vector_functions.h>`, build the expression,
compute the analytic Jacobian/Hessian, and compare to a central-difference FD
reference. A/B the same probe against a patched vs unpatched header for instant
red/green.

- **Compile without `-DNDEBUG`** so Eigen's runtime asserts fire — this catches
  index/OOB bugs (e.g. `middleCols(-1, …)`) that are **silent in the project's
  Release/NDEBUG build**.
- This is for **fast iteration and diagnosis, not a replacement for the gate**:
  link/ODR/binding/integration issues and build-flag-gated paths (Enzyme,
  SuperScalar) still need the real build. Always run the full `ninja all` +
  `ctest` before committing a change to a core header.
- A probe that includes the `tycho/tycho.h` umbrella must also pass
  `-DEIGEN_INITIALIZE_MATRICES_BY_ZERO` on the command line — `tycho.h` has a
  `#error` guard enforcing it. Probes that only include `tycho/vector_functions.h`
  (the common case above) are unaffected.

### Python examples (integration tests)

The 34 Python example scripts under `examples/python_examples/` serve as the **integration
test suite** and acceptance gate for all changes merged into `main`.

```bash
conda run -n tycho bash -c "MPLBACKEND=Agg python scripts/run_examples.py"
```

Options: `--timeout SECONDS`, `--filter SUBSTRING`.

Required packages for all 34 examples to run (none skipped):
```bash
conda run -n tycho pip install numpy scipy matplotlib seaborn spiceypy
conda install -n tycho -c conda-forge basemap
```

### C++ brachistochrone example

C++ examples are not built by default (`BUILD_CPP_EXAMPLES=OFF`). To build and run:

```bash
cmake --preset <preset> -DBUILD_CPP_EXAMPLES=ON
cd build && ninja -j<N> brachistochrone_cpp
./examples/cpp_examples/static/brachistochrone/brachistochrone_cpp
# Builder-API variant (equivalent convergence check):
# ninja -j<N> brachistochrone_builder
# ./examples/cpp_examples/builder/brachistochrone/brachistochrone_builder
```

Expected: "Brachistochrone: optimal solution found", objective ≈ 1.8013 s.

### Pre-Merge Verification Sequence

Run all four steps in order before opening or merging any PR into `main`:

1. **C++ unit tests** — first run `scripts/check_hven_detail.sh` (must exit 0) as a quick check; then `ctest --output-on-failure` — all must pass; also record the skipped count and investigate any change from the previous run (an environment-dependent `GTEST_SKIP()` can silently void a slice of the suite while ctest still prints green). `tests/cpp/solvers/ipopt/` is a separate, developer-opt-in test executable gated on `-DENABLE_IPOPT=ON` (see `ENABLE_IPOPT` above) — it is not built or run by the default `ctest` invocation and does not count toward the skipped total above.
2. **Python examples** — `conda run -n tycho bash -c "MPLBACKEND=Agg python scripts/run_examples.py"` — all 34 must pass
3. **C++ brachistochrone** — `cmake --preset <preset> -DBUILD_CPP_EXAMPLES=ON && cd build && ninja -j<N> brachistochrone_cpp && ./examples/cpp_examples/static/brachistochrone/brachistochrone_cpp` — must print "Brachistochrone: optimal solution found", obj ≈ 1.8013 s
4. **Benchmarks** — `bench/bench_track.sh compare` — justify any regressions in the PR description

The solver engine's own build-and-test verification is hven's, run by hven's
CI on its own three-OS matrix; tycho's sequence no longer repeats it.

### Merge policy

**All C++ unit tests must pass, all 34 Python examples must pass, the C++
brachistochrone example must converge, and benchmarks must show no unexplained
regressions before any pull request can be merged into `main`.** Fix broken examples or justify benchmark
regressions in the same PR.

## Benchmarking

```bash
cmake --preset <preset> -DBUILD_CPP_BENCHMARKS=ON   # one-time reconfigure
cd build && ninja -j6 bench_all                      # heavy_compile pool auto-limits concurrent heavy TUs
./bench/cpp/bench_all

bench/bench_track.sh baseline   # record baseline
bench/bench_track.sh record     # record after changes
bench/bench_track.sh compare    # compare HEAD vs baseline
```

See `bench/MACBENCH.md` (macOS) or `bench/WINBENCH.md` (Windows) for the full procedure.
