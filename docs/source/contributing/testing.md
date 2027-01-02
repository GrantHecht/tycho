# Testing

Tycho's automated checks span both the Python API and the C++ core. Run
the layers relevant to your change before opening a PR; the table below
maps each one to its tool and scope.

| Layer              | Tool                      | Scope                                                |
| ------------------ | ------------------------- | ---------------------------------------------------- |
| Python unit tests  | `pytest`                  | Python-API + bindings regression (`tychopy/test/`)   |
| Python examples    | `scripts/run_examples.py` | 35 example scripts (incl. `MeshRefinement/` subdir)  |
| C++ unit tests     | Google Test + CTest       | Subsystem-level correctness (`tests/cpp/`)           |
| C++ benchmarks     | `bench/bench_track.sh`    | Performance regressions on the core solve paths      |

## Python unit tests (pytest)

The `pytest` suite under `tychopy/test/` exercises the Python API and the
nanobind bindings against a built `_tychopy`. Tests are organised by
subsystem — `test_VectorFunctions/`, `test_OptimalControl/`,
`test_Astro/`, `test_AdaptiveMesh/`, `test_AutoScaling/`,
`test_Bindings/`, `test_FullProblems/`, and `test_Solvers/`.

`pytest` is not part of the default environment, so install it first (the
other test dependencies — numpy, scipy, matplotlib, spiceypy — already
ship with the standard `tycho` env):

```bash
conda run -n tycho pip install pytest
```

The full set is also codified as the `[test]` optional-dependency group in
`pyproject.toml` — that is what CI installs against the built wheel. Avoid
`pip install ".[test]"` in a source checkout, though: it would recompile
`_tychopy` from scratch. Install the dependencies directly instead.

Then run the suite from the repo root (the `tycho` env must already have a
built/installed `_tychopy`):

```bash
conda run -n tycho python -m pytest tychopy/test
```

Useful invocations:

- `python -m pytest tychopy/test/test_Bindings` — run a single subsystem.
- `python -m pytest -k Reentry` — run only tests matching an expression.
- `python -m pytest -q` — quieter, dot-style output.

### Testing a wheel

To test a wheel as its users install it, take a new environment, for example with
[uv](https://docs.astral.sh/uv/). Take the tests of the commit that the wheel was
built from, and run them from a copy outside the source checkout, because Python
would otherwise import `tychopy` from there. On Linux and macOS:

```bash
uv venv --python 3.13 ../wheel-test/venv
uv pip install --python ../wheel-test/venv "$(ls dist/tycho_oc-*.whl)[test]"
cp -R tychopy/test ../wheel-test/suite
export TYCHO_REPO_ROOT=$PWD
cd ../wheel-test
venv/bin/python $TYCHO_REPO_ROOT/scripts/check_installed_wheel.py
venv/bin/python -m pytest --import-mode=importlib suite
```

`scripts/check_installed_wheel.py` checks that the wheel loads the libraries it
should. `.github/workflows/wheels.yml` runs the same tests on all platforms.

## Python examples (integration suite)

The 35 example scripts enumerated by `scripts/run_examples.py` (under
`examples/python_examples/`, including the `MeshRefinement/` subdirectory)
double as Tycho's integration test suite. Each script is run by that
runner, which captures stdout / stderr and treats a non-zero exit code as
a failure; a solve that does not end optimal or acceptable is a failure
too.

```bash
conda run -n tycho bash -c "MPLBACKEND=Agg python scripts/run_examples.py"
```

Useful flags:

- `--timeout SECONDS` — per-script timeout (default is generous).
- `--filter SUBSTRING` — only run scripts whose path contains the
  substring. Useful when iterating on a single example.

The full example matrix requires a few extra optional dependencies:

```bash
conda run -n tycho pip install seaborn
conda install -n tycho -c conda-forge basemap
```

## C++ unit tests (Google Test)

C++ tests are opt-in via `BUILD_CPP_TESTS=ON`. Google Test is fetched
automatically via CMake `FetchContent`.

```bash
cmake --preset <preset> -DBUILD_CPP_TESTS=ON
cd build && ninja -j6 tycho_tests tycho_tests_light
ctest --output-on-failure
```

`tycho_tests_light` holds the utility and leaf-header tests; `tycho_tests`
holds the heavier VectorFunction, optimal-control, integrator, astrodynamics,
and solver tests. CTest runs both.

## C++ benchmarks

Performance regressions are caught by `bench/bench_track.sh`, which wraps
Google Benchmark.

```bash
cmake --preset <preset> -DBUILD_CPP_BENCHMARKS=ON
cd build && ninja -j6 bench_all

bench/bench_track.sh baseline
bench/bench_track.sh record
bench/bench_track.sh compare
```

`baseline` records the numbers to compare with, once. `record` records the current
ones, and `compare` shows the difference.

Hardware-specific guidance for reproducible runs lives in
`bench/MACBENCH.md` (macOS) and `bench/WINBENCH.md` (Windows).
