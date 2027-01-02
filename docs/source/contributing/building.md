# Building from Source

To use Tycho, you do not have to build it:
{doc}`install the compiled package </getting_started/install>`. Build it from source
to change Tycho itself, for a system without a compiled package, or for an option
that the package leaves out, such as the Ipopt solver. The first build takes between
half an hour and two hours, depending on the machine.

Tycho is a CMake + nanobind project. A successful build produces:

- `_tychopy.cpython-<ver>-<platform>.so` — the C++ extension
- `tychopy/` — a pure-Python package that wraps it
- Optionally: HTML documentation, C++ examples, C++ tests, benchmarks

Both `_tychopy.so` and the `tychopy/` package are copied by the build step
into your Python user site-packages directory (the environment's site-packages
on Windows), so you can `import tychopy` immediately after building.

## Prerequisites

Tycho assumes a [conda](https://docs.conda.io/) environment named
`tycho`. The build picks up the active Python interpreter from `$PATH`,
so the env must be active before you configure.

```bash
conda create -n tycho python=3.13
conda activate tycho
pip install numpy scipy matplotlib spiceypy seaborn
```

For all 35 Python example scripts to run (some need extra packages):

```bash
conda install -n tycho -c conda-forge basemap
```

## Source checkout

Tycho vendors five submodules (`dep/eigen`, `dep/fmt`, `dep/nanobind`,
`dep/pocketfft`, `dep/hven`). `dep/hven` — the NLP solver library tycho
builds on — carries nested submodules of its own, so the checkout must be
recursive. Either clone with `--recurse-submodules`:

```bash
git clone --recurse-submodules https://github.com/GrantHecht/tycho.git
```

…or initialize after cloning:

```bash
git clone https://github.com/GrantHecht/tycho.git
cd tycho
git submodule update --init --recursive
```

(The `tycho-git-submodule-update` build target runs the recursive
update for an existing checkout. Configure fails with the exact command
to run if `dep/hven` is missing.)

## Configure and build

Tycho ships CMake presets in `CMakePresets.json`. **Always use the
preset for your platform** rather than running `cmake` with manual
flags.

| Platform               | Configure preset            |
| ---------------------- | --------------------------- |
| macOS (Apple Silicon)  | `macos-llvm-release`        |
| Linux / WSL2           | `linux-clang-conda`         |
| Windows x64            | `x64-Clang-Release`         |

For macOS and Linux the configure-and-build pair is the same; Windows
builds into the preset's own output directory (see below):

```bash
cmake --preset <preset-name>
cd build && ninja -j6 all
```

`ninja -j6` is the upper bound on a 32 GB system. Use `-j4` on a 16 GB
system. Tycho's `heavy_compile` ninja job pool auto-throttles RAM-heavy
translation units (1 slot per 10 GB of system RAM), so light TUs
continue to fill the remaining job slots — you can safely use higher
`-j` values without OOMing.

### macOS (Apple Silicon)

```bash
brew install llvm ninja ccache jq
```

The sparse linear solver on macOS is **Apple Accelerate** (ships with
the OS, detected automatically).

```bash
mkdir build
conda activate tycho
cmake --preset macos-llvm-release
cd build && ninja -j6 all
```

### Linux / WSL2

The recommended Linux preset (`linux-clang-conda`) uses the conda-forge
clang toolchain — the resulting `.so` links against conda's libstdc++ so
it is import-compatible with the conda env regardless of how new the
host distro's GCC is.

Install the conda toolchain into the `tycho` env:

```bash
conda install -n tycho -c conda-forge \
  clangxx_linux-64 clang_linux-64 \
  libstdcxx-devel_linux-64 sysroot_linux-64
```

Install system Ninja and ccache, on Debian and Ubuntu with

```bash
sudo apt install ninja-build ccache
```

and on Fedora with

```bash
sudo dnf install ninja-build ccache
```

The sparse linear solver on Linux is **Intel oneAPI MKL**. Install
oneAPI MKL via the Intel apt repository (Debian/Ubuntu instructions —
see [the Intel oneAPI installation
guide](https://www.intel.com/content/www/us/en/developer/articles/guide/installation-guide-for-oneapi-toolkits.html)
for other distros):

```bash
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update && sudo apt install intel-oneapi-mkl-devel
source /opt/intel/oneapi/setvars.sh
```

Add the last line to `~/.bashrc`, so that every new shell finds MKL.

```bash
mkdir build
conda activate tycho
cmake --preset linux-clang-conda
cd build && ninja -j6 all
```

A `linux-clang-release` preset using the system clang at `/usr/bin/clang++`
is also available; use it if you need system libstdc++ symbols or are
building with `ENABLE_ENZYME_AD=ON` against a specific system-clang
version. On most distros the two presets produce equivalent wheels.

### Windows x64

The Windows build uses LLVM/Clang with the `clang-cl` frontend.
Install LLVM (with `clang-cl` and `lld-link`), Ninja, and Intel oneAPI
MKL. The preset hard-codes paths under `C:/Program Files/LLVM/bin/` —
see `CMakePresets.json` for the exact files used.

```bat
cmake --preset x64-Clang-Release
cmake --build --preset x64-Clang-Release
```

## Check the build

```bash
python -c "from tychopy import vector_functions as vf; print(vf.Arguments(3).compute([1.0, 2.0, 3.0]))"
```

You should see `[1. 2. 3.]` — the identity VectorFunction evaluated at
$(1, 2, 3)$.

## Building a wheel

Tycho ships with a `pyproject.toml` driven by
[scikit-build-core](https://scikit-build-core.readthedocs.io/). To
produce a Python wheel:

```bash
conda activate tycho
pip wheel . --no-deps -w dist/
```

The file is called `tycho_oc-<version>-....whl`, because the package is named
`tycho-oc` for `pip`; the module to import is `tychopy`. Wheels of version 0.2.1
and older had the name `tychopy`: remove such a wheel with `pip uninstall tychopy`
before you install a new one.

The resulting wheel contains the C++ extension, its type stubs, and the
`tychopy/` Python package. On Linux, the wheel is built with whichever
compiler is on `$CC`/`$CXX` in the active env — the conda toolchain
installed above provides a binary that imports cleanly under the conda
env.

By default the wheel is built in nanobind's split mode: one wheel per
platform serves Python 3.10 and newer. The extension targets the 3.10 stable
ABI (the file is `_tychopy.abi3.so` on Linux and macOS, `_tychopy.pyd` on
Windows), carries the `cp310-abi3` wheel tag, and loads nanobind's compiled
part at import time from the `nanobind-backend` package, which is a runtime
dependency. Building such a wheel needs an ordinary Python, not a
free-threaded one. Local CMake builds leave split mode off and link nanobind
into `_tychopy` for the active Python version only.

If a local build has copied its module into an environment, delete that file
(`_tychopy.cpython-*.so`, on Windows `_tychopy.cp*.pyd`) before you install a
wheel there. Python prefers it to the module of the wheel.

To build a linked wheel for one Python version instead, switch split mode
off and clear the stable ABI tag:

```bash
pip wheel . --no-deps -w dist/ \
  -C cmake.define.TYCHO_NANOBIND_SPLIT=OFF -C wheel.py-api=
```

The wheel is then tagged for the building interpreter (for example
`cp313-cp313`) and does not load `nanobind-backend`, although `pip` still
installs that package as a dependency.

By default, the wheel is compiled for the processor of the building
machine. For a wheel that runs on other machines, choose a fixed level,
`x86-64-v3` (any x86-64 processor with AVX2) or `apple-m1`:

```bash
pip wheel . --no-deps -w dist/ -C cmake.define.TYCHO_SIMD_ARCH=x86-64-v3
```

A Linux wheel built like this still needs the glibc and libstdc++ of a recent
system. The wheels for releases are built by `.github/workflows/wheels.yml`, on
Linux in the manylinux container.

On Linux and Windows, such a wheel builds only if the files
`notices/intel-mkl-*.txt` belong to the MKL version that is linked; otherwise
the build names the file to replace.

On Linux and Windows, the wheel needs Intel's OpenMP library, which `pip` and
`uv` install with the package `intel-openmp`. A conda environment may already
have this library, for example with a NumPy that uses MKL, and `pip` would
overwrite the file. In such an environment, install the wheel with
`pip install --no-deps`, `nanobind-backend` in the same way, because it is only
on PyPI, and the other dependencies with `conda`.

On Windows, the module needs `msvcp140.dll` and `msvcp140_atomic_wait.dll` of
Microsoft's Visual C++ runtime, which not every machine has. For a wheel that
brings them, name the folder of Visual Studio that contains them. It is
`x64\Microsoft.VC*.CRT` below `%VCToolsRedistDir%`, a variable that only a developer
prompt of Visual Studio has. The path has spaces, so put the whole option in quotes:

```bat
pip wheel . --no-deps -w dist -C "cmake.define.TYCHO_MSVC_RUNTIME_DIR=C:\Program Files\...\x64\Microsoft.VC145.CRT"
```

## Building the documentation

The docs build is opt-in via the `BUILD_SPHINX_DOCS` CMake option.

```bash
pip install -e ".[docs]"
cmake --preset <preset-name> -DBUILD_SPHINX_DOCS=ON
cd build && ninja tycho_docs
xdg-open docs/html/index.html
```

The first command installs Sphinx, the theme, and the extensions, and also compiles
`_tychopy`. On macOS, the last command is `open docs/html/index.html`.

Because the build backend is scikit-build-core, the editable
`pip install -e ".[docs]"` also compiles the `_tychopy` extension — it is
not a docs-tooling-only install, so expect a multi-minute native build the
first time and make sure the conda toolchain is active (see the platform
sections above).

The `[docs]` extra is mirrored by `docs/requirements-docs.txt`, which is the
pinned list the docs CI (`.github/workflows/docs-build.yml`) installs. If you
are reproducing the CI docs build rather than developing locally, install that
file instead: `pip install -r docs/requirements-docs.txt`.

Additional docs targets:

- `tycho_doxygen` — Doxygen XML output only (fast, no Sphinx)
- `tycho_docs_doctest` — runs `>>> ` doctest blocks
- `tycho_docs_linkcheck` — checks external URLs (network-bound, slow)
- `tycho_docs_serve` — static HTTP preview on port 8000 (serves the last
  built HTML; re-run `ninja tycho_docs` to refresh)
- `tycho_docs_clean` — wipes the HTML and Doxygen output trees

If you edit any binding signature or Python-side docstring inside a
nanobind `.def(...)` call, regenerate the stub snapshot and commit it:

```bash
cd build && ninja tychopy_stubs_snapshot
git add tychopy/_stubs/
```

CI fails if the committed snapshot drifts from what `nanobind_add_stub`
produces against the freshly built `_tychopy`.

## CMake configuration options

The most commonly overridden CMake variables:

| Variable                      | Purpose                                                                   |
| ----------------------------- | ------------------------------------------------------------------------- |
| `BUILD_SPHINX_DOCS`           | `ON` to build documentation (needs the `docs` extra and Doxygen).         |
| `BUILD_CPP_EXAMPLES`          | `ON` to build C++ examples under `examples/cpp_examples/`.                |
| `BUILD_CPP_TESTS`             | `ON` to build C++ unit tests (Google Test via FetchContent).              |
| `BUILD_CPP_BENCHMARKS`        | `ON` to build benchmarks (Google Benchmark via FetchContent).             |
| `TYCHO_FP_MODE`               | Floating-point mode of tycho and hven: `STRICT` or `SAFER_FAST` (default). |
| `TYCHO_SIMD_ARCH`             | Processor level of tycho and hven: `native` (default, this machine), an `-march` value such as `x86-64-v3` (AVX2), or an Apple `-mcpu` value such as `apple-m1`. A module for other machines needs a fixed level. |
| `TYCHO_HEAVY_COMPILE_JOBS`    | Override the auto-detected heavy-TU job-pool depth (default: 1 per 10 GB).|

Pass with `-D`, e.g.

```bash
cmake --preset linux-clang-conda -DBUILD_CPP_TESTS=ON -DBUILD_CPP_BENCHMARKS=ON
```

## Subsequent builds

On macOS and Linux, after the first configure, rebuilds are just:

```bash
cd build && ninja -j6
```

On Windows use `cd out\build\x64-Clang-Release && ninja -j6`.

If you change `CMakeLists.txt` or any of the preset cache variables,
re-run the configure step before rebuilding. Ninja itself will pick up
most other source-tree changes automatically.
