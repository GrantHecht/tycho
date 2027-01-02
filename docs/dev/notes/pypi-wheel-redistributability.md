# What a tycho wheel contains and needs

**Date:** 2027-01-02

## How the wheels for users are built

`.github/workflows/wheels.yml` builds one wheel per platform, tests the three
files on runners that have built nothing, and attaches them to the GitHub release
of a `v*` tag. If the tag has no release yet, it creates a draft. It never replaces
a file of a published release.

- **Moved tag:** if you move a tag, delete its draft. Until the new run is done, the
  draft still has the wheels of the old commit.
- **Interrupted upload:** if an upload to a published release stops halfway, add the
  missing files by hand. A second run refuses, because the first files are there.

| Wheel | Runs on | Built with |
|---|---|---|
| `manylinux_2_28_x86_64` | glibc 2.28: Ubuntu 20.04, Debian 11, RHEL 8 and newer | clang and GCC 14's libstdc++ in the manylinux_2_28 container |
| `macosx_14_0_arm64` | macOS 14 and newer | Homebrew's clang, `MACOSX_DEPLOYMENT_TARGET=14.0` |
| `win_amd64` | Windows x64 | clang-cl |

- **Compiler:** LLVM 22 on all three platforms, on Linux and Windows exactly 22.1.7.
- **Processor:** AVX2 (`x86-64-v3`) or Apple M1. One Linux test runs on an emulated
  processor without AVX-512.
- **Name:** the distribution is `tycho-oc`, so the files begin with `tycho_oc-`.
  The package to import is `tychopy`.
- **Linux:** the container's GCC links the parts of libstdc++ that RHEL 8 lacks
  into the module. `auditwheel` checks the versions of all system symbols and sets
  the platform tag. It changes neither the module nor the `cp310-abi3` tag.
- **macOS:** the module uses the system's libc++ but is compiled with the headers
  of a newer one. GitHub has no runner with macOS 14, so
  `scripts/check_wheel_module.sh` compares the symbols with LLVM's list for the
  libc++ of macOS 14.
- **Windows:** the wheel brings two files of Microsoft's Visual C++ runtime, see
  below.
- **Size:** at most 95 MB per wheel; PyPI takes 100 MB.

## Licences

Every wheel contains tycho's licence, all files of `notices/`, and
`dep/eigen/COPYING.BSD`. The last one is Intel's licence for Eigen's Pardiso
interface, from which hven's is derived; it must go with every binary.
`scripts/inspect_wheel_layout.py` checks that they are all there.

## Microsoft's Visual C++ runtime

On Windows, the module needs `msvcp140.dll` and `msvcp140_atomic_wait.dll`. Neither
Windows nor Python brings them (Python brings the `vcruntime140` files), so the
wheel has both in `tychopy/.libs`, as scikit-learn does.

- **Source:** the folder of Visual Studio with the files that programs may pass on,
  `x64\Microsoft.VC*.CRT` below `VCToolsRedistDir`. `wheels.yml` finds it and gives
  it to CMake as `TYCHO_MSVC_RUNTIME_DIR`. Without this variable, a wheel has
  neither file, and a build that is not for a wheel ignores it.
- **Unmodified:** Microsoft's terms demand it, and `wheels.yml` compares the files
  in the wheel with the originals. So no tool such as `delvewheel` may rename or
  change them. `notices/microsoft-vc-runtime.txt` names the terms.
- **Import:** `tychopy/__init__.py` registers the folder. Code that imports
  `_tychopy` directly must import `tychopy` first.
- **Test:** GitHub's runners have Microsoft's runtime. The job
  `test-windows-without-runtime` renames its files in `System32` and then checks that
  both files are loaded from `tychopy\.libs`.

## Intel MKL

On Linux and Windows, MKL is linked statically into the module `_tychopy`, so a
wheel passes on Intel's code. An earlier version of this note decided against
that. MKL's licence allows redistribution without modification if its text and
MKL's copyright notice go with it (`notices/intel-mkl-license.txt`). The
third-party programs of MKL are listed in
`notices/intel-mkl-third-party-programs.txt`.

Both files belong to MKL 2026.2 and are the same in 2026.3; the list of 2026.1
differs. CI builds the wheels for Linux and Windows with 2026.2; a new MKL version
there needs the matching files in `notices/`.
`cmake/tycho_mkl_notices.cmake` compares the files with those of the MKL that is
linked. If they differ, or MKL's files are not found, a wheel for other machines
(fixed `TYCHO_SIMD_ARCH`) does not build, and a wheel for this machine gives a
warning. With MKL from PyPI, as in `wheels.yml`, only the list is compared: these
packages keep the licence elsewhere and without MKL's copyright line.
MKL's further lists (oneTBB, MPI, OpenMP, oneMath, Level Zero) are about parts
that the module does not contain.

On macOS, Apple Accelerate is used instead, and the module needs no OpenMP
library.

## Intel's OpenMP library

It is not part of the wheel. The wheel depends on the package `intel-openmp`,
because a second copy of the library in one process makes Python abort or hang.

- **Linux:** the module looks for `libiomp5.so` in `$ORIGIN/../../../lib`, which
  is `<environment>/lib` seen from site-packages, and in `$ORIGIN/lib`, where
  `uv pip install --target` puts it. `pip install --target` leaves the library
  out, so the import fails there. `src/bindings/CMakeLists.txt` sets these paths
  for wheels only; other builds keep the paths of the building machine.
- **Windows:** `tychopy/__init__.py` registers the folder `Library\bin` that
  contains `libiomp5md.dll`. Code that imports `_tychopy` directly must import
  `tychopy` first.
- **conda:** an environment with conda-forge's MKL has its own `libiomp5.so`, a
  link to LLVM's library. `pip install intel-openmp` overwrites it, and other
  packages of that environment can then hang at exit. There, install the wheel
  with `--no-deps`.
