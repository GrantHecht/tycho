# What a tycho wheel contains and needs

**Date:** 2027-01-01

## Intel MKL

On Linux and Windows, MKL is linked statically into the module `_tychopy`, so a
wheel passes on Intel's code. An earlier version of this note decided against
that. MKL's licence allows redistribution without modification if its text and
MKL's copyright notice go with it (`notices/intel-mkl-license.txt`). The
third-party programs of MKL are listed in
`notices/intel-mkl-third-party-programs.txt`. Every wheel contains all
files of `notices/`.

Both files belong to MKL 2026.2 and are the same in 2026.3; the list of 2026.1
differs. CI builds the wheels for Linux and Windows with 2026.2.
`cmake/tycho_mkl_notices.cmake` compares the files with those of the MKL that is
linked. If they differ, or MKL's files are not found, a wheel for other machines
(fixed `TYCHO_SIMD_ARCH`) does not build, and a wheel for this machine gives a
warning. With MKL from PyPI, as in CI on Windows, only the list is compared: these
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
