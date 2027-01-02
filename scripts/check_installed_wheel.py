#!/usr/bin/env python3
"""Check that an installed tycho wheel loads the libraries it should.

Run it with the Python of the environment that the wheel is installed in:
``python scripts/check_installed_wheel.py [--mkl-numpy]``.

* ``tychopy`` and ``_tychopy`` come from this environment.
* Linux and Windows: the process contains exactly one OpenMP library, the
  ``libiomp5`` of this environment. A second one makes Python abort or hang.
* macOS: the process contains no OpenMP library.
* With ``--mkl-numpy``, NumPy is imported first and must have brought its own
  MKL (Anaconda's NumPy), so that two MKLs are in the process.
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
from pathlib import Path

OPENMP_PATTERN = re.compile(r"^(?:lib)?(?:iomp|omp|gomp)\d*(?:md)?[-.]")
MKL_PATTERN = re.compile(r"^(?:lib)?mkl_")


def loaded_libraries() -> set[Path]:
    """Paths of all libraries in this process."""
    if sys.platform == "linux":
        lines = Path("/proc/self/maps").read_text().splitlines()
        fields = (line.split(maxsplit=5) for line in lines)
        return {Path(f[5]) for f in fields if len(f) == 6 and f[5].startswith("/")}
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        count = dyld._dyld_image_count()
        names = (dyld._dyld_get_image_name(i) for i in range(count))
        return {Path(name.decode()) for name in names if name}
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handles = (ctypes.c_void_p * 4096)()
    needed = ctypes.c_ulong()
    if not kernel32.K32EnumProcessModules(
        ctypes.c_void_p(kernel32.GetCurrentProcess()),
        handles,
        ctypes.sizeof(handles),
        ctypes.byref(needed),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    paths = set()
    name = ctypes.create_unicode_buffer(32768)
    for handle in handles[: needed.value // ctypes.sizeof(ctypes.c_void_p)]:
        if kernel32.GetModuleFileNameW(ctypes.c_void_p(handle), name, len(name)):
            paths.add(Path(name.value))
    return paths


def matching(pattern: re.Pattern[str]) -> list[Path]:
    return sorted(p for p in loaded_libraries() if pattern.match(p.name.lower()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mkl-numpy",
        action="store_true",
        help="require a NumPy that loads its own MKL",
    )
    args = parser.parse_args()
    errors = []

    if args.mkl_numpy:
        import numpy

        mkl = matching(MKL_PATTERN)
        print(f"NumPy {numpy.__version__} loaded MKL:", *mkl, sep="\n  ")
        if not mkl:
            errors.append("this NumPy does not use MKL")

    import tychopy

    prefix = Path(sys.prefix).resolve()
    print(f"Python {sys.version.split()[0]} in {prefix}")
    for module in (tychopy, tychopy._tychopy):
        print(module.__file__)
        if not Path(module.__file__).resolve().is_relative_to(prefix):
            errors.append(f"{module.__name__} is not inside this environment")

    openmp = matching(OPENMP_PATTERN)
    print("Loaded OpenMP libraries:", *(openmp or ["none"]), sep="\n  ")
    expected = {
        "linux": prefix / "lib" / "libiomp5.so",
        "win32": prefix / "Library" / "bin" / "libiomp5md.dll",
    }.get(sys.platform)
    if expected is None:
        if openmp:
            errors.append("the module needs no OpenMP library here")
    elif len(openmp) != 1 or not openmp[0].samefile(expected):
        errors.append(f"expected exactly one OpenMP library, {expected}")

    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
