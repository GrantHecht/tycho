#!/usr/bin/env python3
"""Inspect a tycho wheel against layout invariants.

Run as ``python scripts/inspect_wheel_layout.py <wheel-path>
[--platform-tag TAG]``. Works for the wheels of all platforms on any machine.

Assertions:

* Negative: no entries start with any prefix derived from
  ``[tool.scikit-build].wheel.exclude`` in ``pyproject.toml``. These are
  CMake C++ distribution prefixes (for ``find_package(tycho)`` consumers
  via ``cmake --install``) that must not leak into the Python wheel.
* Positive: ``_tychopy.abi3.so`` (Windows: ``_tychopy.pyd``) at the wheel root.
* Positive, Windows only: two files of Microsoft's Visual C++ runtime in
  ``tychopy/.libs/``. Neither Windows nor the Python of python.org or uv
  brings them.
* Negative: no other compiled library, be it a module for one Python version
  only or a bundled library. A copy of Intel's OpenMP library, for example,
  would be the second one in the user's process, and Python aborts.
* Positive: all type stubs, next to the module (PEP 561 layout).
* Positive: tycho's licence, every file of ``notices/``, and the licence of
  Eigen's Pardiso interface.
* Positive: the wheel file name starts with ``tycho_oc-`` and carries the
  ``cp310-abi3`` tag, and with ``--platform-tag`` exactly that platform tag.
* The file is not larger than 95 MB (PyPI takes files up to 100 MB).

Exit 0 on success, 1 on any assertion failure. ``::error::`` lines are
emitted in GitHub Actions workflow-command format for surfacing in PR
annotations.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import tomllib

_ROOT = Path(__file__).resolve().parent.parent
_STUBS = _ROOT / "tychopy" / "_stubs"


def _load_bad_prefixes() -> tuple[str, ...]:
    with (_ROOT / "pyproject.toml").open("rb") as f:
        data = tomllib.load(f)
    excludes = data["tool"]["scikit-build"]["wheel"]["exclude"]
    return tuple(e.removesuffix("/**").rstrip("/") + "/" for e in excludes)


BAD_PREFIXES = _load_bad_prefixes()
LIBRARY_PATTERN = re.compile(r"\.(?:so(?:\.\d+)*|dylib|dll|pyd)$", re.IGNORECASE)
LIBRARIES = ("_tychopy.abi3.so",)
WINDOWS_LIBRARIES = (
    "_tychopy.pyd",
    "tychopy/.libs/msvcp140.dll",
    "tychopy/.libs/msvcp140_atomic_wait.dll",
)
STUBS = tuple(p.relative_to(_STUBS).as_posix() for p in sorted(_STUBS.rglob("*.pyi")))
LICENSES = (
    "LICENSE.txt",
    "dep/eigen/COPYING.BSD",
    *(f"notices/{p.name}" for p in sorted((_ROOT / "notices").iterdir())),
)
DISTRIBUTION = "tycho_oc"
WHEEL_TAG = "cp310-abi3"
MAX_BYTES = 95_000_000


def inspect(wheel_path: Path, platform_tag: str | None = None) -> int:
    libraries = WINDOWS_LIBRARIES if "-win_" in wheel_path.name else LIBRARIES
    with zipfile.ZipFile(wheel_path) as zf:
        names = zf.namelist()

    print(f"Inspecting {wheel_path}")
    print(f"Wheel contents ({len(names)} entries):")
    for name in names:
        print(f"  {name}")

    fail = False

    for prefix in BAD_PREFIXES:
        leaks = [n for n in names if n.startswith(prefix)]
        if leaks:
            print(f"::error::wheel.exclude leak — entries start with {prefix!r}:")
            for n in leaks:
                print(f"  {n}")
            fail = True

    others = [n for n in names if LIBRARY_PATTERN.search(n) and n not in libraries]
    if others:
        print(f"::error::wheel contains other compiled libraries: {others}")
        fail = True

    licenses = "-".join(wheel_path.name.split("-")[:2]) + ".dist-info/licenses/"
    for required in (*libraries, *STUBS, *(licenses + n for n in LICENSES)):
        if required not in names:
            print(f"::error::wheel is missing {required}")
            fail = True

    if not wheel_path.name.startswith(f"{DISTRIBUTION}-"):
        print(
            f"::error::wheel file name does not start with {DISTRIBUTION}-: "
            f"{wheel_path.name}"
        )
        fail = True

    if f"-{WHEEL_TAG}-" not in wheel_path.name:
        print(
            f"::error::wheel file name does not carry the tag {WHEEL_TAG}: "
            f"{wheel_path.name}"
        )
        fail = True

    if platform_tag and not wheel_path.name.endswith(f"-{platform_tag}.whl"):
        print(
            f"::error::wheel file name does not carry the platform tag "
            f"{platform_tag}: {wheel_path.name}"
        )
        fail = True

    size = wheel_path.stat().st_size
    print(f"Wheel size: {size / 1e6:.1f} MB")
    if size > MAX_BYTES:
        print(f"::error::wheel is larger than {MAX_BYTES / 1e6:.0f} MB")
        fail = True

    return 1 if fail else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Inspect a tycho wheel.")
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--platform-tag",
        metavar="TAG",
        help="platform tag that the file name must carry, "
        "for example manylinux_2_28_x86_64",
    )
    args = parser.parse_args(argv[1:])
    return inspect(args.wheel, args.platform_tag)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
