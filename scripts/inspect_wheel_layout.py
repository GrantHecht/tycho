#!/usr/bin/env python3
"""Inspect a tycho wheel against layout invariants.

Run as ``python scripts/inspect_wheel_layout.py <wheel-path>
[--platform-tag TAG]``. Works for the wheels of all platforms on any machine.

Assertions:

* Negative: no entries start with any prefix derived from
  ``[tool.scikit-build].wheel.exclude`` in ``pyproject.toml``. These are
  CMake C++ distribution prefixes (for ``find_package(tycho)`` consumers
  via ``cmake --install``) that must not leak into the Python wheel.
* Negative: no version-specific ``_tychopy.cpython-*.so`` or
  ``_tychopy.cp*.pyd`` entries.
* Negative: no other compiled library. A copy of Intel's OpenMP library, for
  example, would be the second one in the user's process, and Python aborts.
* Positive: exactly one ``_tychopy.abi3.so`` (Windows: ``_tychopy.pyd``) at the
  wheel root (PEP 561 layout next to the stubs).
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

_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _load_bad_prefixes() -> tuple[str, ...]:
    with _PYPROJECT.open("rb") as f:
        data = tomllib.load(f)
    excludes = data["tool"]["scikit-build"]["wheel"]["exclude"]
    return tuple(e.removesuffix("/**").rstrip("/") + "/" for e in excludes)


BAD_PREFIXES = _load_bad_prefixes()
VERSIONED_MODULE_PATTERN = re.compile(
    r"(?:.*/)?_tychopy\.(?:cpython-[^/]+\.so|cp\d[^/]*\.pyd)$"
)
LIBRARY_PATTERN = re.compile(r"\.(?:so(?:\.\d+)*|dylib|dll|pyd)$", re.IGNORECASE)
DISTRIBUTION = "tycho_oc"
WHEEL_TAG = "cp310-abi3"
MAX_BYTES = 95_000_000


def inspect(wheel_path: Path, platform_tag: str | None = None) -> int:
    module = "_tychopy.pyd" if "-win_" in wheel_path.name else "_tychopy.abi3.so"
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

    versioned = [n for n in names if VERSIONED_MODULE_PATTERN.match(n)]
    if versioned:
        print(f"::error::wheel contains version-specific _tychopy entries: {versioned}")
        fail = True

    others = [
        n
        for n in names
        if LIBRARY_PATTERN.search(n) and n != module and n not in versioned
    ]
    if others:
        print(f"::error::wheel contains other compiled libraries: {others}")
        fail = True

    modules = [n for n in names if n == module]
    if not modules:
        print(f"::error::wheel missing {module} at root")
        fail = True
    elif len(modules) > 1:
        print(f"::error::wheel has multiple {module} entries: {modules}")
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
