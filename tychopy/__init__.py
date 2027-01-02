# =============================================================================
# Originally from ASSET (AlabamaASRL/asset_asrl)
# Copyright 2020-present The University of Alabama-Astrodynamics and Space
#   Research Lab. Licensed under the Apache License, Version 2.0
# License: notices/asset-apache2.txt.
# Source: https://github.com/AlabamaASRL/asset_asrl
# Original Developer: James B. Pezent
#
# Modifications in Tycho (Copyright 2026-present Grant R. Hecht,
#   Apache 2.0 — see LICENSE.txt):
#   - Package renamed: asset_asrl -> tycho
#   - Module renamed: asset_asrl (pybind11) -> _tychopy (nanobind)
#   - Imports updated accordingly
# =============================================================================

import inspect
import os
import sys

if sys.platform == "win32":
    _package = os.path.dirname(os.path.abspath(__file__))
    # A wheel has two files of Microsoft's Visual C++ runtime in this folder; not
    # every Windows has them.
    _folder = os.path.join(_package, ".libs")
    if os.path.isdir(_folder):
        os.add_dll_directory(_folder)
    # The package intel-openmp puts libiomp5md.dll into <environment>\Library\bin,
    # where Python does not look. Seen from site-packages (not resolved: uv may
    # link the files) that is two folders up, or beside the package with pip's
    # --target; sys.prefix is for a tychopy that runs from the source tree.
    _site = os.path.dirname(_package)
    for _base in (os.path.join(_site, "..", ".."), _site, sys.prefix):
        _folder = os.path.abspath(os.path.join(_base, "Library", "bin"))
        if os.path.isfile(os.path.join(_folder, "libiomp5md.dll")):
            os.add_dll_directory(_folder)
            break
    del _package, _site, _base, _folder

if sys.platform.startswith("linux") or sys.platform == "win32":
    # Intel's OpenMP library spins idle threads for 200 ms by default; 1 ms
    # leaves the cores to Tycho's own threads during function evaluation.
    # An explicit user setting of any of the three variables wins.
    if not any(
        key in os.environ for key in ("KMP_BLOCKTIME", "OMP_WAIT_POLICY", "KMP_LIBRARY")
    ):
        os.environ["KMP_BLOCKTIME"] = "1"

import _tychopy as _tychopy

import tychopy.astro
import tychopy.extensions
import tychopy.optimal_control
import tychopy.solvers
import tychopy.utils
import tychopy.vector_functions

software_info = _tychopy.software_info

if __name__ == "__main__":
    _tychopy.software_info()
    mlist = inspect.getmembers(_tychopy)
    for m in mlist:
        print(m[0], "= _tychopy." + str(m[0]))
