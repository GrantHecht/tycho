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

import _tychopy as _tychopy
from _tychopy.solvers import *

IpmSolver = _tychopy.solvers.IpmSolver
SqpSolver = _tychopy.solvers.SqpSolver
IpoptSolver = _tychopy.solvers.IpoptSolver
EngineOptions = _tychopy.solvers.EngineOptions
SolveStatus = _tychopy.solvers.SolveStatus
StopReason = _tychopy.solvers.StopReason
Mode = _tychopy.solvers.Mode
WarmStart = _tychopy.solvers.WarmStart
WarmExtension = _tychopy.solvers.WarmExtension
DeclarationKey = _tychopy.solvers.DeclarationKey
StageResult = _tychopy.solvers.StageResult
PhaseResult = _tychopy.solvers.PhaseResult
SolveResult = _tychopy.solvers.SolveResult
Jet = _tychopy.solvers.Jet
OptimizationProblem = _tychopy.solvers.OptimizationProblem
OptimizationProblemBase = _tychopy.solvers.OptimizationProblemBase
ipopt_available = _tychopy.solvers.ipopt_available

# Short aliases.
IPM = IpmSolver
SQP = SqpSolver

if __name__ == "__main__":
    mlist = inspect.getmembers(_tychopy.solvers)
    for m in mlist:
        print(m[0], "= _tychopy.solvers." + str(m[0]))
