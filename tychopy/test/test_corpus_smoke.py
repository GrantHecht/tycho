"""Smoke test for the solver robustness corpus (tests/corpus/).

Checks the problem-module contract for every module registered in
tests/corpus/registry.py, and runs the harness end-to-end on two fast real
problems (one converging, one infeasible). The corpus problems are scored by
the harness, not gated here.
"""

import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tychopy.solvers as solvs

# This file lives at <repo>/tychopy/test/test_corpus_smoke.py, so
# parents[2] is the repo root when it runs in place. Some harnesses copy the
# test files elsewhere (e.g. the wheel-layout CI job runs pytest against the
# packaged wheel from a scratch directory) where that relative depth no
# longer holds — TYCHO_REPO_ROOT lets such a harness point back at the real
# checkout, which still holds tests/corpus/ and scripts/run_corpus.py.
REPO_ROOT = Path(os.environ.get("TYCHO_REPO_ROOT", Path(__file__).resolve().parents[2]))
CORPUS_DIR = REPO_ROOT / "tests" / "corpus"
RUN_CORPUS = REPO_ROOT / "scripts" / "run_corpus.py"

if str(CORPUS_DIR) not in sys.path:
    sys.path.insert(0, str(CORPUS_DIR))

import driver  # noqa: E402  (tests/corpus/ on sys.path, same as registry)
import registry  # noqa: E402  (tests/corpus/ must be on sys.path first)

VALID_TIERS = {"degenerate", "hard", "literature"}

# "mode"/"presolve"/"polish"/"warm" are forwarded straight to
# prob.solve(engine, **SOLVE_CALL); "feasible_fallback" is consumed by the
# driver itself.
VALID_SOLVE_CALL_KEYS = {"mode", "presolve", "polish", "warm", "feasible_fallback"}
VALID_MODES = {"optimal", "feasible"}


@pytest.mark.parametrize("module_name", registry.ALL_PROBLEMS)
def test_problem_contract(module_name):
    """Every registered problem module exposes the required contract surface."""
    mod = importlib.import_module(f"problems.{module_name}")

    assert mod.TIER in VALID_TIERS, f"{module_name}: invalid TIER {mod.TIER!r}"
    assert isinstance(mod.TIMEOUT, int) and mod.TIMEOUT > 0, (
        f"{module_name}: TIMEOUT must be a positive int, got {mod.TIMEOUT!r}"
    )
    assert isinstance(mod.SOLVE_CALL, dict), (
        f"{module_name}: SOLVE_CALL must be a dict, got {mod.SOLVE_CALL!r}"
    )
    assert set(mod.SOLVE_CALL) <= VALID_SOLVE_CALL_KEYS, (
        f"{module_name}: unknown SOLVE_CALL key(s) "
        f"{set(mod.SOLVE_CALL) - VALID_SOLVE_CALL_KEYS!r}"
    )
    mode = str(mod.SOLVE_CALL.get("mode", "optimal")).lower()
    assert mode in VALID_MODES, f"{module_name}: invalid SOLVE_CALL mode {mode!r}"
    assert callable(mod.build), f"{module_name}: build must be callable"
    assert not (hasattr(mod, "NOTES") and hasattr(mod, "POST_SOLVE")), (
        f"{module_name}: define at most one of NOTES/POST_SOLVE"
    )
    assert not hasattr(mod, "configure"), (
        f"{module_name}: problem modules use OPTIONS, not configure"
    )
    if hasattr(mod, "OPTIONS"):
        options = mod.OPTIONS
        assert isinstance(options, dict), (
            f"{module_name}: OPTIONS must be a dict, got {options!r}"
        )
        assert all(isinstance(name, str) for name in options), (
            f"{module_name}: OPTIONS keys must be strings"
        )
        ipm_options = set(solvs.IPM().options.keys())
        unknown = set(options) - ipm_options
        assert not unknown, f"{module_name}: unknown IPM option(s) {sorted(unknown)!r}"


def test_harness_end_to_end_fast_problems(tmp_path):
    """The harness runs end-to-end and records the expected statuses.

    Runs the two fastest real corpus problems in separate --filter
    invocations: ``deg_dup_equality`` (converged) and
    ``deg_conflicting_equality`` (infeasible).
    """
    by_problem = {}
    for name in ("deg_dup_equality", "deg_conflicting_equality"):
        out_path = tmp_path / f"{name}_result.jsonl"
        proc = subprocess.run(
            [sys.executable, str(RUN_CORPUS), "--filter", name, "--out", str(out_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"harness exited {proc.returncode}\n{proc.stderr}"

        lines = out_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1, (
            f"expected 1 corpus record for {name}, got {len(lines)}: {lines}"
        )

        record = json.loads(lines[0])
        assert record["problem"] == name
        assert record["backend"] == "ipm"
        by_problem[name] = record

    assert by_problem["deg_dup_equality"]["status"] == "converged"
    # A conflicting pair can end kInfeasible or as any other failure.
    status = by_problem["deg_conflicting_equality"]["status"]
    assert status in {
        "infeasible",
        "failed",
        "stalled",
        "iteration_limit",
        "work_limit",
        "time_limit",
        "interrupted",
        "diverged",
        "numerical_error",
    }, f"deg_conflicting_equality ended with {status!r}"


def test_status_mapping_covers_every_solve_status():
    spec = importlib.util.spec_from_file_location("run_corpus", RUN_CORPUS)
    run_corpus = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_corpus)

    expected = {
        "kOptimal": "converged",
        "kAcceptable": "acceptable",
        "kInfeasible": "infeasible",
        "kStalled": "stalled",
        "kIterationLimit": "iteration_limit",
        "kWorkLimit": "work_limit",
        "kTimeLimit": "time_limit",
        "kInterrupted": "interrupted",
        "kDiverging": "diverged",
        "kNumericalError": "numerical_error",
    }
    assert {member.name for member in solvs.SolveStatus} == set(expected)
    for solve_status, corpus_status in expected.items():
        record = run_corpus._record_from_result(
            "made_up_problem",
            "degenerate",
            {
                "solve_status": solve_status,
                "fallback_status": None,
                "stop_reason": "kNone",
                "message": "",
                "objective": 0.0,
                "iterations": 1,
                "notes": "",
                "backend": "ipm",
                "call_shape": "module",
            },
            0.0,
            0,
            "ipm",
            "module",
        )
        assert record["status"] == corpus_status


class _FakeResult:
    """Stand-in for SolveResult with a real SolveStatus member."""

    def __init__(self, status_name, iterations=(1,), objective=0.0):
        self.status = getattr(solvs.SolveStatus, status_name)
        self.stop_reason = solvs.StopReason.kNone
        self.message = ""
        self.stages = [SimpleNamespace(iterations=count) for count in iterations]
        self._objective = objective

    def __bool__(self):
        return self.status in (
            solvs.SolveStatus.kOptimal,
            solvs.SolveStatus.kAcceptable,
        )

    def objective(self):
        return self._objective

    def iterations(self):
        return sum(stage.iterations for stage in self.stages)


class _CallShapeProbeProblem:
    """Stub problem recording every ``solve(engine, **kwargs)`` call's kwargs."""

    def __init__(self):
        self.calls = []

    def solve(self, engine, mode="optimal", presolve=False, polish=None, warm=None):
        self.calls.append(
            {"mode": mode, "presolve": presolve, "polish": polish, "warm": warm}
        )
        return _FakeResult("kOptimal")


class _CallShapeProbeModule:
    SOLVE_CALL = {"mode": "optimal", "presolve": True}
    NOTES = ""

    @staticmethod
    def build():
        return _CallShapeProbeModule._prob


def test_driver_default_call_shape_runs_module_solve_call():
    # presolve=True forwards straight through to solve() as a single call.
    prob = _CallShapeProbeProblem()
    _CallShapeProbeModule._prob = prob
    result = driver.run(_CallShapeProbeModule, lambda engine: None)
    assert prob.calls == [
        {"mode": "optimal", "presolve": True, "polish": None, "warm": None},
    ]
    assert result["call_shape"] == "module"


def test_driver_optimize_call_shape_overrides_solve_call():
    prob = _CallShapeProbeProblem()
    _CallShapeProbeModule._prob = prob
    result = driver.run(
        _CallShapeProbeModule, lambda engine: None, call_shape="optimize"
    )
    assert prob.calls == [
        {"mode": "optimal", "presolve": False, "polish": None, "warm": None}
    ]
    assert result["call_shape"] == "optimize"


class _FallbackProbeProblem:
    """Stub problem whose first solve() reports kIterationLimit and second
    (the feasible fallback retry) reports kOptimal."""

    def __init__(self):
        self.calls = []
        self.results = []

    def solve(self, engine, mode="optimal", presolve=False, polish=None, warm=None):
        self.calls.append(
            {"mode": mode, "presolve": presolve, "polish": polish, "warm": warm}
        )
        if len(self.calls) == 1:
            result = _FakeResult("kIterationLimit", iterations=(3, 4), objective=1.5)
        else:
            result = _FakeResult("kOptimal", iterations=(9,), objective=2.5)
        self.results.append(result)
        return result


class _FallbackProbeModule:
    SOLVE_CALL = {"mode": "optimal", "feasible_fallback": True}
    NOTES = ""

    @staticmethod
    def build():
        return _FallbackProbeModule._prob


def test_driver_feasible_fallback_retries_on_non_convergence():
    prob = _FallbackProbeProblem()
    _FallbackProbeModule._prob = prob
    result = driver.run(_FallbackProbeModule, lambda engine: None)

    assert len(prob.calls) == 2
    assert prob.calls[0] == {
        "mode": "optimal",
        "presolve": False,
        "polish": None,
        "warm": None,
    }
    # The retry hands the main stage's own result back as warm=.
    assert prob.calls[1] == {
        "mode": "feasible",
        "presolve": False,
        "polish": None,
        "warm": prob.results[0],
    }
    assert result["solve_status"] == "kIterationLimit"
    assert result["fallback_status"] == "kOptimal"
    assert result["iterations"] == 7
    assert result["objective"] == 1.5
    assert "retry" in result["notes"]


class _AcceptableProbeProblem:
    """Stub problem whose first solve() reports kAcceptable and second
    (the feasible fallback retry) reports kOptimal.

    The fallback triggers unless the first status is exactly kOptimal, so an
    acceptable result still retries."""

    def __init__(self):
        self.calls = []

    def solve(self, engine, mode="optimal", presolve=False, polish=None, warm=None):
        self.calls.append(
            {"mode": mode, "presolve": presolve, "polish": polish, "warm": warm}
        )
        if len(self.calls) == 1:
            return _FakeResult("kAcceptable")
        return _FakeResult("kOptimal")


class _AcceptableProbeModule:
    SOLVE_CALL = {"mode": "optimal", "feasible_fallback": True}
    NOTES = ""

    @staticmethod
    def build():
        return _AcceptableProbeModule._prob


def test_driver_feasible_fallback_retries_on_acceptable():
    prob = _AcceptableProbeProblem()
    _AcceptableProbeModule._prob = prob
    result = driver.run(_AcceptableProbeModule, lambda engine: None)

    assert len(prob.calls) == 2  # the kAcceptable main stage still triggers the retry
    assert prob.calls[1]["mode"] == "feasible"
    assert result["solve_status"] == "kAcceptable"
    assert result["fallback_status"] == "kOptimal"
    assert "retry" in result["notes"]


class _NoFallbackNeededProbeProblem:
    """Stub problem whose first solve() already reports kOptimal."""

    def __init__(self):
        self.calls = []

    def solve(self, engine, mode="optimal", presolve=False, polish=None, warm=None):
        self.calls.append(
            {"mode": mode, "presolve": presolve, "polish": polish, "warm": warm}
        )
        return _FakeResult("kOptimal")


class _NoFallbackNeededProbeModule:
    SOLVE_CALL = {"mode": "optimal", "feasible_fallback": True}
    NOTES = ""

    @staticmethod
    def build():
        return _NoFallbackNeededProbeModule._prob


def test_driver_feasible_fallback_skipped_when_first_solve_converges():
    prob = _NoFallbackNeededProbeProblem()
    _NoFallbackNeededProbeModule._prob = prob
    result = driver.run(_NoFallbackNeededProbeModule, lambda engine: None)

    assert len(prob.calls) == 1
    assert result["solve_status"] == "kOptimal"
    assert result["fallback_status"] is None


class _SqpOptionsProbeModule:
    SOLVE_CALL = {"mode": "optimal"}
    NOTES = ""
    OPTIONS = {"common.threads": 1, "fraction_to_boundary": 0.99}

    @staticmethod
    def build():
        return _SqpOptionsProbeModule._prob


def test_driver_reports_unsupported_module_options():
    prob = _CallShapeProbeProblem()
    _SqpOptionsProbeModule._prob = prob
    result = driver.run(_SqpOptionsProbeModule, lambda engine: None, backend="sqp")

    assert "not options of this engine: fraction_to_boundary" in result["notes"]
    assert "no feasibility mode" in result["notes"]


def test_driver_preset_applies_ipm_preset():
    mod = importlib.import_module("problems.deg_dup_equality")
    default_mode = solvs.IPM().options["advanced.acceptance_mode"]
    seen = {}

    def capture(engine):
        seen["acceptance_mode"] = engine.options["advanced.acceptance_mode"]

    driver.run(mod, capture, preset="classic")
    assert seen["acceptance_mode"] != default_mode
