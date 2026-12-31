#!/usr/bin/env python3
"""
run_corpus.py — solver robustness corpus scoring harness

Runs the problem modules registered in ``tests/corpus/registry.py`` and scores
each against the solver's solve status, subprocess-isolated (one child process
per problem, per the proven pattern in ``run_examples.py``) so a hang or crash
in one problem cannot take down the rest of the corpus. Never gates: the corpus
is expected to contain problems the solver struggles with — this script only
produces scorecards (JSONL).

This file is also its own subprocess child entry point (``--_child``) —
there is no separate child script.

Usage:
    conda run -n tycho python scripts/run_corpus.py [options]

Options:
    --out PATH            Output JSONL path (default: corpus_results.jsonl
                           in the current directory).
    --backend {ipm,sqp,ipopt}  Solver backend to drive every selected problem
                           through (default: ipm). ipm and sqp build the
                           corresponding Tycho engine and apply module and
                           --config options to its ``.options`` view. ipopt
                           requires a Tycho build configured with
                           -DENABLE_IPOPT=ON and takes its options as verbatim
                           strings.
    --call-shape {module,optimize}  How to invoke each problem (default:
                           module). 'module' runs the module's declared
                           SOLVE_CALL; 'optimize' always runs a single
                           Optimal-mode solve() call instead.
    --config KEY=VALUE...  Zero or more KEY=VALUE pairs. On the ipm and sqp
                           backends values are parsed as int, then float, then
                           true/false (any case) as bool, then kept as text,
                           and set with ``engine.options[key] = value``. On
                           the ipopt backend they populate the IpoptSolver
                           engine's .options dict verbatim as strings.
    --preset NAME          Named engine configuration for the ipm backend
                           only (e.g. classic, filter_l1, soc_recovery_l1,
                           soc_proximal, merit_l1). Applied before the
                           problem's options and --config; allowed only with
                           --backend ipm.
    --filter SUBSTRING     Only run problems whose module name contains
                           SUBSTRING (default: run everything registered).
    --cbwr                 Set MKL_CBWR=AUTO,STRICT in the child environment
                           for bitwise-reproducible MKL reductions.
    --repeat N              Run every selected problem N times (default 1),
                           appending one JSONL record per run — used to
                           check repeat-to-repeat determinism.
    --diff A.jsonl B.jsonl  Instead of running anything, print a per-problem
                           table of status, iteration, and objective changes
                           between two previously recorded JSONL files, plus
                           summary counts, and exit. Records from before the
                           backend column existed are treated as "ipm".

See tests/corpus/README.md for the full problem-module contract and the JSONL
schema.
"""

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parent.parent
CORPUS_DIR = REPO_ROOT / "tests" / "corpus"

# tests/corpus/ is not a package (no __init__.py) — it holds registry.py and
# the problems/ package side by side. Put it on sys.path so both `import
# registry` and `import problems.<name>` resolve, in this process and in
# every --_child subprocess spawned from this same file.
if str(CORPUS_DIR) not in sys.path:
    sys.path.insert(0, str(CORPUS_DIR))

DEFAULT_OUT = "corpus_results.jsonl"

# Exhaustive SolveStatus name -> harness status mapping.
_STATUS_NAMES = {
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

# Relative ranking used by --diff to classify a status change as an
# improvement or a regression (lower is better). "failed" and "singular_kkt"
# are statuses of older recorded files. Every status from infeasible through
# failed shares failed's rank; a change among them is reported as changed.
_STATUS_RANK = {
    "converged": 0,
    "acceptable": 1,
    "feasible": 2,
    "infeasible": 4,
    "stalled": 4,
    "iteration_limit": 4,
    "work_limit": 4,
    "time_limit": 4,
    "failed": 4,
    "interrupted": 5,
    "diverged": 6,
    "numerical_error": 7,
    "singular_kkt": 7,
    "timeout": 8,
    "error": 9,
}

_FAILED_GROUP = {
    "infeasible",
    "stalled",
    "iteration_limit",
    "work_limit",
    "time_limit",
    "failed",
}


def _import_registry():
    import registry  # tests/corpus/registry.py

    return registry


# ---------------------------------------------------------------------------
# --config KEY=VALUE parsing
# ---------------------------------------------------------------------------


def _parse_config_value(raw: str):
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            pass
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return raw


def _parse_config_args(pairs, verbatim: bool = False) -> dict:
    """Parse --config KEY=VALUE pairs.

    ``verbatim`` selects the ipopt backend's semantics: every value stays a
    plain string (Ipopt's own option parser does its own type coercion).
    Otherwise values are parsed as int, then float, then true/false (any
    case) as bool, then kept as text.
    """
    config = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--config expects KEY=VALUE, got: {item!r}")
        key, _, raw = item.partition("=")
        config[key] = raw if verbatim else _parse_config_value(raw)
    return config


# ---------------------------------------------------------------------------
# Child mode: run ONE problem in this process, write its result to a file
# ---------------------------------------------------------------------------
#
# The result is written to a dedicated file rather than printed to stdout.
# The solver's C++ console output goes through its own (fmt-buffered) stdio
# stream; when captured through a pipe, that buffer flushes on its own
# schedule relative to Python's `sys.stdout`, and the two interleave at the
# byte level rather than the line level. A result *file*, read only after the
# child process has fully exited, sidesteps that race entirely.


def _run_child(
    module_name: str,
    config: dict,
    result_file: str,
    backend: str,
    call_shape: str,
    preset: str = None,
) -> int:
    registry = _import_registry()
    if module_name not in registry.ALL_PROBLEMS:
        print(f"Unknown corpus problem module: {module_name!r}", file=sys.stderr)
        return 2

    import driver  # tests/corpus/driver.py

    mod = importlib.import_module(f"problems.{module_name}")

    def configure(engine):
        for key, value in config.items():
            engine.options[key] = value

    # config doubles as backend_options on the ipopt backend (see
    # _parse_config_args's verbatim mode, selected by the parent when
    # --backend ipopt); the configure closure above is unused on that path
    # (driver.run never calls it for backend="ipopt").
    result = driver.run(
        mod,
        configure,
        backend=backend,
        backend_options=config,
        call_shape=call_shape,
        preset=preset,
    )
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0


# ---------------------------------------------------------------------------
# Parent mode: spawn a child per problem, score it, tabulate
# ---------------------------------------------------------------------------


def _record_from_result(
    name: str,
    tier: str,
    child_result,
    wall_s: float,
    returncode,
    backend: str,
    call_shape: str,
    feasible_mode: bool = False,
    preset: str = None,
    config: dict = None,
) -> dict:
    def error_record(note: str) -> dict:
        return {
            "problem": name,
            "tier": tier,
            "status": "error",
            "solve_status": None,
            "fallback_status": None,
            "stop_reason": None,
            "message": None,
            "iterations": -1,
            "wall_s": wall_s,
            "objective": None,
            "returncode": returncode,
            "notes": note,
            "backend": backend,
            "call_shape": call_shape,
            "preset": preset,
            "config": config or {},
        }

    if not isinstance(child_result, dict):
        return error_record(
            "malformed result file: expected a JSON object, got "
            f"{type(child_result).__name__}"
        )
    solve_status = child_result.get("solve_status")
    if not isinstance(solve_status, str):
        return error_record(
            "malformed result file: solve_status must be a string, got "
            f"{type(solve_status).__name__}"
        )

    notes = child_result.get("notes") or ""
    status = _STATUS_NAMES.get(solve_status)
    if status is None:
        status = "error"
        notes = f"{notes}; unknown solve status {solve_status!r}".strip("; ")
    elif feasible_mode and status in ("converged", "acceptable"):
        status = "feasible"

    iterations = child_result.get("iterations")
    if not isinstance(iterations, int):
        iterations = -1
        notes = f"{notes}; iterations unavailable from child".strip("; ")

    return {
        "problem": name,
        "tier": tier,
        "status": status,
        "solve_status": solve_status,
        "fallback_status": child_result.get("fallback_status"),
        "stop_reason": child_result.get("stop_reason"),
        "message": child_result.get("message"),
        "iterations": iterations,
        "wall_s": wall_s,
        "objective": child_result.get("objective"),
        "returncode": returncode,
        "notes": notes,
        "backend": backend,
        "call_shape": call_shape,
        "preset": preset,
        "config": config or {},
    }


def _score_one(
    name: str,
    tier: str,
    timeout: int,
    config: dict,
    env: dict,
    backend: str,
    call_shape: str,
    feasible_mode=None,
    preset: str = None,
) -> dict:
    if feasible_mode is None:
        try:
            module = importlib.import_module(f"problems.{name}")
            mode = getattr(module, "SOLVE_CALL", {}).get("mode", "optimal")
            feasible_mode = (
                call_shape == "module"
                and backend != "ipopt"
                and str(mode).lower() == "feasible"
            )
        except Exception:
            feasible_mode = False
    fd, result_path = tempfile.mkstemp(prefix="corpus_result_", suffix=".json")
    os.close(fd)
    os.remove(result_path)  # only reserve the name; the child creates the file
    try:
        cmd = [
            sys.executable,
            str(THIS_FILE),
            "--_child",
            name,
            "--_config",
            json.dumps(config),
            "--_result-file",
            result_path,
            "--_backend",
            backend,
            "--_call-shape",
            call_shape,
        ]
        if preset is not None:
            cmd += ["--_preset", preset]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            wall_s = time.monotonic() - t0
            return {
                "problem": name,
                "tier": tier,
                "status": "timeout",
                "solve_status": None,
                "fallback_status": None,
                "stop_reason": None,
                "message": None,
                "iterations": -1,
                "wall_s": wall_s,
                "objective": None,
                "returncode": None,
                "notes": f"killed after {timeout}s timeout",
                "backend": backend,
                "call_shape": call_shape,
                "preset": preset,
                "config": config or {},
            }

        wall_s = time.monotonic() - t0

        result_text = None
        if os.path.exists(result_path):
            with open(result_path, encoding="utf-8") as f:
                result_text = f.read()

        if proc.returncode != 0 or not result_text:
            stderr_tail = (proc.stderr or "").strip().splitlines()
            if not result_text and proc.returncode == 0:
                note = "no result file written by child"
            else:
                note = (
                    stderr_tail[-1]
                    if stderr_tail
                    else f"nonzero exit {proc.returncode}"
                )
            return {
                "problem": name,
                "tier": tier,
                "status": "error",
                "solve_status": None,
                "fallback_status": None,
                "stop_reason": None,
                "message": None,
                "iterations": -1,
                "wall_s": wall_s,
                "objective": None,
                "returncode": proc.returncode,
                "notes": note,
                "backend": backend,
                "call_shape": call_shape,
                "preset": preset,
                "config": config or {},
            }

        try:
            child_result = json.loads(result_text)
        except json.JSONDecodeError as exc:
            return {
                "problem": name,
                "tier": tier,
                "status": "error",
                "solve_status": None,
                "fallback_status": None,
                "stop_reason": None,
                "message": None,
                "iterations": -1,
                "wall_s": wall_s,
                "objective": None,
                "returncode": proc.returncode,
                "notes": f"malformed result file: {exc}",
                "backend": backend,
                "call_shape": call_shape,
                "preset": preset,
                "config": config or {},
            }
    finally:
        if os.path.exists(result_path):
            os.remove(result_path)

    return _record_from_result(
        name,
        tier,
        child_result,
        wall_s,
        proc.returncode,
        backend,
        call_shape,
        feasible_mode=feasible_mode,
        preset=preset,
        config=config,
    )


def _build_env(cbwr: bool) -> dict:
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    if cbwr:
        env["MKL_CBWR"] = "AUTO,STRICT"
    return env


def _print_table(records: list, out_path: Path) -> None:
    if not records:
        print("No records to report.")
        return

    col = max(len(r["problem"]) for r in records) + 2
    status_col = max([len("status")] + [len(r["status"]) for r in records]) + 2
    print(f"Ran {len(records)} corpus record(s)  ->  {out_path}\n" + "=" * 78)
    print(
        f"  {'problem'.ljust(col)}{'tier':<12}{'backend':<9}"
        f"{'status'.ljust(status_col)}"
        f"{'iters':>7}{'wall_s':>9}{'objective':>16}"
    )
    for r in records:
        obj = "None" if r["objective"] is None else f"{r['objective']:.6g}"
        print(
            f"  {r['problem'].ljust(col)}{r['tier']:<12}{r['backend']:<9}"
            f"{r['status'].ljust(status_col)}"
            f"{r['iterations']:>7}{r['wall_s']:>9.2f}{obj:>16}"
        )

    counts: dict = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("\n" + "=" * 78)
    print("Summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


# ---------------------------------------------------------------------------
# --diff mode
# ---------------------------------------------------------------------------


def _load_jsonl(path: str) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                # Recorded files use the old backend name "psiopt"; a missing
                # backend means the same thing.
                if record.get("backend") in (None, "psiopt"):
                    record["backend"] = "ipm"
                    record["_old_backend"] = True
                records.append(record)
    return records


def _group_last_per_problem(records: list) -> dict:
    # Later repeats overwrite earlier ones: the diff compares each file's
    # most recently recorded run per problem.
    grouped = {}
    for r in records:
        grouped[r["problem"]] = r
    return grouped


_RETRY_CACHE: dict = {}


def _problem_has_feasibility_retry(name: str) -> bool:
    if name in _RETRY_CACHE:
        return _RETRY_CACHE[name]
    try:
        module = importlib.import_module(f"problems.{name}")
        has_retry = bool(getattr(module, "SOLVE_CALL", {}).get("feasible_fallback"))
    except Exception:
        has_retry = False
    _RETRY_CACHE[name] = has_retry
    return has_retry


def _old_record_may_be_retry(record: dict, name: str) -> bool:
    return (
        record.get("_old_backend", False)
        and "fallback_status" not in record
        and _problem_has_feasibility_retry(name)
    )


def _objective_changed(ra: dict, rb: dict) -> bool:
    oa, ob = ra.get("objective"), rb.get("objective")
    if not (
        isinstance(oa, (int, float))
        and isinstance(ob, (int, float))
        and math.isfinite(oa)
        and math.isfinite(ob)
    ):
        return False
    diff = abs(ob - oa)
    if abs(oa) < 1:
        return diff > 1e-4
    return diff / abs(oa) > 1e-4


def _print_diff(path_a: str, path_b: str) -> None:
    a = _group_last_per_problem(_load_jsonl(path_a))
    b = _group_last_per_problem(_load_jsonl(path_b))
    names = sorted(set(a) | set(b))
    col = max((len(n) for n in names), default=8) + 2

    print(f"Diff: {path_a}  ->  {path_b}\n" + "=" * 78)
    print(
        f"  {'problem'.ljust(col)}{'backend (a -> b)':<20}"
        f"{'status (a -> b)':<28}{'iterations (a -> b)'}"
    )

    unchanged = changed = changed_objective = 0
    improved = regressed = only_a = only_b = not_comparable = 0
    for name in names:
        ra, rb = a.get(name), b.get(name)
        if ra is None:
            only_b += 1
            annotations = []
            if _old_record_may_be_retry(rb, name):
                annotations.append("new status may be the retry's")
            extra = "  " + "; ".join(annotations) if annotations else ""
            print(f"  {name.ljust(col)}{'':<20}{'(missing) -> ' + rb['status']}{extra}")
            continue
        if rb is None:
            only_a += 1
            annotations = []
            if _old_record_may_be_retry(ra, name):
                annotations.append("old status may be the retry's")
            extra = "  " + "; ".join(annotations) if annotations else ""
            print(f"  {name.ljust(col)}{'':<20}{ra['status'] + ' -> (missing)'}{extra}")
            continue

        ba, bb = ra["backend"], rb["backend"]
        backend_str = f"{ba} -> {bb}" if ba != bb else ba

        sa, sb = ra["status"], rb["status"]
        ia, ib = ra["iterations"], rb["iterations"]
        delta_str = f"{ia} -> {ib}"
        if ia >= 0 and ib >= 0:
            delta_str += f" ({ib - ia:+d})"

        annotations = []
        old_may_be_retry = _old_record_may_be_retry(ra, name)
        new_may_be_retry = _old_record_may_be_retry(rb, name)
        if old_may_be_retry or new_may_be_retry:
            not_comparable += 1
            annotations.append("not comparable")
        else:
            rank_a = _STATUS_RANK.get(sa, 99)
            rank_b = _STATUS_RANK.get(sb, 99)
            if sa == sb:
                unchanged += 1
                if sa == "converged" and _objective_changed(ra, rb):
                    changed_objective += 1
                    annotations.append("changed objective")
            elif rank_a == rank_b:
                if sa in _FAILED_GROUP and sb in _FAILED_GROUP:
                    changed += 1
                    annotations.append("changed")
                else:
                    unchanged += 1
            elif rank_b < rank_a:
                improved += 1
            else:
                regressed += 1

        if old_may_be_retry:
            annotations.append("old status may be the retry's")
        if new_may_be_retry:
            annotations.append("new status may be the retry's")

        status_str = f"{sa} -> {sb}" if sa != sb else sa
        extra = "  " + "; ".join(annotations) if annotations else ""
        print(f"  {name.ljust(col)}{backend_str:<20}{status_str:<28}{delta_str}{extra}")

    print("\n" + "=" * 78)
    print(
        f"Summary: {len(names)} problem(s); {unchanged} unchanged, {changed} changed, "
        f"{changed_objective} changed objective, {improved} improved, "
        f"{regressed} regressed, {only_a} only-in-a, {only_b} only-in-b"
    )
    print(f"not comparable: {not_comparable}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL path.")
    parser.add_argument(
        "--backend",
        choices=("ipm", "sqp", "ipopt"),
        default="ipm",
        help="Solver backend to drive every selected problem through "
        "(default: ipm). ipm and sqp build the corresponding engine and set "
        "its options; ipopt requires a Tycho build configured with "
        "-DENABLE_IPOPT=ON and takes string options.",
    )
    parser.add_argument(
        "--call-shape",
        choices=("module", "optimize"),
        default="module",
        help="How to invoke each problem: 'module' runs the module's declared "
        "SOLVE_CALL (default); 'optimize' always runs a single Optimal-mode "
        "solve() call instead.",
    )
    parser.add_argument(
        "--config",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="KEY=VALUE pairs: on ipm and sqp parsed as int, float, bool "
        "('true'/'false'), or text and set with engine.options[key] = value "
        "in the child; on ipopt populate the IpoptSolver engine's .options "
        "dict verbatim as strings.",
    )
    parser.add_argument(
        "--preset",
        default=None,
        metavar="NAME",
        help="Named engine configuration for the ipm backend only. Applied "
        "before the problem's options and --config.",
    )
    parser.add_argument(
        "--filter",
        default="",
        metavar="SUBSTRING",
        help="Only run problems whose module name contains SUBSTRING.",
    )
    parser.add_argument(
        "--cbwr",
        action="store_true",
        help="Set MKL_CBWR=AUTO,STRICT in the child environment.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Run every selected problem this many times (default: 1).",
    )
    parser.add_argument(
        "--diff",
        nargs=2,
        default=None,
        metavar=("A.jsonl", "B.jsonl"),
        help=(
            "Print a status/iteration/objective diff between two recorded JSONL "
            "files and exit."
        ),
    )
    # Private child-mode flags: this file is its own subprocess entry point.
    parser.add_argument("--_child", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_config", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_result-file", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_backend", default="ipm", help=argparse.SUPPRESS)
    parser.add_argument("--_call-shape", default="module", help=argparse.SUPPRESS)
    parser.add_argument("--_preset", default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def _check_ipopt_available() -> None:
    """Parent-side fast-fail for --backend ipopt: don't spawn 17 doomed children."""
    import tychopy.solvers as solvs

    if not solvs.ipopt_available():
        raise SystemExit(
            "--backend ipopt requires a Tycho build configured with "
            "-DENABLE_IPOPT=ON (tychopy.solvers.ipopt_available() is False "
            "in this environment)."
        )


def main() -> None:
    args = _parse_args()

    if args._child:
        config = json.loads(args._config) if args._config else {}
        sys.exit(
            _run_child(
                args._child,
                config,
                args._result_file,
                args._backend,
                args._call_shape,
                args._preset,
            )
        )

    if args.diff is not None:
        _print_diff(args.diff[0], args.diff[1])
        return

    if args.preset is not None and args.backend != "ipm":
        raise SystemExit("--preset is only allowed with --backend ipm.")

    if args.backend == "ipopt":
        _check_ipopt_available()

    registry = _import_registry()
    config = _parse_config_args(args.config, verbatim=(args.backend == "ipopt"))
    names = [n for n in registry.ALL_PROBLEMS if args.filter in n]
    if not names:
        print(f"No corpus problems match filter {args.filter!r}.")
        sys.exit(1)

    env = _build_env(args.cbwr)

    records = []
    for name in names:
        mod = importlib.import_module(f"problems.{name}")
        tier = mod.TIER
        timeout = mod.TIMEOUT
        feasible_mode = (
            args.call_shape == "module"
            and args.backend != "ipopt"
            and str(mod.SOLVE_CALL.get("mode", "optimal")).lower() == "feasible"
        )
        for _ in range(args.repeat):
            records.append(
                _score_one(
                    name,
                    tier,
                    timeout,
                    config,
                    env,
                    args.backend,
                    args.call_shape,
                    feasible_mode=feasible_mode,
                    preset=args.preset,
                )
            )

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    _print_table(records, out_path)


if __name__ == "__main__":
    main()
