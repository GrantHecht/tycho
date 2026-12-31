"""Shared solve driver for corpus problem modules.

A problem module provides ``TIER``, ``TIMEOUT``, ``SOLVE_CALL``, and
``build() -> problem`` (fully constructed, unsolved). It may also define:

- ``NOTES`` -- a static note string.
- ``POST_SOLVE(prob) -> str`` -- a hook called after an ipm/sqp-backend solve
  to compute notes that depend on post-solve state.
- ``OPTIONS`` -- a dict of engine option names to values, applied before the
  harness's own ``configure`` callback.

``SOLVE_CALL`` is a plain kwargs dict for ``prob.solve(engine, **SOLVE_CALL)``.
``presolve``/``polish``/``warm`` forward straight through to ``solve()``.
``feasible_fallback`` is consumed by the driver: when true and the first
result's status is not exactly ``SolveStatus.kOptimal``, the driver runs a
second ``solve(engine, mode="feasible", warm=result)``. The record keeps the
first solve's status and metrics; the retry's solve status is reported in
``fallback_status`` (``"error"`` when the retry raises, with the exception's
type and text in ``notes``) and the retry note states how both solves ended.

The driver builds the engine, applies configuration, dispatches the selected
backend, and normalizes the result dict.

Backend semantics:

- ``ipm`` and ``sqp`` share one branch and differ only in the engine built
  (``IPM`` or ``SQP``). On ``ipm``, ``preset`` is passed to the
  ``IpmSolver`` constructor, so it replaces the defaults before any option
  overrides. Every entry of ``module.OPTIONS`` whose name is in
  ``engine.options.keys()`` is assigned with ``engine.options[name] = value``;
  names the engine does not have are collected in the notes. Then
  ``configure(engine)`` runs, so command-line overrides win. ``call_shape``
  ``"module"`` runs the module's declared ``SOLVE_CALL``; ``"optimize"`` always
  runs a single ``{"mode": "optimal"}`` call instead. The ``sqp`` engine has
  no feasibility mode, so ``presolve`` is not passed and the feasibility retry
  is not run; the notes say so.
- ``ipopt`` constructs an ``IpoptSolver`` engine, forwards ``backend_options``
  into its ``.options`` dict, and always runs one ``prob.solve(engine)``.
  ``OPTIONS`` and ``configure`` are not used; ``SOLVE_CALL`` and ``call_shape``
  are recorded in the notes instead.

Every backend returns ``solve_status`` (the optimality solve's status name),
``fallback_status`` (the retry's status name, ``"error"`` when it raised, or
None when there was no retry), ``stop_reason`` (its stop-reason name),
``message``, ``objective`` (None when not finite), ``iterations`` (the sum of
``stage.iterations`` over all stages of the optimality solve), ``notes``,
``backend``, and ``call_shape``.
"""

import math

import tychopy.solvers as solvs


def _dispatch_solve(prob, engine, solve_call, allow_feasible_retry=True):
    """Run a problem's solves per its SOLVE_CALL and return the results.

    ``presolve``/``polish``/``warm`` forward straight to ``solve()``.
    ``feasible_fallback`` retries with ``mode="feasible"`` only when the main
    call's status is not exactly ``SolveStatus.kOptimal``. The retry passes
    ``warm=result``. When ``allow_feasible_retry`` is false, the retry is not
    run. A retry that raises is returned as ``retry_error`` with the main
    result left as the only result.
    """
    call = dict(solve_call)
    feasible_fallback = call.pop("feasible_fallback", False)
    results = [prob.solve(engine, **call)]
    retry_error = None
    if (
        allow_feasible_retry
        and feasible_fallback
        and results[0].status != solvs.SolveStatus.kOptimal
    ):
        try:
            results.append(prob.solve(engine, mode="feasible", warm=results[0]))
        except Exception as error:
            retry_error = error
    return results, retry_error


def run(
    module,
    configure,
    backend="ipm",
    backend_options=None,
    call_shape="module",
    preset=None,
):
    """Build, configure, solve, and normalize the result for one problem module.

    ``call_shape`` selects which solve the ipm/sqp backends run: ``"module"``
    runs the module's declared ``SOLVE_CALL``; ``"optimize"`` always runs a
    single Optimal-mode solve instead. ``backend_options`` populates the ipopt
    engine's ``.options`` dict. ``preset`` names an ``IpmSolver`` preset on the
    ipm backend; it is applied before ``module.OPTIONS`` and ``configure``.

    Returns ``{"solve_status", "fallback_status", "stop_reason", "message",
    "objective", "iterations", "notes", "backend", "call_shape"}``.
    """
    prob = module.build()
    fallback_status = None

    if preset is not None and backend != "ipm":
        raise ValueError("preset is only supported for the ipm backend")

    if backend in ("ipm", "sqp"):
        engine = solvs.IpmSolver(preset=preset) if backend == "ipm" else solvs.SQP()
        module_options = getattr(module, "OPTIONS", {})
        available = set(engine.options.keys())
        unsupported = []
        for name, value in module_options.items():
            if name in available:
                engine.options[name] = value
            else:
                unsupported.append(name)
        configure(engine)

        solve_call = (
            {"mode": "optimal"} if call_shape == "optimize" else module.SOLVE_CALL
        )
        is_sqp = backend == "sqp"
        if is_sqp:
            solve_call = {
                key: value for key, value in solve_call.items() if key != "presolve"
            }
        results, retry_error = _dispatch_solve(
            prob, engine, solve_call, allow_feasible_retry=not is_sqp
        )

        post_solve = getattr(module, "POST_SOLVE", None)
        notes = (
            post_solve(prob) if post_solve is not None else getattr(module, "NOTES", "")
        )
        if unsupported:
            unsupported_note = "not options of this engine: " + ", ".join(unsupported)
            notes = f"{notes}; {unsupported_note}" if notes else unsupported_note

        last = results[0]
        iterations = sum(stage.iterations for stage in last.stages)
        if retry_error is not None:
            fallback_status = "error"
            retry_note = (
                "feasibility retry after the optimality solve ended with "
                f"{last.status.name} raised {type(retry_error).__name__}: "
                f"{retry_error}; the retry ended with error."
            )
        elif len(results) > 1:
            fallback_status = results[1].status.name
            retry_note = (
                "feasibility retry after the optimality solve ended with "
                f"{last.status.name}; the retry ended with {fallback_status}."
            )
        if retry_error is not None or len(results) > 1:
            notes = f"{notes}; {retry_note}" if notes else retry_note
        if is_sqp:
            sqp_note = (
                "sqp backend has no feasibility mode: presolve is not passed "
                "and the feasibility retry is not run."
            )
            notes = f"{notes}; {sqp_note}" if notes else sqp_note
    elif backend == "ipopt":
        if not solvs.ipopt_available():
            raise RuntimeError(
                "--backend ipopt requires a Tycho build configured with -DENABLE_IPOPT=ON"
            )
        engine = solvs.IpoptSolver()
        engine.options = dict(backend_options or {})
        last = prob.solve(engine)
        iterations = sum(stage.iterations for stage in last.stages)

        module_notes = getattr(module, "NOTES", "")
        ipopt_notes = (
            f"ipopt backend: single-solve mapping of SOLVE_CALL="
            f"{module.SOLVE_CALL!r} (call_shape={call_shape!r} — always a "
            f"single solve on this backend)"
        )
        notes = f"{module_notes}; {ipopt_notes}" if module_notes else ipopt_notes
    else:
        raise ValueError(f"unknown backend: {backend!r}")

    objective = last.objective()
    if not math.isfinite(objective):
        objective = None

    return {
        "solve_status": last.status.name,
        "fallback_status": fallback_status,
        "stop_reason": last.stop_reason.name,
        "message": last.message,
        "objective": objective,
        "iterations": iterations,
        "notes": notes,
        "backend": backend,
        "call_shape": call_shape,
    }
