"""Solvers, problems, options and results."""

from collections.abc import Callable, Mapping, Sequence
import enum
from typing import Callable, overload

import numpy

import _tychopy.vector_functions


class Mode(enum.Enum):
    """
    Which objective a solve() call pursued: drive to optimality, or only to feasibility.
    """

    Optimal = 0

    Feasible = 1

class SolveStatus(enum.Enum):
    """
    The verdict on a whole solve. kOptimal and kAcceptable are the two that mean the answer can be used.
    """

    kOptimal = 0
    """Converged to the requested tolerances."""

    kAcceptable = 1
    """Met the acceptable tolerance ladder; still a usable answer."""

    kIterationLimit = 2
    """Reached the major-iteration cap."""

    kInfeasible = 3
    """Stopped at a point that still violates the constraints."""

    kStalled = 4
    """Stopped making progress."""

    kDiverging = 5
    """The iteration diverged."""

    kNumericalError = 6
    """Stopped on a numerical failure or non-finite value."""

    kInterrupted = 8
    """A callback, stop request, or exception ended the solve."""

    kWorkLimit = 9
    """Reached a deterministic work ceiling."""

    kTimeLimit = 10
    """Reached the wall-clock time limit."""

class StopReason(enum.Enum):
    """
    Why a solve ended, beside its status. kNone means the status names the cause on its own.
    """

    kNone = 0
    """The status names the cause on its own."""

    kCallbackStop = 1
    """The per-iteration callback asked to stop."""

    kStopRequested = 2
    """The solve's stop token was signalled."""

    kException = 3
    """An exception escaped the solve."""

    kNonFiniteStart = 4
    """
    The start point evaluated to a non-finite value, or the function reported that it cannot be evaluated at the start point.
    """

    kNonFiniteIterate = 5
    """An iterate evaluated to a non-finite value or threw."""

    kEvaluationFailure = 6
    """Every trial evaluation of an iteration failed."""

    kStageStalled = 7
    """A stage of the interior-point iteration stopped making progress."""

    kRestorationLocallyInfeasible = 8
    """Feasibility restoration ended at a point that is still infeasible."""

    kSubproblemFailure = 9
    """The QP subproblem failed and no retry was left."""

    kRestorationRefused = 10
    """Feasibility restoration was requested but could not be served."""

    kRestorationNonFinite = 11
    """Restoration ended at a point where the model is not finite."""

    kRestorationNoClaim = 12
    """Restoration converged without a usable claim."""

    kRestorationFailed = 13
    """The restoration sub-solve ended with a numerical error."""

    kSubproblemIterationLimit = 14
    """The QP subproblem hit its iteration cap and no retry was left."""

    kTrustRegionFloor = 15
    """The trust-region radius reached its floor."""

    kRestorationStalled = 16
    """The restoration phase stalled."""

    kRestorationSecondOrderRefuted = 17
    """Restoration found a lower-violation point but did not escape to it."""

    kCallerStationarityStalled = 18
    """
    The scaled solve stalled after its caller-unit stationarity guard refused the point.
    """

class DeclarationKey:
    """
    The declared problem's identity stamp a WarmStart was taken under. Engine-independent and treatment-independent by construction -- see hven's structure_identity.h for the exact coverage.
    """

    def __init__(self) -> None: ...

    @property
    def declaration_digest(self) -> int: ...

    @declaration_digest.setter
    def declaration_digest(self, arg: int, /) -> None: ...

    @property
    def bound_digest(self) -> int: ...

    @bound_digest.setter
    def bound_digest(self, arg: int, /) -> None: ...

    def digest(self) -> int:
        """
        The two conjuncts folded into one value, for diagnostics. Comparing folded digests is weaker than comparing keys -- prefer ==.
        """

    def __eq__(self, arg: DeclarationKey, /) -> bool: ...

    def __getstate__(self) -> tuple[int, int]: ...

    def __setstate__(self, arg: tuple[int, int], /) -> None: ...

    __hash__: None = None

class WarmExtension:
    """
    One opaque engine extension carried by a WarmStart: a tag naming the producer and meaning, and payload bytes only that producer interprets.
    """

    def __init__(self, tag: str, payload: bytes) -> None: ...

    @property
    def tag(self) -> str: ...

    @tag.setter
    def tag(self, arg: str, /) -> None: ...

    @property
    def payload(self) -> bytes: ...

    @payload.setter
    def payload(self, arg: bytes, /) -> None: ...

    def __eq__(self, arg: WarmExtension, /) -> bool: ...

    def __getstate__(self) -> tuple[str, bytes]: ...

    def __setstate__(self, arg: tuple[str, bytes], /) -> None: ...

    __hash__: None = None

class WarmStart:
    """
    The warm-start currency: made by a solve and passed back with warm=. x is the point, z the bound multipliers (lower minus upper); the row multipliers are inside and are read from the SolveResult that carried it.
    """

    def __init__(self) -> None: ...

    @property
    def x(self) -> numpy.ndarray:
        """The primal point, declared width. A fresh copy on every access."""

    @property
    def z(self) -> numpy.ndarray:
        """
        The bound multipliers z = zL - zU, declared width. A fresh copy on every access.
        """

    @property
    def key(self) -> DeclarationKey:
        """
        The DeclarationKey this value was taken under. A fresh copy on every access.
        """

    @property
    def extensions(self) -> list[WarmExtension]:
        """
        The opaque engine extensions the value carries. A fresh copy on every access.
        """

    def empty(self) -> bool:
        """True when all four blocks are empty."""

    def __eq__(self, arg: WarmStart, /) -> bool: ...

    def __getstate__(self) -> bytes: ...

    def __setstate__(self, arg: bytes, /) -> None: ...

    __hash__: None = None

class StageResult:
    """
    One solver stage's outcome: which stage it was, which engine ran it, and the numbers that describe how it finished.
    """

    def __init__(self) -> None: ...

    @property
    def role(self) -> str:
        """"presolve" | "main" | "polish"."""

    @property
    def engine_name(self) -> str:
        """Engine class name, e.g. "IpmSolver"."""

    @property
    def mode(self) -> Mode:
        """
        Which objective this stage pursued: a presolve stage always runs Mode.Feasible, a polish stage always Mode.Optimal, a main stage whichever mode the call asked for. This is what tells a later solve whether the stage's multipliers price the objective it is about to minimize.
        """

    @property
    def status(self) -> SolveStatus:
        """The verdict on this stage."""

    @property
    def stop_reason(self) -> StopReason:
        """Which exit produced status; kNone where the status says it all."""

    @property
    def message(self) -> str:
        """Why the stage stopped, in one line. For people; never parsed."""

    @property
    def iterations(self) -> int: ...

    @property
    def objective(self) -> float:
        """Caller's scale."""

    @property
    def kkt_residual(self) -> float: ...

    @property
    def eq_violation(self) -> float:
        """Max-norm."""

    @property
    def iq_violation(self) -> float:
        """Max-norm."""

    @property
    def wall_time_s(self) -> float: ...

    @property
    def engine_details(self) -> dict[str, float]:
        """Engine-specific numeric annex, as a plain dict."""

    @property
    def engine_notes(self) -> dict[str, str]:
        """Engine-specific string annex, as a plain dict."""

    def __getstate__(self) -> tuple[str, str, Mode, SolveStatus, StopReason, str, int, float, float, float, float, float, dict[str, float], dict[str, str]]: ...

    def __setstate__(self, arg: tuple[str, str, Mode, SolveStatus, StopReason, str, int, float, float, float, float, float, Mapping[str, float], Mapping[str, str]], /) -> None: ...

class PhaseResult:
    """
    One OCP phase's slice of a solve, keyed the same way as the OCP itself (index == 0 for a single Phase, no OCP). Every field is a snapshot taken at solve time.
    """

    def __init__(self) -> None: ...

    @property
    def index(self) -> int: ...

    @property
    def var_start(self) -> int: ...

    @property
    def var_count(self) -> int: ...

    @property
    def eq_start(self) -> int: ...

    @property
    def eq_count(self) -> int: ...

    @property
    def iq_start(self) -> int: ...

    @property
    def iq_count(self) -> int: ...

    @property
    def eq_lmults(self) -> numpy.ndarray: ...

    @property
    def iq_lmults(self) -> numpy.ndarray: ...

    @property
    def bound_lmults(self) -> numpy.ndarray:
        """Declared-space signed z = zL - zU slice."""

    def __getstate__(self) -> tuple[int, int, int, int, int, int, int, numpy.ndarray, numpy.ndarray, numpy.ndarray]: ...

    def __setstate__(self, arg: tuple[int, int, int, int, int, int, int, numpy.ndarray, numpy.ndarray, numpy.ndarray], /) -> None: ...

class SolveResult:
    """
    What a solve() call hands back: the deciding status, every stage that ran, every OCP phase's slice (empty for a bare VF problem), and the declared-space warm-start currency and multipliers taken from the final deciding stage.
    """

    def __init__(self) -> None: ...

    @property
    def status(self) -> SolveStatus:
        """The deciding verdict, from the last stage."""

    @property
    def stop_reason(self) -> StopReason:
        """The last stage's stop reason: which exit produced status."""

    @property
    def message(self) -> str:
        """The last stage's message, for people to read."""

    @property
    def stages(self) -> list[StageResult]:
        """Run order: presolve?, main, polish?. A fresh copy on every access."""

    @property
    def phases(self) -> list[PhaseResult]:
        """
        Index-keyed like the OCP; empty for a bare VF problem. A fresh copy on every access.
        """

    @property
    def warm(self) -> WarmStart:
        """
        Declared-space payload from the final deciding stage. A fresh copy on every access.
        """

    @property
    def eq_lmults(self) -> numpy.ndarray:
        """
        Deciding stage's equality-row multipliers, declared space. Empty when it reported none. After mode="feasible" they are not the problem's prices. A fresh copy on every access.
        """

    @property
    def iq_lmults(self) -> numpy.ndarray:
        """
        Deciding stage's inequality-row multipliers, declared space. Empty when it reported none. After mode="feasible" they are not the problem's prices. A fresh copy on every access.
        """

    @property
    def bound_lmults(self) -> numpy.ndarray:
        """
        Deciding stage's bound multipliers z = zL - zU, declared space. Empty when it reported none. After mode="feasible" they are not the problem's prices. A fresh copy on every access.
        """

    @property
    def structure_key(self) -> DeclarationKey:
        """The declaration-identity stamp warm was taken under."""

    def converged(self) -> bool:
        """
        True for kOptimal or kAcceptable -- kAcceptable is convergence to the acceptable tolerance ladder, still a caller-usable answer.
        """

    def __bool__(self) -> bool: ...

    def objective(self) -> float: ...

    def iterations(self) -> int: ...

    def __getstate__(self) -> tuple[SolveStatus, list[StageResult], list[PhaseResult], WarmStart, numpy.ndarray, numpy.ndarray, numpy.ndarray, DeclarationKey]: ...

    def __setstate__(self, arg: tuple[SolveStatus, Sequence[StageResult], Sequence[PhaseResult], WarmStart, numpy.ndarray, numpy.ndarray, numpy.ndarray, DeclarationKey], /) -> None: ...

class EngineOptions:
    """
    Python's view of one engine's options, addressed by hven's own names::

        ipm.options["common.max_iterations"] = 200
        ipm.options.update({"common.optimality_tol": 1e-8,
                            "advanced.acceptance_mode": "kFunnel"})

    Option names, defaults and limits are hven's. Experimental options
    (``experimental.``) can change in any hven release. An experimental option that
    is not set reads as None: its value then depends on the other options, and
    ``describe()`` shows its default. At the start of an interior-point solve Tycho
    gives hven the value 1.1 for experimental.ipm.violation_limit_factor where it
    is unset and the search is not the classic one; describe() shows hven's own
    default.
    """

    def __getitem__(self, name: str) -> object:
        """
        Read one option by hven's name.

        Returns the value as the matching Python type, and None for an experimental
        option that is not set. An unknown name raises KeyError, a callback option
        TypeError.
        """

    def __setitem__(self, name: str, value: object | None) -> None:
        """
        Set one option by hven's name.

        The value is applied to a copy, validated, and only then assigned; a rejected
        value leaves the options unchanged. None unsets an experimental option. An
        unknown name raises KeyError. Raises ValueError while a solve runs on this
        engine.
        """

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is one of ``keys()``."""

    def __len__(self) -> int:
        """Number of named options, excluding callback fields."""

    def __iter__(self) -> object:
        """Iterate over option names in hven's order, excluding callback fields."""

    def keys(self) -> list:
        """
        List of option names in hven's order.

        Left out are the callback fields and ``phases``, which every solve sets from
        its ``mode`` and ``presolve`` arguments.
        """

    def items(self) -> list:
        """
        List of ``(name, value)`` pairs in hven's order, without callback fields.
        """

    def to_dict(self) -> dict:
        """
        Dict mapping each option name to its current value; callbacks are omitted.

        Passing it to a new engine of the same kind gives that engine the same options.
        """

    def update(self, values: object) -> None:
        """
        Update every entry of a name-to-value dict on a copy and validate once.

        Any failure — an unknown name, a bad value, or a failed validation — leaves
        the options unchanged.
        """

    def describe(self, name: str) -> str:
        """
        Human-readable OptionInfo for ``name``.

        Includes the name, type, default, accepted values, stability tier and full text.
        """

    def changed(self) -> dict:
        """
        Dict of options whose values differ from hven's defaults.

        An experimental option is listed when it is set, also when its value is the
        default.
        """

    def __repr__(self) -> str:
        """hven's dump_options text for the current options."""

    def __eq__(self, other: EngineOptions) -> bool:
        """
        Equal to another view of the same engine kind when all items() are equal.
        """

    __hash__: None = None

class IpmSolver:
    """
    The interior-point engine handle: the options a stage runs under and a live engine that keeps its matrix analysis from one solve to the next.
    """

    def __init__(self, options: object | None = None, preset: str | None = None) -> None:
        """
        Construct an IpmSolver.

        Parameters
        ----------
        options : dict | None, optional
            Option overrides keyed by hven's names. Enum options take the
            enumerator name as a string.
        preset : str | None, optional
            One of "classic", "filter_l1", "soc_recovery_l1", "soc_proximal" and
            "merit_l1". A preset replaces every option except the verbosity
            and the thread count; ``options`` is applied on top of it.
        """

    @property
    def options(self) -> EngineOptions:
        """
        View of this engine's options, addressed by hven's names.

        Reading returns an EngineOptions view that points into this engine and keeps it alive.
        Assigning a dict applies every entry, or none if one of them is refused.

        ``common.time_limit_seconds`` holds for each stage (presolve, main, polish) and
        for each mesh iteration separately, not for the whole solve() call.
        """

    @options.setter
    def options(self, arg: object, /) -> None: ...

    @property
    def name(self) -> str:
        """Engine class name."""

    def __repr__(self) -> str: ...

class SqpSolver:
    """The SQP engine handle: owns the options a stage runs under."""

    def __init__(self, options: object | None = None) -> None:
        """
        Construct an SqpSolver.

        Parameters
        ----------
        options : dict | None, optional
            Option overrides keyed by hven's names. Enum options take the
            enumerator name as a string.
        """

    @property
    def options(self) -> EngineOptions:
        """
        View of this engine's options, addressed by hven's names.

        Reading returns an EngineOptions view that points into this engine and keeps it alive.
        Assigning a dict applies every entry, or none if one of them is refused.

        ``common.time_limit_seconds`` holds for each stage (presolve, main, polish) and
        for each mesh iteration separately, not for the whole solve() call.
        """

    @options.setter
    def options(self, arg: object, /) -> None: ...

    @property
    def name(self) -> str:
        """Engine class name."""

    def __repr__(self) -> str: ...

class IpoptSolver:
    """
    Ipopt as a peer engine handle. Constructible only when the backend is compiled in (ENABLE_IPOPT); otherwise raises RuntimeError.
    """

    def __init__(self) -> None: ...

    @property
    def options(self) -> dict[str, str]:
        """
        String key/value options forwarded verbatim to Ipopt. Reading this attribute returns a copy; assign a whole dict to change it.
        """

    @options.setter
    def options(self, arg: Mapping[str, str], /) -> None: ...

    def __repr__(self) -> str: ...

def ipopt_available() -> bool:
    """True when this build was configured with ENABLE_IPOPT."""

class OptimizationProblemBase:
    @property
    def num_partitions(self) -> int:
        """
        Number of NLP matrix partitions.

        Assignment routes through :meth:`set_num_partitions` and raises
        ``ValueError`` for values < 1. The number of solver threads is an option
        of the engine, ``options["common.threads"]``.
        """

    @num_partitions.setter
    def num_partitions(self, arg: int, /) -> None: ...

    def set_num_partitions(self, num_partitions: int) -> None:
        """
        Set the number of NLP matrix partitions (must be >= 1).

        The number of solver threads is an option of the engine,
        ``options["common.threads"]``.
        """

    def solve(self, engine: object, mode: object = 'optimal', presolve: object | None = False, polish: object | None = None, warm: object | None = None) -> SolveResult:
        """
        Run the engine-driven staged solve: an optional Feasible presolve
        stage, the main stage (``mode``), and an optional Optimal polish stage,
        in that order.

        Parameters
        ----------
        engine : IpmSolver | SqpSolver | IpoptSolver
            The main-stage engine.
        mode : Mode | str, optional
            ``Mode.Optimal``/``"optimal"`` (default) or ``Mode.Feasible``/
            ``"feasible"``.
        presolve : bool | IpmSolver | SqpSolver | IpoptSolver | None, optional
            ``False`` (default) or ``None``: no presolve stage (``None`` is the
            same as ``False``). ``True``: run a Feasible presolve stage on
            ``engine`` itself. An engine instance: run the presolve stage on
            that engine instead (implies presolve).
        polish : IpmSolver | SqpSolver | IpoptSolver | None, optional
            When given, run an Optimal polish stage on this engine after the
            main stage.
        warm : SolveResult | WarmStart | None, optional
            Declared-space warm-start currency seeding the first stage that
            runs. A usable payload's declaration-identity stamp must match the
            current transcription's, or the call raises ValueError naming both.
            A payload that is empty, or that carries a non-finite value in any
            block, is not an error: that stage simply runs cold and records why
            in its ``engine_notes["warm_payload"]``. A ``SolveResult`` whose
            deciding stage ran ``Mode.Feasible`` seeds the primal only -- a
            feasibility stage's multipliers price the feasibility measure it
            minimized, not this call's objective -- and says so in the same
            note. A bare ``WarmStart`` records no mode and is taken as
            given.

        Returns
        -------
        SolveResult
            The deciding status, every stage that ran, every OCP phase's slice,
            and the warm-start currency from the final deciding stage.

        Raises
        ------
        ValueError
            Per the refusal matrix (mode/presolve/polish combinations, a stale
            warm stamp, an engine already solving), for an adaptive-mesh problem
            with an IpoptSolver as the main engine, if ``engine``/``presolve``/
            ``polish``/``mode``/``warm`` is not one of the types listed above,
            or whatever the dispatched engine itself raises for a malformed
            problem.
        """

    def set_jet_job(self, prototype: object, mode: object = 'optimal', presolve: object | None = False, polish: object | None = None, warm: object | None = None) -> None:
        """
        Stage a batched (Jet) solve on this problem.

        jet_run() -- which ``Jet.map`` calls on each pool-worker job -- clones
        ``prototype``, and any staged ``presolve``/``polish`` engine, and runs
        the staged options against the clones; none of the staged engines is
        ever run itself, so several problems in one ``Jet.map`` batch can
        safely share any of them.

        Each clone jet_run() makes of an ``IpmSolver`` or ``SqpSolver`` runs
        with one solver thread and prints nothing (the shared thread pool
        already parallelizes across jobs). To see a problem's iterations, solve
        it alone.

        Parameters
        ----------
        prototype : IpmSolver | SqpSolver | IpoptSolver
            Non-owning; kept alive for as long as this problem is (so a caller
            need not hold its own reference past this call).
        mode : Mode | str, optional
            ``Mode.Optimal``/``"optimal"`` (default) or ``Mode.Feasible``/
            ``"feasible"``.
        presolve : bool | IpmSolver | SqpSolver | IpoptSolver | None, optional
            ``False`` (default) or ``None``: no presolve stage. ``True``: run a
            Feasible presolve stage on a clone of ``prototype``. An engine
            instance: run the presolve stage on a clone of that engine instead
            (implies presolve); kept alive the same way as ``prototype``.
        polish : IpmSolver | SqpSolver | IpoptSolver | None, optional
            When given, run an Optimal polish stage (on a clone) after the main
            stage. Kept alive the same way as ``presolve``.
        warm : SolveResult | WarmStart | None, optional
            Declared-space warm-start currency seeding the first stage that
            runs on every jet_run() call. The payload is copied into this
            problem's own storage at staging time, so (unlike ``prototype``/
            ``presolve``/``polish``) the source object need not be kept alive
            at all past this call. Held to the same rules as :meth:`solve`'s
            own ``warm``, the feasibility-provenance one included: a
            ``SolveResult`` whose deciding stage ran ``Mode.Feasible`` seeds
            the primal only.

        Raises
        ------
        ValueError
            If ``mode=Feasible`` is combined with ``presolve``/``polish``
            (checked eagerly, at this call), or if ``prototype``/``presolve``/
            ``polish``/``mode``/``warm`` is not one of the types listed above.
        """

class Jet:
    @overload
    @staticmethod
    def map(arg: Sequence[OptimizationProblemBase], /) -> list[OptimizationProblemBase]: ...

    @overload
    @staticmethod
    def map(arg0: Callable[[object], OptimizationProblemBase], arg1: Sequence[tuple], /) -> list[OptimizationProblemBase]: ...

    @overload
    @staticmethod
    def map(arg0: Sequence[OptimizationProblemBase], arg1: bool, /) -> list[OptimizationProblemBase]: ...

    @overload
    @staticmethod
    def map(arg0: Callable[[object], OptimizationProblemBase], arg1: Sequence[tuple], arg2: bool, /) -> list[OptimizationProblemBase]: ...

class OptimizationProblem(OptimizationProblemBase):
    def __init__(self) -> None: ...

    def set_vars(self, arg: numpy.ndarray, /) -> None: ...

    def return_vars(self) -> numpy.ndarray: ...

    @overload
    def add_equal_con(self, arg0: _tychopy.vector_functions.VectorFunction, arg1: Sequence[numpy.ndarray], /) -> int: ...

    @overload
    def add_equal_con(self, arg0: _tychopy.vector_functions.VectorFunction, arg1: numpy.ndarray, /) -> int: ...

    @overload
    def add_inequal_con(self, arg0: _tychopy.vector_functions.VectorFunction, arg1: Sequence[numpy.ndarray], /) -> int: ...

    @overload
    def add_inequal_con(self, arg0: _tychopy.vector_functions.VectorFunction, arg1: numpy.ndarray, /) -> int: ...

    @overload
    def add_objective(self, arg0: _tychopy.vector_functions.ScalarFunction, arg1: Sequence[numpy.ndarray], /) -> int: ...

    @overload
    def add_objective(self, arg0: _tychopy.vector_functions.ScalarFunction, arg1: numpy.ndarray, /) -> int: ...
