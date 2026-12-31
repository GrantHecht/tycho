"""The EngineOptions view: typed reads and writes, refusals, updates,
metadata, lifetime, isolation, and options taking effect on a re-solve."""

import gc

import _tychopy
import numpy as np
import pytest

import tychopy.solvers as solvs
import tychopy.vector_functions as vf
from tychopy.vector_functions import Arguments as Args

ENGINES = ("IPM", "SqpSolver")
IPM_PRESETS = ("classic", "filter_l1", "soc_recovery_l1", "soc_proximal", "merit_l1")


def _engine(name, options=None):
    if options is None:
        options = {"common.verbosity": "kSilent"}
        if name == "IPM":
            options["common.threads"] = 8
    return getattr(solvs, name)(options)


def _rosenbrock_problem():
    prob = solvs.OptimizationProblem()
    prob.set_vars([-1.0, -1.0])
    xy = Args(2)
    x, y = xy[0], xy[1]
    prob.add_objective((1 - x) ** 2 + 100 * (y - x**2) ** 2, [0, 1])
    prob.add_inequal_con(Args(2).squared_norm() - 2.0, [0, 1])
    return prob


@pytest.mark.parametrize("engine_name", ENGINES)
def test_every_option_reads_and_round_trips(engine_name):
    options = _engine(engine_name).options
    before = options.to_dict()
    changed = 0
    for name in options.keys():
        value = options[name]
        if isinstance(value, bool):
            try:
                options[name] = not value
            except ValueError:
                assert options[name] is value
                continue
            assert options[name] is (not value)
            options[name] = value
            assert options[name] is value
            changed += 1
        elif isinstance(value, int):
            try:
                options[name] = value + 1
            except ValueError:
                assert options[name] == value
            else:
                assert options[name] == value + 1
                options[name] = value
                assert options[name] == value
                changed += 1
        elif isinstance(value, float):
            option_changed = False
            for candidate in (value + 1, value * 0.5):
                try:
                    options[name] = candidate
                except ValueError:
                    assert options[name] == value
                    continue
                assert options[name] == candidate
                options[name] = value
                assert options[name] == value
                if candidate != value:
                    option_changed = True
            if option_changed:
                changed += 1
        else:
            try:
                options[name] = value
            except ValueError:
                assert options[name] == value
                continue
            assert options[name] == value
    assert changed >= 20, f"{engine_name}: only {changed} options changed"
    assert options.to_dict() == before


@pytest.mark.parametrize("engine_name", ENGINES)
def test_max_iterations_accepts_python_and_numpy_integers(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 10
    options["common.max_iterations"] = 7
    assert options["common.max_iterations"] == 7
    options["common.max_iterations"] = 10
    options["common.max_iterations"] = np.int64(7)
    assert options["common.max_iterations"] == 7


@pytest.mark.parametrize("engine_name", ENGINES)
def test_optimality_tol_accepts_float_and_int(engine_name):
    options = _engine(engine_name).options
    options["common.optimality_tol"] = np.float64(1e-7)
    assert options["common.optimality_tol"] == pytest.approx(1e-7)
    options["common.optimality_tol"] = 1
    assert options["common.optimality_tol"] == 1.0


def test_acceptance_mode_takes_enumerator_name():
    options = solvs.IPM({"common.verbosity": "kSilent"}).options
    options["advanced.barrier_governor_mode"] = "kMonitored"
    options["advanced.never_monotone"] = False
    options["advanced.acceptance_mode"] = "kFunnel"
    assert options["advanced.acceptance_mode"] == "kFunnel"
    with pytest.raises(ValueError):
        options["advanced.acceptance_mode"] = "kBogus"
    assert options["advanced.acceptance_mode"] == "kFunnel"


@pytest.mark.parametrize("engine_name", ENGINES)
def test_unknown_option_raises_key_error_naming_it(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 42
    unknown = "common.not_a_real_option"
    with pytest.raises(KeyError) as exc:
        options[unknown] = 1
    assert unknown in str(exc.value)
    assert options["common.max_iterations"] == 42


@pytest.mark.parametrize("engine_name", ENGINES)
def test_string_for_integer_option_raises_type_error(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 42
    with pytest.raises(TypeError):
        options["common.max_iterations"] = "seven"
    assert options["common.max_iterations"] == 42


@pytest.mark.parametrize("engine_name", ENGINES)
def test_bool_for_integer_option_raises_type_error(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 42
    with pytest.raises(TypeError):
        options["common.max_iterations"] = True
    assert options["common.max_iterations"] == 42


@pytest.mark.parametrize("engine_name", ENGINES)
def test_negative_max_iterations_raises_value_error(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 42
    with pytest.raises(ValueError):
        options["common.max_iterations"] = -1
    assert options["common.max_iterations"] == 42


@pytest.mark.parametrize("engine_name", ENGINES)
def test_update_with_one_bad_entry_leaves_both_unchanged(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 42
    options["common.optimality_tol"] = 1e-5
    before = options.to_dict()
    with pytest.raises(ValueError):
        options.update(
            {
                "common.max_iterations": 7,
                "common.optimality_tol": -1.0,
            }
        )
    assert options.to_dict() == before


@pytest.mark.parametrize("engine_name", ENGINES)
def test_optional_time_limit_reads_none_and_round_trips(engine_name):
    options = _engine(engine_name).options
    assert options["common.time_limit_seconds"] is None
    options["common.time_limit_seconds"] = 0.5
    assert options["common.time_limit_seconds"] == pytest.approx(0.5)
    options["common.time_limit_seconds"] = None
    assert options["common.time_limit_seconds"] is None


_EXPERIMENTAL_BOOLEANS = {
    "IPM": ("experimental.ipm.monotone_barrier", True),
    "SqpSolver": ("experimental.qp.stationarity_witness_reading", False),
}


def _experimental_boolean(engine_name):
    """Name and default of this engine's boolean experimental option."""
    return _EXPERIMENTAL_BOOLEANS[engine_name]


@pytest.mark.parametrize("engine_name", ENGINES)
def test_experimental_boolean_can_be_set_and_unset(engine_name):
    options = _engine(engine_name).options
    name, default = _experimental_boolean(engine_name)
    assert options[name] is None
    options[name] = not default
    assert options[name] is (not default)
    options[name] = None
    assert options[name] is None
    assert options.changed() == {}


@pytest.mark.parametrize("engine_name", ENGINES)
def test_experimental_option_set_to_its_default_counts_as_set(engine_name):
    options = _engine(engine_name).options
    unset = _engine(engine_name).options
    name, default = _experimental_boolean(engine_name)
    options[name] = default
    assert options.changed() == {name: default}
    assert options != unset
    options[name] = None
    assert options == unset


@pytest.mark.parametrize("preset", IPM_PRESETS)
def test_preset_options_round_trip_through_a_dict(preset):
    first = solvs.IPM({"common.verbosity": "kSilent"}, preset=preset).options
    second = solvs.IPM(first.to_dict()).options
    assert second == first
    assert second.changed() == first.changed()


@pytest.mark.parametrize(
    "engine_name, name",
    [
        ("IPM", "experimental.ipm.not_a_real_option"),
        ("SqpSolver", "experimental.sqp.not_a_real_option"),
        ("IPM", "experimental.sqp.active_set_kernel"),
        ("SqpSolver", "experimental.ipm.step_residual_test"),
        ("SqpSolver", "advanced.acceptance_mode"),
    ],
)
def test_name_the_engine_does_not_have_raises_key_error(engine_name, name):
    options = _engine(engine_name).options
    assert name not in options
    with pytest.raises(KeyError) as read:
        options[name]
    assert name in str(read.value)
    with pytest.raises(KeyError) as write:
        options[name] = True
    assert name in str(write.value)
    with pytest.raises(KeyError):
        options[name] = None


def test_phases_is_refused_and_points_to_the_solve_arguments():
    options = solvs.IPM({"common.verbosity": "kSilent"}).options
    assert "phases" not in options.keys()
    assert "phases" not in options.to_dict()
    with pytest.raises(ValueError) as exc:
        options["phases"] = ["kSolve", "kOptimize"]
    assert "mode=" in str(exc.value)
    assert "presolve=" in str(exc.value)
    with pytest.raises(ValueError):
        solvs.IPM({"phases": ["kSolve"]})


@pytest.mark.parametrize("engine_name", ENGINES)
def test_repr_counts_what_changed_returns(engine_name):
    engine = getattr(solvs, engine_name)()
    initial = len(engine.options.changed())
    assert f"({initial} options changed)" in repr(engine)
    engine.options["common.max_iterations"] = 7
    assert len(engine.options.changed()) == initial + 1
    assert f"({initial + 1} options changed)" in repr(engine)


@pytest.mark.parametrize("engine_name", ENGINES)
def test_options_cannot_change_while_a_solve_runs(engine_name):
    engine = _engine(engine_name)
    errors = []

    def objective(x):
        if not errors:
            try:
                engine.options["common.max_iterations"] = 7
            except ValueError as error:
                errors.append(str(error))
        return np.array([(x[0] - 1.0) ** 2])

    prob = solvs.OptimizationProblem()
    prob.set_vars([2.0])
    prob.add_objective(vf.PyScalarFunction(1, objective).sf(), [0])
    assert prob.solve(engine).converged()
    assert len(errors) == 1
    assert "inside a solve" in errors[0]
    assert engine.options["common.max_iterations"] == 1000
    engine.options["common.max_iterations"] = 7
    assert engine.options["common.max_iterations"] == 7


@pytest.mark.parametrize("engine_name", ENGINES)
def test_describe_contains_name_and_default(engine_name):
    options = _engine(engine_name).options
    text = options.describe("common.max_iterations")
    assert "common.max_iterations" in text
    assert "1000" in text


@pytest.mark.parametrize("engine_name", ENGINES)
def test_changed_reports_tycho_verbosity_default(engine_name):
    options = getattr(solvs, engine_name)().options
    expected = {"common.verbosity": "kIterations"}
    if engine_name == "IPM" and options["common.threads"] != 8:
        expected["common.threads"] = options["common.threads"]
    assert options.changed() == expected


@pytest.mark.parametrize("engine_name", ENGINES)
def test_changed_is_empty_for_quiet_default(engine_name):
    options = _engine(engine_name).options
    assert options.changed() == {}


@pytest.mark.parametrize("engine_name", ENGINES)
def test_changed_contains_only_the_changed_option(engine_name):
    options = _engine(engine_name).options
    options["common.max_iterations"] = 7
    assert options.changed() == {"common.max_iterations": 7}


@pytest.mark.parametrize("engine_name", ENGINES)
def test_options_view_keeps_its_engine_alive(engine_name):
    options = getattr(solvs, engine_name)().options
    gc.collect()
    assert options["common.max_iterations"] == 1000


@pytest.mark.parametrize("engine_name", ENGINES)
def test_two_engines_do_not_share_options(engine_name):
    first = getattr(solvs, engine_name)()
    second = getattr(solvs, engine_name)()
    first.options["common.max_iterations"] = 7
    assert first.options["common.max_iterations"] == 7
    assert second.options["common.max_iterations"] == 1000


def test_option_change_takes_effect_on_next_solve():
    prob = _rosenbrock_problem()
    ipm = solvs.IPM({"common.verbosity": "kSilent"})
    ipm.options["common.max_iterations"] = 1
    first = prob.solve(ipm)
    assert first.status == solvs.SolveStatus.kIterationLimit

    prob.set_vars([-1.0, -1.0])
    ipm.options["common.max_iterations"] = 500
    second = prob.solve(ipm)
    assert second.converged()


def test_default_threads_is_at_most_the_core_count():
    expected = min(8, _tychopy.utils.get_core_count())
    assert solvs.IPM().options["common.threads"] == expected


@pytest.mark.parametrize("preset", IPM_PRESETS)
def test_preset_keeps_default_threads(preset):
    default = solvs.IPM().options["common.threads"]
    assert solvs.IPM(preset=preset).options["common.threads"] == default


@pytest.mark.parametrize("preset", (None, *IPM_PRESETS))
def test_thread_count_in_options_overrides_default(preset):
    ipm = solvs.IPM({"common.threads": 11}, preset=preset)
    assert ipm.options["common.threads"] == 11


@pytest.mark.parametrize("preset", IPM_PRESETS)
def test_every_preset_solves(preset):
    ipm = solvs.IPM({"common.verbosity": "kSilent"}, preset=preset)
    assert _rosenbrock_problem().solve(ipm).converged()


def test_unknown_preset_raises_value_error_listing_the_presets():
    with pytest.raises(ValueError) as exc:
        solvs.IPM(preset="not_a_preset")
    for preset in IPM_PRESETS:
        assert preset in str(exc.value)


def test_solve_does_not_write_violation_limit_factor_into_options():
    prob = _rosenbrock_problem()
    ipm = solvs.IPM({"common.verbosity": "kSilent"})
    assert prob.solve(ipm).converged()
    assert ipm.options["experimental.ipm.violation_limit_factor"] is None


def test_classic_preset_refuses_violation_limit_factor_when_set():
    ipm = solvs.IPM({"common.verbosity": "kSilent"}, preset="classic")
    with pytest.raises(ValueError, match="violation_limit_factor"):
        ipm.options["experimental.ipm.violation_limit_factor"] = 1e4
    assert ipm.options["experimental.ipm.violation_limit_factor"] is None
    with pytest.raises(ValueError, match="violation_limit_factor"):
        solvs.IPM({"experimental.ipm.violation_limit_factor": 1e4}, preset="classic")


def test_trial_evaluation_failure_is_counted_on_the_stage():
    start = 2.0
    failed = [False]

    def objective(x):
        if not failed[0] and abs(x[0] - start) > 1e-4:
            failed[0] = True
            return np.array([np.nan])
        return np.array([(x[0] - 1.0) ** 2])

    prob = solvs.OptimizationProblem()
    prob.set_vars([start])
    prob.add_objective(vf.PyScalarFunction(1, objective).sf(), [0])
    result = prob.solve(solvs.IPM({"common.verbosity": "kSilent"}))

    assert failed[0]
    assert result.converged()
    stage = result.stages[0]
    assert stage.engine_details["evaluation_errors"] >= 1
    assert stage.engine_notes["last_evaluation_error"]
