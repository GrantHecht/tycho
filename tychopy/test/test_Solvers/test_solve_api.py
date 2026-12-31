"""The solve() binding surface: solve(engine, mode=, presolve=, polish=,
warm=), the Mode/SolveResult/StageResult/PhaseResult/WarmStart types and
their pickling, and the IPM/SqpSolver options constructors."""

import pickle

import numpy as np
import pytest

import tychopy.optimal_control as oc
import tychopy.solvers as solvs
import tychopy.vector_functions as vf
from tychopy.vector_functions import Arguments as Args


def _small_problem():
    """A tiny, fast-converging equality-constrained QP: minimize the
    squared distance to (1, 2) subject to lying on the circle of radius 2."""
    prob = solvs.OptimizationProblem()
    prob.set_vars([0.5, 1.7])
    prob.add_objective((Args(2) - [1.0, 2.0]).squared_norm(), [0, 1])
    prob.add_equal_con(Args(2).squared_norm() - 4.0, [0, 1])
    return prob


def _rosenbrock_problem():
    """A harder problem (RosenBrock + disk constraint) that does not converge
    in a handful of iterations from its default start -- used to prove an
    iteration cap actually takes effect."""
    prob = solvs.OptimizationProblem()
    prob.set_vars([-1.0, -1.0])
    xy = Args(2)
    x, y = xy[0], xy[1]
    prob.add_objective((1 - x) ** 2 + 100 * (y - x**2) ** 2, [0, 1])
    prob.add_inequal_con(Args(2).squared_norm() - 2.0, [0, 1])
    return prob


def _quiet_ipm(options=None):
    return solvs.IPM({"common.verbosity": "kSilent", **(options or {})})


class _BoundedControlOde(oc.ODEBase):
    """xdot = u, with the control pushed onto its upper bound."""

    def __init__(self):
        args = oc.ODEArguments(1, 1)
        u = args.u_var(0)
        super().__init__(u, 1, 1)


def _bounded_phase():
    ode = _BoundedControlOde()
    traj_ig = [[0.0, t, 0.0] for t in np.linspace(0.0, 1.0, 20)]
    phase = ode.phase("LGL3", traj_ig, 4)
    phase.add_boundary_value("Front", [0, 1], [0.0, 0.0])
    phase.add_boundary_value("Back", [1], [1.0])
    phase.add_integral_objective((Args(1)[0] - 2.0) ** 2, [2])
    phase.add_lu_var_bound("Path", 2, -1.0, 1.0)
    return phase


# ---------------------------------------------------------------------------
# mode=: enum, string, and unknown-string refusal
# ---------------------------------------------------------------------------


def test_solve_accepts_mode_enum():
    r = _small_problem().solve(_quiet_ipm(), mode=solvs.Mode.Optimal)
    assert r.status == solvs.SolveStatus.kOptimal


@pytest.mark.parametrize("mode_str", ["optimal", "feasible", "Optimal", "FEASIBLE"])
def test_solve_accepts_mode_string(mode_str):
    r = _small_problem().solve(_quiet_ipm(), mode=mode_str)
    assert bool(r)


def test_solve_unknown_mode_string_raises_value_error():
    with pytest.raises(ValueError, match=r'Unknown solve mode "bogus"'):
        _small_problem().solve(_quiet_ipm(), mode="bogus")


def test_solve_bad_mode_type_raises():
    with pytest.raises(ValueError, match="mode:"):
        _small_problem().solve(_quiet_ipm(), mode=3.0)


# ---------------------------------------------------------------------------
# Refusal-matrix messages surface verbatim.
# ---------------------------------------------------------------------------


def test_polish_with_feasible_mode_refused_verbatim():
    with pytest.raises(
        ValueError,
        match=r"^polish= is an optimality refinement; it cannot follow mode=Feasible$",
    ):
        _small_problem().solve(
            _quiet_ipm(), mode=solvs.Mode.Feasible, polish=_quiet_ipm()
        )


def test_presolve_with_feasible_mode_refused_verbatim():
    with pytest.raises(
        ValueError,
        match=r"^presolve= runs a feasibility stage; mode=Feasible already is one$",
    ):
        _small_problem().solve(_quiet_ipm(), mode=solvs.Mode.Feasible, presolve=True)


def test_stale_warm_stamp_refused():
    r1 = _small_problem().solve(_quiet_ipm())

    prob2 = _small_problem()
    prob2.add_inequal_con(Args(2)[0] - 100.0, [0, 1])  # different declared problem
    with pytest.raises(
        ValueError,
        match=r"does not match the current transcription's declaration key",
    ):
        prob2.solve(_quiet_ipm(), warm=r1.warm)


# ---------------------------------------------------------------------------
# bool(result) / result.stages[i].role
# ---------------------------------------------------------------------------


def test_result_bool_reflects_convergence():
    r = _small_problem().solve(_quiet_ipm())
    assert bool(r) is True
    assert r.converged() is True


def test_result_stage_role_and_engine_name():
    r = _small_problem().solve(_quiet_ipm())
    assert len(r.stages) == 1
    assert r.stages[0].role == "main"
    assert r.stages[0].engine_name == "IpmSolver"


def test_ipm_stage_reports_timing_breakdown():
    r = _small_problem().solve(_quiet_ipm())
    stage = r.stages[0]
    keys = ("preprocessing_seconds", "evaluation_seconds", "kkt_seconds")
    for key in keys:
        assert key in stage.engine_details
        assert stage.engine_details[key] >= 0.0
    assert sum(stage.engine_details[key] for key in keys) <= stage.wall_time_s + 1e-3


def test_result_presolve_and_main_stage_roles():
    r = _small_problem().solve(_quiet_ipm(), presolve=True)
    assert [s.role for s in r.stages] == ["presolve", "main"]


# ---------------------------------------------------------------------------
# presolve=/polish=/warm= accepted paths.
# ---------------------------------------------------------------------------


def test_solve_presolve_none_aliases_false():
    r = _small_problem().solve(_quiet_ipm(), presolve=None)
    assert [s.role for s in r.stages] == ["main"]


def test_presolve_engine_instance_runs_two_stages():
    r = _small_problem().solve(_quiet_ipm(), presolve=_quiet_ipm())
    assert [s.role for s in r.stages] == ["presolve", "main"]


def test_polish_engine_instance_runs_polish_stage():
    r = _small_problem().solve(_quiet_ipm(), polish=_quiet_ipm())
    assert [s.role for s in r.stages] == ["main", "polish"]


def test_warm_accepts_solve_result_and_warm_start():
    r1 = _small_problem().solve(_quiet_ipm())
    assert bool(_small_problem().solve(_quiet_ipm(), warm=r1))
    assert bool(_small_problem().solve(_quiet_ipm(), warm=r1.warm))


# ---------------------------------------------------------------------------
# Warm-chain sanity on a continuation-shaped problem.
# ---------------------------------------------------------------------------


def _circle_problem(target, radius):
    """Same declared shape as _small_problem (2 variables, 1 equality row):
    minimize the squared distance to `target` subject to lying on the circle
    of the given `radius`. A continuation step moves `target`/`radius` --
    values baked into the equality row's own numeric constants, not the
    declared problem's dimensions or bound structure -- so consecutive calls
    with different arguments key the SAME declaration, exactly the
    OrbitContinuation pattern (examples/python_examples/OrbitContinuation.py)
    of re-solving a perturbed instance of one fixed declared problem."""
    prob = solvs.OptimizationProblem()
    prob.set_vars([0.5, 1.7])
    prob.add_objective((Args(2) - target).squared_norm(), [0, 1])
    prob.add_equal_con(Args(2).squared_norm() - radius**2, [0, 1])
    return prob


def test_warm_chain_continuation_both_solves_converge(record_property):
    """A warm re-solve of the same declared problem takes fewer iterations
    than the cold solve, and a modestly perturbed warm solve still converges.
    The iteration counts are recorded."""
    r1 = _circle_problem([1.0, 2.0], 2.0).solve(_quiet_ipm())
    assert bool(r1)

    r_unperturbed = _circle_problem([1.0, 2.0], 2.0).solve(_quiet_ipm(), warm=r1)
    r2 = _circle_problem([1.0, 2.0], 2.05).solve(_quiet_ipm(), warm=r1)
    assert bool(r2)

    iterations = {
        "cold": r1.iterations(),
        "warm_unperturbed": r_unperturbed.iterations(),
        "warm_perturbed": r2.iterations(),
    }

    assert r_unperturbed.iterations() < r1.iterations(), (
        f"warm-started re-solve of the SAME declared problem took "
        f"{r_unperturbed.iterations()} iterations, not fewer than the cold "
        f"solve's {r1.iterations()} -- the warm payload may not have been "
        f"applied (iterations={iterations})"
    )

    record_property("warm_chain_iterations", iterations)


# ---------------------------------------------------------------------------
# A warm= payload that cannot be used degrades to a cold start.
# ---------------------------------------------------------------------------


def test_empty_warm_payload_runs_cold_and_records_why():
    """An empty payload is not a stale stamp; it runs cold and records why."""
    r = _small_problem().solve(_quiet_ipm(), warm=solvs.WarmStart())
    assert bool(r)
    assert "empty" in r.stages[0].engine_notes["warm_payload"]


def test_warm_from_a_failed_solve_runs_cold_and_records_why():
    """A failed solve exports an empty warm start; reusing it runs cold."""
    prob = solvs.OptimizationProblem()
    prob.set_vars([1000.0])
    prob.add_equal_con(Args(1)[0].exp() - 5.0, [0])

    failed = prob.solve(_quiet_ipm(), mode="feasible")
    assert not bool(failed)
    assert failed.warm.empty()

    retried = prob.solve(_quiet_ipm(), mode="feasible", warm=failed)
    assert "empty" in retried.stages[0].engine_notes["warm_payload"]


# ---------------------------------------------------------------------------
# A warm= payload taken from a feasibility solve seeds the primal only.
# ---------------------------------------------------------------------------


class _BrachOde(oc.ODEBase):
    """The classic brachistochrone, the smallest fixture in this file whose
    solve is long enough for a multiplier seed to change the iteration
    count."""

    def __init__(self, g=9.81):
        xtu = oc.ODEArguments(3, 1)
        _, _, v = xtu.x_vec().tolist()
        theta = xtu.u_var(0)
        ode = vf.stack([vf.sin(theta) * v, -1.0 * vf.cos(theta) * v, g * vf.cos(theta)])
        super().__init__(ode, 3, 1)


def _brach_phase(n_pts=20, n_defects=4):
    g = 9.81
    states = []
    for s in np.linspace(0.0, 1.0, n_pts):
        states.append(np.array([10.0 * s, 10.0 - 5.0 * s, g * s * np.cos(1.0), s, 1.0]))
    phase = _BrachOde(g).phase("LGL3", states, n_defects)
    phase.add_boundary_value("Front", range(0, 4), [0.0, 10.0, 0.0, 0.0])
    phase.add_lu_var_bound("Path", 4, -0.1, 2.0)
    phase.add_boundary_value("Back", [0, 1], [10.0, 5.0])
    phase.add_delta_time_objective(1.0)
    return phase


def test_warm_from_a_feasibility_solve_forwards_the_primal_only():
    """An optimality solve seeded from a feasibility result uses its point
    and derives its own multipliers."""
    phase = _brach_phase()
    feasible = phase.solve(_quiet_ipm(), mode="feasible")
    assert bool(feasible)

    seeded = phase.solve(_quiet_ipm(), warm=feasible)
    assert bool(seeded)
    assert "primal" in seeded.stages[0].engine_notes["warm_payload"]

    # Reference: the same optimality solve from the same point, with no warm=
    # at all -- which is what "primal only" means here, the point being
    # carried by the problem's own write-back either way.
    reference_phase = _brach_phase()
    assert bool(reference_phase.solve(_quiet_ipm(), mode="feasible"))
    reference = reference_phase.solve(_quiet_ipm())
    assert bool(reference)

    assert seeded.iterations() == reference.iterations()


def test_warm_from_an_optimality_solve_still_seeds_the_duals():
    """An optimality result's duals still travel on a warm re-solve."""
    r1 = _circle_problem([1.0, 2.0], 2.0).solve(_quiet_ipm())
    assert bool(r1)

    r2 = _circle_problem([1.0, 2.0], 2.0).solve(_quiet_ipm(), warm=r1)
    assert bool(r2)
    assert "warm_payload" not in r2.stages[0].engine_notes
    # The payload really was applied (this fixture's cold solve takes more).
    assert r2.iterations() < r1.iterations()


def _exp_problem(x_start):
    """exp(x) - 5 = 0, solution x = ln 5. Every start declares the same
    problem, so a payload keys identically across instances."""
    prob = solvs.OptimizationProblem()
    prob.set_vars([x_start])
    prob.add_equal_con(vf.exp(Args(1)[0]) - 5.0, [0])
    return prob


def test_warm_from_a_feasibility_solve_starts_another_instance_from_that_point():
    """A feasibility result seeds another instance of the same declared
    problem from its point, converging where a cold solve does not."""
    a = _exp_problem(1.0)
    feasible = a.solve(_quiet_ipm(), mode="feasible")
    assert bool(feasible)

    # The second instance's own start is one a cold solve gets nowhere from.
    cold = _exp_problem(1000.0).solve(_quiet_ipm())
    assert not bool(cold)
    assert cold.status == solvs.SolveStatus.kNumericalError
    assert cold.stop_reason == solvs.StopReason.kNonFiniteStart

    seeded = _exp_problem(1000.0).solve(_quiet_ipm(), warm=feasible)
    assert bool(seeded)
    assert "primal" in seeded.stages[0].engine_notes["warm_payload"]


def test_raw_warm_start_from_a_feasibility_solve_passes_through():
    """A bare WarmStart carries no record of the stage that produced it, so
    its multipliers are taken as given."""
    phase = _brach_phase()
    feasible = phase.solve(_quiet_ipm(), mode="feasible")
    assert bool(feasible)

    seeded = phase.solve(_quiet_ipm(), warm=feasible.warm)
    assert bool(seeded)
    assert "warm_payload" not in seeded.stages[0].engine_notes


def test_stage_mode_reports_which_objective_the_stage_pursued():
    r = _small_problem().solve(_quiet_ipm(), presolve=True)
    assert [s.mode for s in r.stages] == [solvs.Mode.Feasible, solvs.Mode.Optimal]
    assert _small_problem().solve(_quiet_ipm(), mode="feasible").stages[0].mode == (
        solvs.Mode.Feasible
    )


def test_presolve_engine_without_feasible_mode_refused_naming_both_parts():
    with pytest.raises(ValueError, match=r"presolve=.*SqpSolver"):
        _small_problem().solve(_quiet_ipm(), presolve=solvs.SqpSolver())
    with pytest.raises(ValueError, match=r"presolve=.*SqpSolver"):
        _small_problem().solve(solvs.SqpSolver(), presolve=True)
    with pytest.raises(ValueError, match=r"presolve=.*SqpSolver"):
        _small_problem().set_jet_job(solvs.SqpSolver(), presolve=True)


# ---------------------------------------------------------------------------
# Pickling.
# ---------------------------------------------------------------------------


def test_solve_result_pickle_roundtrip():
    r = _small_problem().solve(_quiet_ipm())
    r2 = pickle.loads(pickle.dumps(r))

    assert r2.status == r.status
    assert r2.stop_reason == r.stop_reason
    assert r2.message == r.message
    assert bool(r2) == bool(r)
    assert len(r2.stages) == len(r.stages)
    assert r2.stages[0].role == r.stages[0].role
    assert r2.stages[0].engine_name == r.stages[0].engine_name
    assert r2.stages[0].mode == r.stages[0].mode
    assert r2.stages[0].iterations == r.stages[0].iterations
    assert r2.stages[0].objective == pytest.approx(r.stages[0].objective)
    assert r2.structure_key == r.structure_key
    assert (r2.warm.x == r.warm.x).all()
    assert (r2.warm.z == r.warm.z).all()
    assert r2.warm.key == r.warm.key


def test_warm_start_pickle_roundtrip_with_extension():
    warm = _bounded_phase().solve(_quiet_ipm()).warm
    extensions = warm.extensions
    assert extensions

    warm2 = pickle.loads(pickle.dumps(warm))

    assert warm2 == warm
    assert [e.tag for e in warm2.extensions] == [e.tag for e in extensions]
    assert [bytes(e.payload) for e in warm2.extensions] == [
        bytes(e.payload) for e in extensions
    ]


def test_declaration_key_pickle_roundtrip():
    r = _small_problem().solve(_quiet_ipm())
    key2 = pickle.loads(pickle.dumps(r.structure_key))
    assert key2 == r.structure_key
    assert key2.declaration_digest == r.structure_key.declaration_digest
    assert key2.bound_digest == r.structure_key.bound_digest


def test_warm_start_setstate_rejects_garbage():
    # __setstate__ is a placement-new-style constructor: it only runs on a
    # freshly allocated, not-yet-initialized instance (exactly what
    # cls.__new__(cls) gives pickle -- __new__(cls) bypasses __init__, so
    # the instance stays uninitialized until __setstate__ runs on it).
    w = solvs.WarmStart.__new__(solvs.WarmStart)
    with pytest.raises(ValueError):
        w.__setstate__(b"not-a-warm-start-payload")


def test_warm_start_unpickle_rejects_truncated_payload():
    warm = _small_problem().solve(_quiet_ipm()).warm
    good_bytes = warm.__getstate__()
    truncated = good_bytes[: len(good_bytes) // 2]
    w2 = solvs.WarmStart.__new__(solvs.WarmStart)
    with pytest.raises(ValueError):
        w2.__setstate__(truncated)


# ---------------------------------------------------------------------------
# IPM(common.max_iterations=...) options constructor takes effect.
# ---------------------------------------------------------------------------


def test_ipm_max_iterations_option_takes_effect():
    ipm = _quiet_ipm({"common.max_iterations": 3})
    assert ipm.options["common.max_iterations"] == 3

    r = _rosenbrock_problem().solve(ipm)
    assert r.stages[0].iterations <= 3


def test_ipm_preset_applies_before_overrides():
    ipm = solvs.IPM(
        {"advanced.max_second_order_corrections": 6}, preset="soc_recovery_l1"
    )
    assert ipm.options["advanced.max_second_order_corrections"] == 6
    # An option the preset itself sets.
    assert ipm.options["advanced.acceptance_mode"] == "kClassicMerit"


# ---------------------------------------------------------------------------
# Constructor refusal (KeyError, naming the option; TypeError for bad types).
# ---------------------------------------------------------------------------


def test_ipm_unknown_option_raises_key_error_naming_it():
    with pytest.raises(KeyError, match="not_a_real_option"):
        solvs.IPM({"not_a_real_option": 3})


def test_sqp_unknown_option_raises_key_error_naming_it():
    with pytest.raises(KeyError, match="not_a_real_option"):
        solvs.SqpSolver({"not_a_real_option": 3})


def test_sqp_constructor_sets_options():
    sqp = solvs.SqpSolver(
        {
            "common.optimality_tol": 1e-8,
            "common.max_iterations": 42,
            "advanced.second_order_correction": False,
        }
    )
    assert sqp.options["common.optimality_tol"] == pytest.approx(1e-8)
    assert sqp.options["common.max_iterations"] == 42
    assert sqp.options["advanced.second_order_correction"] is False


def test_ipm_bad_option_value_type_raises_type_error_naming_it():
    with pytest.raises(TypeError, match="common.max_iterations"):
        solvs.IPM({"common.max_iterations": "not-an-int"})


def test_ipm_bad_preset_value_type_raises_type_error():
    with pytest.raises(TypeError, match="preset"):
        solvs.IPM(preset=3)


def test_sqp_bad_option_value_type_raises_type_error_naming_it():
    with pytest.raises(TypeError, match="common.max_iterations"):
        solvs.SqpSolver({"common.max_iterations": "not-an-int"})


@pytest.mark.parametrize(
    "make",
    [
        lambda: solvs.DeclarationKey(),
        lambda: solvs.WarmExtension("hven.ipm.polish.v1", b"\x00"),
        lambda: solvs.WarmStart(),
    ],
    ids=["DeclarationKey", "WarmExtension", "WarmStart"],
)
def test_warm_value_types_are_unhashable(make):
    # Equality compares values, so a hash would go stale when a stored
    # instance changes; the types opt out of hashing.
    value = make()
    assert value == make()
    with pytest.raises(TypeError):
        hash(value)
    with pytest.raises(TypeError):
        {value}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
