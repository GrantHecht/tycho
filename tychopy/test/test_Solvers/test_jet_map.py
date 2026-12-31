"""Error handling in Jet.map: a generator returning None or a problem list
containing None must raise a Python exception naming the job, not crash, and
a later map call must still work."""

import pytest

import tychopy.solvers as solvs
from tychopy.vector_functions import Arguments as Args


def _tiny_problem():
    """A small equality-constrained nonlinear problem."""
    prob = solvs.OptimizationProblem()
    prob.set_vars([0.5, 1.7])
    prob.add_objective((Args(2) - [1.0, 2.0]).squared_norm(), [0, 1])
    prob.add_equal_con(Args(2).squared_norm() - 4.0, [0, 1])
    return prob


def _staged_problem():
    prob = _tiny_problem()
    prob.set_jet_job(solvs.IPM({"common.verbosity": "kSilent"}))
    return prob


def _assert_normal_map_works():
    results = solvs.Jet.map(_staged_problem, [(), ()], False)
    assert len(results) == 2
    assert all(result is not None for result in results)


def test_generator_returning_none_for_one_job_names_index():
    def gen(i):
        if i == 1:
            return None
        return _staged_problem()

    with pytest.raises(ValueError) as excinfo:
        solvs.Jet.map(gen, [(0,), (1,), (2,)], False)
    assert "job 1" in str(excinfo.value)
    _assert_normal_map_works()


def test_generator_always_returning_none_single_job():
    def gen():
        return None

    with pytest.raises(ValueError) as excinfo:
        solvs.Jet.map(gen, [()], False)
    assert "job 0" in str(excinfo.value)
    _assert_normal_map_works()


def test_list_containing_none_does_not_crash():
    with pytest.raises(ValueError) as excinfo:
        solvs.Jet.map([_staged_problem(), None], False)
    assert "job 1" in str(excinfo.value)
    _assert_normal_map_works()


def test_null_generator_is_refused():
    with pytest.raises(TypeError):
        solvs.Jet.map(None, [()], False)
    _assert_normal_map_works()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
