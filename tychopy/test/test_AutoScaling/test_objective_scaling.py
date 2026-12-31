import numpy as np
import pytest

import tychopy.optimal_control as oc
import tychopy.solvers as solvs
import tychopy.vector_functions as vf


class _BrachOde(oc.ODEBase):
    def __init__(self, g=9.81):
        xtu = oc.ODEArguments(3, 1)
        _, _, v = xtu.x_vec().tolist()
        theta = xtu.u_var(0)
        ode = vf.stack([vf.sin(theta) * v, -1.0 * vf.cos(theta) * v, g * vf.cos(theta)])
        super().__init__(ode, 3, 1)


def _brach_phase(auto_scaling):
    states = [
        np.array([10.0 * s, 10.0 - 5.0 * s, 9.81 * s * np.cos(1.0), s, 1.0])
        for s in np.linspace(0.0, 1.0, 20)
    ]
    phase = _BrachOde().phase("LGL3", states, 8)
    phase.add_boundary_value("Front", range(0, 4), [0.0, 10.0, 0.0, 0.0])
    phase.add_lu_var_bound("Path", 4, -0.1, 2.0)
    phase.add_boundary_value("Back", [0, 1], [10.0, 5.0])
    phase.add_delta_time_objective(1.0)
    phase.set_auto_scaling(auto_scaling)
    return phase


def _quiet_ipm():
    return solvs.IPM({"common.verbosity": "kSilent", "common.threads": 1})


def test_brachistochrone_objective_is_caller_scale_with_auto_scaling():
    scaled_phase = _brach_phase(True)
    unscaled_phase = _brach_phase(False)
    r_scaled = scaled_phase.solve(_quiet_ipm())
    r_unscaled = unscaled_phase.solve(_quiet_ipm())
    assert bool(r_scaled)
    assert bool(r_unscaled)

    tf_scaled = scaled_phase.return_traj()[-1][3]
    tf_unscaled = unscaled_phase.return_traj()[-1][3]
    assert r_scaled.objective() == pytest.approx(tf_scaled, rel=1e-6)
    assert r_unscaled.objective() == pytest.approx(tf_unscaled, rel=1e-6)
    assert r_scaled.objective() == pytest.approx(r_unscaled.objective(), rel=1e-6)


def test_auto_scaling_attribute_retranscribes_with_units():
    phase = _brach_phase(False)
    phase.set_units([10.0, 10.0, 5.0, 2.0, 0.5])
    ipm = _quiet_ipm()
    r1 = phase.solve(ipm)
    assert bool(r1)
    traj1 = [row.copy() for row in phase.return_traj()]

    phase.auto_scaling = True
    r2 = phase.solve(ipm)
    assert bool(r2)
    traj2 = phase.return_traj()

    np.testing.assert_allclose(traj2, traj1, rtol=1e-2, atol=1e-3)
