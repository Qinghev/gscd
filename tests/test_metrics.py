from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evaluate_spherical_pendulum_meridian import initial_meridian_section
from run_final_benchmarks import state_difference
from model import HNN_Implicit


def test_double_pendulum_wraps_both_angles() -> None:
    prediction = np.array([np.pi - 0.01, -np.pi + 0.02, 3.0, 4.0])
    reference = np.array([-np.pi + 0.01, np.pi - 0.02, 1.0, 1.0])
    difference = state_difference("double_pendulum", prediction, reference)

    np.testing.assert_allclose(difference[:2], [-0.02, 0.04], atol=1e-14)
    np.testing.assert_allclose(difference[2:], [2.0, 3.0], atol=0.0)


def test_spherical_pendulum_wraps_phi_but_not_theta() -> None:
    prediction = torch.tensor([np.pi - 0.01, np.pi - 0.01, 3.0, 4.0], dtype=torch.float64)
    reference = torch.tensor([-np.pi + 0.01, -np.pi + 0.01, 1.0, 1.0], dtype=torch.float64)
    difference = state_difference("spherical_pendulum", prediction, reference)

    assert torch.allclose(
        difference,
        torch.tensor([2.0 * np.pi - 0.02, -0.02, 2.0, 3.0], dtype=torch.float64),
        atol=1e-14,
        rtol=0.0,
    )


def test_initial_meridian_is_not_the_global_zero_meridian() -> None:
    phi = np.array([0.7, 3.0, 2.0 * np.pi, 0.7 + 2.0 * np.pi, 8.0])
    trajectory = np.column_stack(
        [
            np.linspace(1.0, 1.4, len(phi)),
            phi,
            np.linspace(0.0, 0.4, len(phi)),
            np.ones(len(phi)),
        ]
    )

    section = initial_meridian_section(trajectory)
    assert section.shape == (1, 2)
    np.testing.assert_allclose(section[0], [1.3, 0.3], atol=1e-14)


def test_hnn_implicit_uses_archived_gelu_activation() -> None:
    model = HNN_Implicit(dim=4, hidden=8, layers=3)
    assert all(isinstance(model.net[index], nn.GELU) for index in (1, 3, 5))


def test_first_exit_survival_does_not_recover() -> None:
    from evaluate_double_pendulum_time_curves import trajectory_curves

    reference = np.tile([0.0, 0.0, 1.0, 0.0], (3, 1))
    prediction = reference.copy()
    prediction[1, 2] += 1.0
    curves = trajectory_curves(reference, prediction)
    np.testing.assert_array_equal(curves["instantaneous_below_tau050"], [1, 0, 1])
    np.testing.assert_array_equal(curves["shadow_survival_tau050"], [1, 0, 0])


def test_fput_return_requires_departure_and_interior_peak() -> None:
    from evaluate_fput_recurrence import first_recurrence_time

    energy = np.ones(15)
    assert first_recurrence_time(energy, 0.5) is None
    energy[10:] = [0.7, 0.8, 0.85, 0.86, 0.95]
    assert first_recurrence_time(energy, 0.5) is None
    energy[12:] = [0.95, 0.95, 0.85]
    assert first_recurrence_time(energy, 0.5) == 6.0


def test_spherical_missing_return_is_not_zero_error() -> None:
    from evaluate_spherical_pendulum_meridian import evaluate_pair

    reference = np.tile([1.0, 0.0, 0.0, 1.0], (18, 1))
    prediction = reference.copy()
    reference[:, 1] = np.arange(len(reference))
    result = evaluate_pair(reference, prediction, 0.05)
    assert result["reference_return_eligible"]
    assert not result["return_comparison_available"]
    assert np.isnan(result["return_map_cloud_rmse"])


def test_newton_jacobian_includes_midpoint_derivative() -> None:
    from compare_nonseparable_solve_controls import residual_vector

    class Quadratic:
        def hamiltonian(self, state):
            return 0.5 * state.square().sum(dim=-1)

    u = torch.tensor([1.0, 2.0], dtype=torch.float64)
    J = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=u.dtype)
    dt = 0.1

    def residual(v):
        return residual_vector(Quadratic(), u, v, dt, J, create_graph=True)

    jacobian = torch.autograd.functional.jacobian(residual, u)
    torch.testing.assert_close(jacobian, torch.eye(2, dtype=u.dtype) - 0.5 * dt * J)


def test_cached_fput_preserves_unknown_event_counts() -> None:
    from redraw_fput_cached import audit_payload

    payload = {
        "raw": [
            {
                "system": "fput",
                "model": "gscd",
                "seed": 0,
                "ic_index": 0,
                "mse": 1.0,
                "first_recurrence_rel_error": 0.125,
            }
        ]
    }
    result = audit_payload(payload)
    assert not result["events_recomputed"]
    assert any("event flags are absent" in message.lower() for message in result["warnings"])
