"""Проверки локальной потери 4.10 без FD-эталона и без дообучения E4.8."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
from torch import nn

from thermal_protection.collocation.local_band import CONTROL_BAND, TARGET_BAND, sample_local_band
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.local_physics import (
    assess_outcome,
    choose_diagnostic,
    held_out_strong_form,
    is_promising,
)
from thermal_protection.losses.local_physics import lambda_from_physics_fraction, local_physics_loss, total_loss
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.local_physics import max_state_gap, train_local_continuation


class _Decay(nn.Module):
    def __init__(self, conductivity: float = 1.0, capacity: float = 1.0) -> None:
        super().__init__()
        self.conductivity = conductivity
        self.capacity = capacity

    def forward(self, x, t):
        rate = (math.pi**2) * self.conductivity / self.capacity
        return torch.sin(math.pi * x) * torch.exp(-rate * t)


class _Quadratic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def forward(self, x, t):
        return self.scale * t * x**2


class _Nonlinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, t):
        return self.scale * torch.sin(math.pi * x) * t


def test_target_and_control_share_the_unit_draw_and_stay_in_their_layers() -> None:
    problem = TwoLayerTransient()
    target = sample_local_band(problem, TARGET_BAND, 64, seed=2, device=torch.device("cpu"))
    control = sample_local_band(problem, CONTROL_BAND, 64, seed=2, device=torch.device("cpu"))
    other = sample_local_band(problem, TARGET_BAND, 64, seed=3, device=torch.device("cpu"))
    assert torch.allclose(target.x_1, control.x_1)
    assert torch.allclose(target.x_2, control.x_2)
    assert torch.allclose(
        _unit(target.t_1, TARGET_BAND.t_start, TARGET_BAND.t_stop),
        _unit(control.t_1, CONTROL_BAND.t_start, CONTROL_BAND.t_stop),
        rtol=1e-4,
        atol=1e-5,
    )
    assert not torch.allclose(target.t_1, control.t_1)
    assert not torch.allclose(target.x_1, other.x_1)
    assert float(target.x_1.detach().max()) < problem.interface
    assert float(target.x_2.detach().min()) > problem.interface
    assert float((target.x_1 - problem.interface).detach().abs().max()) < TARGET_BAND.distance
    assert float((target.x_2 - problem.interface).detach().abs().max()) < TARGET_BAND.distance
    assert float(target.t_1.detach().min()) >= TARGET_BAND.t_start
    assert float(target.t_1.detach().max()) < TARGET_BAND.t_stop
    assert float(control.t_1.detach().min()) >= CONTROL_BAND.t_start
    assert float(control.t_1.detach().max()) < CONTROL_BAND.t_stop
    assert target.x_1.shape == target.x_2.shape == (64, 1)


def test_exact_decay_has_zero_local_loss_and_rising_temperature_sums_two_mse() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0, density_1=1.0, density_2=1.0, specific_heat_1=1.0, specific_heat_2=1.0)
    points = sample_local_band(problem, TARGET_BAND, 16, seed=0, device=torch.device("cpu"), dtype=torch.float64)
    loss = local_physics_loss(_Decay().double(), _Decay().double(), points, problem)
    assert float(loss.detach()) < 1e-8

    class Rising(nn.Module):
        def forward(self, x, t):
            return t + 0.0 * x

    plain = TwoLayerTransient()
    plain_points = sample_local_band(plain, TARGET_BAND, 8, seed=1, device=torch.device("cpu"), dtype=torch.float64)
    rising = local_physics_loss(Rising().double(), Rising().double(), plain_points, plain)
    assert math.isclose(float(rising.detach()), 2.0, rel_tol=0.0, abs_tol=1e-6)


def test_local_autograd_uses_physical_coordinates() -> None:
    problem = TwoLayerTransient()
    points = sample_local_band(problem, TARGET_BAND, 12, seed=4, device=torch.device("cpu"), dtype=torch.float64)
    model = _Quadratic().double()
    loss = local_physics_loss(model, model, points, problem)
    loss.backward()
    assert model.scale.grad is not None
    assert bool(torch.isfinite(model.scale.grad).all())
    assert abs(float(model.scale.grad)) > 0.0
    assert points.t_1.grad is not None and points.x_1.grad is not None
    assert bool(torch.isfinite(points.t_1.grad).all())
    assert bool(torch.isfinite(points.x_1.grad).all())
    assert float(points.t_1.grad.abs().sum()) > 0.0
    assert float(points.x_1.grad.abs().sum()) > 0.0
    assert float(points.t_1.detach().max()) < 1e-3
    residual = _manual_residual(points.x_1, points.t_1, problem.conductivity_1, problem.density_1 * problem.specific_heat_1)
    material = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1)
    from thermal_protection.losses.transient_two_layer import layer_residual

    learned = layer_residual(model, points.x_1, points.t_1, material)
    assert torch.allclose(learned, residual, atol=1e-8)


def test_total_loss_adds_the_local_term_and_keeps_the_base_term() -> None:
    problem = TwoLayerTransient()
    device = torch.device("cpu")
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=device)
    points = sample_local_band(problem, TARGET_BAND, 8, seed=5, device=device)
    model_1, model_2 = _Nonlinear(), _Nonlinear()
    weights = _weights()
    base = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    local = local_physics_loss(model_1, model_2, points, problem)
    total = total_loss(base, weights, local, 0.25)
    assert torch.allclose(total, base.weighted(weights) + 0.25 * local)
    assert not torch.allclose(total, local)
    other = sample_local_band(problem, CONTROL_BAND, 8, seed=5, device=device)
    base_again = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    assert torch.allclose(base.physics_1, base_again.physics_1)
    assert torch.allclose(base.physics_2, base_again.physics_2)
    assert other.t_1.data_ptr() != points.t_1.data_ptr()


def test_lambda_is_the_requested_fraction_of_weighted_physics() -> None:
    assert math.isclose(lambda_from_physics_fraction(0.1, 2.0, 4.0), 0.05)
    assert math.isclose(lambda_from_physics_fraction(0.3, 2.0, 4.0), 0.15)
    with pytest.raises(ValueError):
        lambda_from_physics_fraction(0.0, 2.0, 4.0)
    with pytest.raises(ValueError):
        lambda_from_physics_fraction(0.1, 2.0, 0.0)


def test_trainer_does_not_accept_a_reference_and_rejects_aliased_points() -> None:
    import thermal_protection.collocation.local_band as sampling
    import thermal_protection.losses.local_physics as losses
    import thermal_protection.training.local_physics as trainer

    assert "reference" not in inspect.signature(train_local_continuation).parameters
    for module in (sampling, losses, trainer):
        source = inspect.getsource(module)
        assert "finite_difference" not in source
        assert "fd_reference" not in source
    problem = TwoLayerTransient()
    device = torch.device("cpu")
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=device)
    points = sample_local_band(problem, TARGET_BAND, 8, seed=1, device=device)
    batch.x_interior_1 = points.x_1
    with pytest.raises(RuntimeError, match="alias"):
        train_local_continuation(
            _Nonlinear(),
            _Nonlinear(),
            batch,
            points,
            problem,
            _weights(),
            1e-4,
            adam_epochs=1,
            adam_lr=1e-3,
            lbfgs_steps=0,
            log_every=1,
        )


def test_short_continuation_is_finite_and_does_not_move_the_collocation() -> None:
    problem = TwoLayerTransient()
    device = torch.device("cpu")
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=device)
    points = sample_local_band(problem, TARGET_BAND, 8, seed=1, device=device)
    model_1, model_2 = _Nonlinear(), _Nonlinear()
    before = {key: value.detach().clone() for key, value in model_1.state_dict().items()}
    checksum = float(batch.x_interior_1.detach().sum())
    result = train_local_continuation(
        model_1,
        model_2,
        batch,
        points,
        problem,
        _weights(),
        1e-3,
        adam_epochs=2,
        adam_lr=1e-2,
        lbfgs_steps=0,
        log_every=1,
        include_initial=False,
    )
    assert result.finite
    assert len(result.history.total) == 2
    assert len(result.history.local) == len(result.history.base) == 2
    assert all(math.isfinite(value) for value in result.history.parameter_grad_norm)
    assert result.weights == _weights()
    assert float(batch.x_interior_1.detach().sum()) == checksum
    assert max_state_gap(before, before) == 0.0
    assert result.lbfgs_error is None


def test_held_out_grid_sees_a_zero_residual_only_for_the_exact_solution() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0, density_1=1.0, density_2=1.0, specific_heat_1=1.0, specific_heat_2=1.0)
    device = torch.device("cpu")
    exact = held_out_strong_form(_Decay(), _Decay(), problem, TARGET_BAND, device)
    assert exact < 1e-3

    class Standing(nn.Module):
        def forward(self, x, t):
            return torch.sin(math.pi * x) + 0.0 * t

    standing = held_out_strong_form(Standing(), Standing(), problem, TARGET_BAND, device)
    assert standing > 1.0


def test_diagnostic_choice_prefers_a_promising_run() -> None:
    assert is_promising(1.0, 0.9, 1.0, 1.04, True)
    assert not is_promising(1.0, 0.9, 1.0, 1.06, True)
    assert not is_promising(1.0, 1.0, 1.0, 1.0, True)
    assert not is_promising(1.0, 0.5, 1.0, 1.0, False)
    promising = {"alpha": 0.1, "lambda_local": 1e-6, "finite": True, "promising": True, "target_rmse_after": 0.8}
    aggressive = {"alpha": 0.3, "lambda_local": 3e-6, "finite": True, "promising": False, "target_rmse_after": 0.2}
    choice = choose_diagnostic([aggressive, promising])
    assert choice["full_budget"] is True
    assert choice["alpha"] == 0.1
    quiet = {"alpha": 0.1, "lambda_local": 1e-6, "finite": True, "promising": False, "target_rmse_after": 1.1}
    quieter = {"alpha": 0.3, "lambda_local": 3e-6, "finite": True, "promising": False, "target_rmse_after": 1.05}
    fallback = choose_diagnostic([quiet, quieter])
    assert fallback["full_budget"] is False
    assert fallback["alpha"] == 0.3


def test_success_rule_rejects_a_field_conflict_and_a_non_specific_drop() -> None:
    success = assess_outcome(10.0, 8.0, 9.9, 1.0, 1.01, 0.05, 0.05, 1.0, 1.0, 0.002, 0.002, 0.0004, 0.0004)
    assert success["success"] is True
    assert success["recommendation"] == "success_specific"
    conflict = assess_outcome(10.0, 8.0, 9.9, 1.0, 1.2, 0.05, 0.05, 1.0, 1.0, 0.002, 0.002, 0.0004, 0.0004)
    assert conflict["success"] is False
    assert conflict["recommendation"] == "conflict"
    shared = assess_outcome(10.0, 8.0, 8.1, 1.0, 1.0, 0.05, 0.05, 1.0, 1.0, 0.002, 0.002, 0.0004, 0.0004)
    assert shared["specificity"] == "both_similar"
    assert shared["recommendation"] == "success_not_specific"
    no_gain = assess_outcome(10.0, 10.5, 10.4, 1.0, 1.0, 0.05, 0.05, 1.0, 1.0, 0.002, 0.002, 0.0004, 0.0004)
    assert no_gain["recommendation"] == "no_gain"


def _unit(values: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return (values - low) / (high - low)


def _weights() -> dict[str, float]:
    return {
        "physics_1": 1.0,
        "physics_2": 1.0,
        "boundary": 1.0,
        "interface_temperature": 1.0,
        "interface_flux": 1.0,
    }


def _manual_residual(x: torch.Tensor, t: torch.Tensor, conductivity: float, capacity: float) -> torch.Tensor:
    return capacity * x**2 - conductivity * 2.0 * t
