"""Проверки дополнительного интерфейсного члена 4.11 без FD-эталона и без дообучения E4.10."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
from torch import nn

from thermal_protection.collocation.interface_times import sample_interface_times
from thermal_protection.collocation.local_band import TARGET_BAND, sample_local_band
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.interface_recovery import assess_variant, choose_variant, is_promising, select_candidate
from thermal_protection.losses.interface_recovery import (
    interface_mse,
    interface_penalties,
    lambda_from_gradient_fraction,
    recovery_total,
)
from thermal_protection.losses.local_physics import local_physics_loss, total_loss
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.interface_recovery import train_interface_recovery


class _Scale(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float64))

    def forward(self, x, t):
        return torch.sin(math.pi * x) + t * self.scale * x


class _Record(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.seen: list[int] = []

    def forward(self, x, t):
        self.seen.append(x.data_ptr())
        return self.scale * t * x


def test_interface_grid_excludes_zero_and_keeps_early_and_late_blocks() -> None:
    problem = TwoLayerTransient()
    sample = sample_interface_times(problem, n_early=8, n_late=6, device=torch.device("cpu"))
    again = sample_interface_times(problem, n_early=8, n_late=6, device=torch.device("cpu"))
    assert torch.equal(sample.t, again.t)
    assert float(sample.t.detach().min()) > 0.0
    assert float((sample.x.detach() - problem.interface).abs().max()) == 0.0
    assert sample.x.requires_grad
    assert int(sample.t.shape[0]) == 14
    assert float(sample.t.detach()[7]) <= 1e-2
    assert float(sample.t.detach()[8]) > 1e-2
    assert float(sample.t.detach()[-1]) == pytest.approx(problem.t_final, rel=0.0, abs=1e-6)
    with pytest.raises(ValueError):
        sample_interface_times(problem, t_early_min=0.0)


def test_both_networks_receive_the_same_interface_coordinate() -> None:
    problem = TwoLayerTransient()
    sample = sample_interface_times(problem, n_early=4, n_late=4, device=torch.device("cpu"))
    left, right = _Record(), _Record()
    penalty = interface_penalties(left, right, sample, problem)
    assert left.seen == [sample.x.data_ptr()]
    assert right.seen == [sample.x.data_ptr()]
    assert torch.isfinite(penalty.temperature)
    assert torch.isfinite(penalty.flux)


def test_temperature_mse_matches_the_hard_gate_and_flux_uses_autograd() -> None:
    problem = TwoLayerTransient()
    sample = sample_interface_times(problem, n_early=4, n_late=4, device=torch.device("cpu"), dtype=torch.float64)
    first = _Scale(0.2)
    second = _Scale(0.1)
    temperature, flux = interface_mse(first, second, sample.x, sample.t, problem)
    gap = sample.t * (0.2 - 0.1) * sample.x
    assert torch.allclose(temperature, torch.mean(gap.square()), atol=1e-12)
    slope_error = math.pi * torch.cos(math.pi * sample.x.detach())
    analytic_flux = (problem.conductivity_1 * (slope_error + sample.t * 0.2) - problem.conductivity_2 * (slope_error + sample.t * 0.1))
    assert torch.allclose(flux, torch.mean(analytic_flux.square()), atol=1e-10)
    flux.backward()
    assert first.scale.grad is not None
    assert abs(float(first.scale.grad)) > 0.0
    assert bool(torch.isfinite(first.scale.grad))


def test_t0_gate_has_zero_parameter_gradient() -> None:
    problem = TwoLayerTransient()
    x = torch.full((1, 1), problem.interface, dtype=torch.float64, requires_grad=True)
    t = torch.zeros((1, 1), dtype=torch.float64)
    first, second = _Scale(0.3), _Scale(-0.4)
    temperature, flux = interface_mse(first, second, x, t, problem)
    assert float(temperature.detach()) == pytest.approx(0.0, abs=1e-12)
    temperature.backward()
    assert float(first.scale.grad) == pytest.approx(0.0, abs=1e-12)
    assert float(second.scale.grad) == pytest.approx(0.0, abs=1e-12)
    first.scale.grad = None
    second.scale.grad = None
    _temperature, flux = interface_mse(first, second, x, t, problem)
    flux.backward()
    assert float(first.scale.grad) == pytest.approx(0.0, abs=1e-8)
    assert float(second.scale.grad) == pytest.approx(0.0, abs=1e-8)


def test_recovery_total_adds_penalties_without_replacing_the_base() -> None:
    problem = TwoLayerTransient()
    device = torch.device("cpu")
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=device)
    points = sample_local_band(problem, TARGET_BAND, 8, seed=1, device=device)
    sample = sample_interface_times(problem, n_early=4, n_late=4, device=device)
    model_1, model_2 = _Scale(0.2).float(), _Scale(0.1).float()
    weights = _weights()
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    local = local_physics_loss(model_1, model_2, points, problem)
    base = total_loss(components, weights, local, 1e-4)
    penalty = interface_penalties(model_1, model_2, sample, problem)
    total = recovery_total(base, penalty.temperature, penalty.flux, 0.25, 0.5)
    assert torch.allclose(total, base + 0.25 * penalty.temperature + 0.5 * penalty.flux)
    assert not torch.allclose(total, penalty.temperature)
    temperature_only = recovery_total(base, penalty.temperature, penalty.flux, 0.25, 0.0)
    assert torch.allclose(temperature_only, base + 0.25 * penalty.temperature)


def test_lambda_is_the_gradient_fraction() -> None:
    assert math.isclose(lambda_from_gradient_fraction(0.1, 2.0, 4.0), 0.05)
    assert math.isclose(lambda_from_gradient_fraction(0.5, 3.0, 6.0), 0.25)
    with pytest.raises(ValueError):
        lambda_from_gradient_fraction(0.0, 2.0, 4.0)
    with pytest.raises(ValueError):
        lambda_from_gradient_fraction(0.1, 2.0, 0.0)


def test_trainer_has_no_reference_and_a_short_run_keeps_the_sample() -> None:
    import thermal_protection.losses.interface_recovery as losses
    import thermal_protection.training.interface_recovery as trainer

    assert "reference" not in inspect.signature(train_interface_recovery).parameters
    for module in (losses, trainer):
        source = inspect.getsource(module)
        assert "finite_difference" not in source
        assert "fd_reference" not in source
    problem = TwoLayerTransient()
    device = torch.device("cpu")
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=device)
    points = sample_local_band(problem, TARGET_BAND, 8, seed=1, device=device)
    sample = sample_interface_times(problem, n_early=4, n_late=4, device=device)
    time_sum = float(sample.t.detach().sum())
    model_1, model_2 = _Scale(0.05).float(), _Scale(-0.02).float()
    result = train_interface_recovery(
        model_1,
        model_2,
        batch,
        points,
        sample,
        problem,
        _weights(),
        1e-6,
        0.1,
        0.0,
        adam_epochs=2,
        adam_lr=1e-3,
        lbfgs_steps=0,
        log_every=1,
        include_initial=False,
    )
    assert result.finite
    assert len(result.history.total) == 2
    assert len(result.history.parameter_grad_norm) == 2
    assert all(math.isfinite(value) for value in result.history.temperature)
    assert float(sample.t.detach().sum()) == time_sum
    assert float((sample.x.detach() - problem.interface).abs().max()) == 0.0
    alias_batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=1, device=device)
    alias_sample = sample_interface_times(problem, n_early=2, n_late=2, device=device)
    alias_sample.x = alias_batch.x_interface
    with pytest.raises(RuntimeError, match="alias"):
        train_interface_recovery(
            model_1,
            model_2,
            alias_batch,
            points,
            alias_sample,
            problem,
            _weights(),
            1e-6,
            0.1,
            0.0,
            adam_epochs=1,
            adam_lr=1e-3,
            lbfgs_steps=0,
            log_every=1,
        )


def test_promising_rule_and_variant_choice() -> None:
    good = _row("temperature", 0.3, True, jump_after=0.8, mismatch_after=1.0, l2_after=1.01, flux_after=1.0, strong_after=1.0)
    assert is_promising(good)
    blown = _row("temperature", 0.5, False, jump_after=0.7, mismatch_after=1.2, l2_after=1.01, flux_after=1.0, strong_after=1.0)
    assert not is_promising(blown)
    flux_only = _row("flux", 0.1, True, jump_after=1.02, mismatch_after=0.9, l2_after=1.0, flux_after=1.0, strong_after=1.0)
    assert is_promising(flux_only)
    choice = choose_variant([good, blown], "temperature")
    assert choice["full_budget"] is True
    assert choice["fraction"] == 0.3
    fallback = choose_variant(
        [
            _row("flux", 0.5, False, jump_after=0.2, mismatch_after=0.2, l2_after=2.0, flux_after=1.0, strong_after=1.0),
            _row("flux", 0.1, False, jump_after=1.1, mismatch_after=0.95, l2_after=1.01, flux_after=1.0, strong_after=1.2),
        ],
        "flux",
    )
    assert fallback["full_budget"] is False
    assert fallback["fraction"] == 0.1


def test_success_requires_more_than_the_temperature_jump() -> None:
    baseline = _score(1.0, 1.0, 1.0, 1.0)
    restored = _score(0.8, 0.9, 1.01, 1.0)
    success = assess_variant(baseline, restored, 1.0, 1.0, 0.9, 1.2)
    assert success["success"] is True
    assert success["recommendation"] == "candidate"
    conflict = assess_variant(baseline, _score(0.8, 1.2, 1.0, 1.0), 1.0, 1.0, 0.9, 1.2)
    assert conflict["success"] is False
    assert conflict["recommendation"] == "temperature_flux_conflict"
    flux_conflict = assess_variant(baseline, _score(1.1, 0.8, 1.0, 1.0), 1.0, 1.0, 0.9, 1.2)
    assert flux_conflict["recommendation"] == "flux_temperature_conflict"
    field = assess_variant(baseline, _score(0.8, 1.0, 1.2, 1.0), 1.0, 1.0, 0.9, 1.2)
    assert field["recommendation"] == "field_conflict"
    assert select_candidate({"B": success, "D": conflict, "C": flux_conflict})["name"] == "B"
    assert select_candidate({"B": success, "D": success})["name"] == "D"


def _score(jump: float, mismatch: float, l2: float, early: float) -> dict[str, float]:
    return {
        "temperature_jump_max": jump,
        "flux_mismatch_rmse": mismatch,
        "relative_l2": l2,
        "flux_rmse_0_001": early,
        "late_relative_l2": 1.0,
    }


def _row(
    variant: str,
    fraction: float,
    promising: bool,
    jump_after: float,
    mismatch_after: float,
    l2_after: float,
    flux_after: float,
    strong_after: float,
) -> dict[str, object]:
    return {
        "variant": variant,
        "fraction": fraction,
        "lambda_temperature": fraction,
        "lambda_flux": fraction,
        "finite": True,
        "promising": promising,
        "temperature_jump_max_before": 1.0,
        "temperature_jump_max_after": jump_after,
        "flux_mismatch_rmse_before": 1.0,
        "flux_mismatch_rmse_after": mismatch_after,
        "relative_l2_before": 1.0,
        "relative_l2_after": l2_after,
        "flux_rmse_0_001_before": 1.0,
        "flux_rmse_0_001_after": flux_after,
        "mean_residual_rmse_before": 1.0,
        "mean_residual_rmse_after": strong_after,
        "temperature_jump_after": jump_after,
        "flux_mismatch_after": mismatch_after,
        "relative_l2_after": l2_after,
    }


def _weights() -> dict[str, float]:
    return {
        "physics_1": 1.0,
        "physics_2": 1.0,
        "boundary": 1.0,
        "interface_temperature": 1.0,
        "interface_flux": 1.0,
    }
