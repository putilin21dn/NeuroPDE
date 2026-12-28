"""Выборка времени, начальный поток и отбор вариантов эксперимента 4.1."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.time_sampling import TimeSampling, early_fractions, mixture_quantile
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.early_time import EARLY_TIMES, TIME_RANGES, diagnostic_time_indices, range_mask
from thermal_protection.experiments.exp4_1_selection import choose_candidate, composite_score
from thermal_protection.losses.transient_two_layer import (
    compute_transient_losses,
    initial_interface_slope,
)
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import train_transient_two_layer


def test_sine_initial_slope_is_zero_at_the_interface() -> None:
    problem = TwoLayerTransient()
    slope = initial_interface_slope(problem)
    assert abs(slope) < 1e-12
    assert abs(problem.conductivity_1 * slope) < 1e-12
    assert abs(problem.conductivity_2 * slope) < 1e-12


def test_uniform_sampling_matches_the_experiment_4_path() -> None:
    problem = TwoLayerTransient()
    kwargs = {
        "n_interior": 64,
        "n_boundary": 8,
        "n_initial": 8,
        "n_interface": 8,
        "seed": 0,
        "device": torch.device("cpu"),
    }
    original = sample_transient_two_layer(problem, **kwargs)
    uniform = sample_transient_two_layer(problem, time_sampling=TimeSampling("uniform"), **kwargs)
    assert torch.equal(original.x_interior_1, uniform.x_interior_1)
    assert torch.equal(original.t_interior_1, uniform.t_interior_1)
    assert torch.equal(original.t_interface, uniform.t_interface)
    assert torch.equal(original.t_left, uniform.t_left)


def test_samplers_are_reproducible_and_keep_the_same_spatial_points() -> None:
    problem = TwoLayerTransient()
    kwargs = {
        "n_interior": 128,
        "n_boundary": 16,
        "n_initial": 8,
        "n_interface": 16,
        "seed": 7,
        "device": torch.device("cpu"),
    }
    geometric = TimeSampling("geometric", power=2.0)
    mixed = TimeSampling("mixed", power=2.0, uniform_fraction=0.5, early_time_fraction=0.5)
    first = sample_transient_two_layer(problem, time_sampling=geometric, **kwargs)
    second = sample_transient_two_layer(problem, time_sampling=geometric, **kwargs)
    uniform = sample_transient_two_layer(problem, **kwargs)
    mixed_batch = sample_transient_two_layer(problem, time_sampling=mixed, **kwargs)
    assert torch.equal(first.t_interior_1, second.t_interior_1)
    assert torch.equal(first.t_interface, second.t_interface)
    assert torch.equal(first.x_interior_1, uniform.x_interior_1)
    assert torch.equal(first.x_interior_2, uniform.x_interior_2)
    assert torch.equal(mixed_batch.x_interior_1, uniform.x_interior_1)
    assert torch.equal(mixed_batch.x_interior_2, uniform.x_interior_2)
    _assert_time_bounds(first, problem)
    _assert_time_bounds(mixed_batch, problem)
    _assert_layers(first, problem)
    _assert_layers(mixed_batch, problem)


def test_geometric_power_one_matches_uniform_draws() -> None:
    problem = TwoLayerTransient()
    kwargs = {
        "n_interior": 40,
        "n_boundary": 6,
        "n_initial": 5,
        "n_interface": 6,
        "seed": 3,
        "device": torch.device("cpu"),
    }
    uniform = sample_transient_two_layer(problem, **kwargs)
    geometric = sample_transient_two_layer(problem, time_sampling=TimeSampling("geometric", power=1.0), **kwargs)
    assert torch.equal(uniform.t_interior_1, geometric.t_interior_1)
    assert torch.equal(uniform.t_interface, geometric.t_interface)


def test_geometric_sampling_concentrates_points_near_zero() -> None:
    problem = TwoLayerTransient()
    kwargs = {
        "n_interior": 8000,
        "n_boundary": 512,
        "n_initial": 8,
        "n_interface": 512,
        "seed": 0,
        "device": torch.device("cpu"),
    }
    uniform = sample_transient_two_layer(problem, **kwargs)
    geometric = sample_transient_two_layer(problem, time_sampling=TimeSampling("geometric", power=3.0), **kwargs)
    mixed = sample_transient_two_layer(
        problem,
        time_sampling=TimeSampling("mixed", power=3.0, uniform_fraction=0.5, early_time_fraction=0.5),
        **kwargs,
    )
    uniform_early = early_fractions(uniform.t_interior_1)["[0, 0.001]"]
    geometric_early = early_fractions(geometric.t_interior_1)["[0, 0.001]"]
    mixed_early = early_fractions(mixed.t_interior_1)["[0, 0.001]"]
    assert uniform_early < 0.03
    assert geometric_early > 0.15
    assert uniform_early < mixed_early < geometric_early
    interface_early = early_fractions(geometric.t_interface)["[0, 0.001]"]
    assert interface_early > 0.15
    assert torch.unique(geometric.t_interface).shape[0] == 512
    assert torch.isclose(geometric.t_interface[0], torch.tensor(0.0))
    assert torch.isclose(geometric.t_interface[-1], torch.tensor(problem.t_final))
    assert not torch.isnan(geometric.t_interior_1).any()
    assert not torch.isnan(mixed.t_interior_2).any()


def test_mixed_sample_uses_a_uniform_prefix_and_a_geometric_suffix() -> None:
    problem = TwoLayerTransient()
    count = 100
    mixed = sample_transient_two_layer(
        problem,
        n_interior=count,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=11,
        device=torch.device("cpu"),
        time_sampling=TimeSampling("mixed", power=2.0, uniform_fraction=0.5, early_time_fraction=0.5),
    )
    uniform = sample_transient_two_layer(
        problem,
        n_interior=count,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=11,
        device=torch.device("cpu"),
    )
    half = count // 2
    assert torch.equal(mixed.t_interior_1[:half], uniform.t_interior_1[:half])
    span = problem.t_final - problem.t_min
    unit = (uniform.t_interior_1[half:] - problem.t_min) / span
    expected = problem.t_min + span * unit.pow(2.0)
    assert torch.allclose(mixed.t_interior_1[half:], expected)


def test_mixture_quantiles_are_monotone_and_invert_the_cdf() -> None:
    probability = torch.linspace(0.0, 1.0, 21)
    tau = mixture_quantile(probability, power=2.0, uniform_fraction=0.5)
    assert float(tau[0]) == 0.0
    assert float(tau[-1]) == 1.0
    assert torch.all(tau[1:] > tau[:-1])
    cdf = 0.5 * tau + 0.5 * tau.pow(0.5)
    assert torch.allclose(cdf, probability, atol=1e-6)


def test_initial_flux_loss_is_not_the_interface_gap_and_has_gradients() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(
        problem,
        n_interior=8,
        n_boundary=4,
        n_initial=4,
        n_interface=5,
        seed=1,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    matched_1 = _ConstantSlope(1.0)
    matched_2 = _ConstantSlope(0.2)
    losses = compute_transient_losses(
        matched_1,
        matched_2,
        batch,
        problem,
        include_initial_flux=True,
    )
    assert losses.values()["interface_flux"] < 1e-8
    assert abs(float(losses.initial_flux) - 2.0) < 1e-6
    materials = (
        ConstantMaterial(problem.conductivity_1, name="layer_1"),
        ConstantMaterial(problem.conductivity_2, name="layer_2"),
    )
    same_slope = compute_transient_losses(
        _ConstantSlope(0.2),
        _ConstantSlope(0.2),
        batch,
        problem,
        material_1=materials[0],
        material_2=materials[1],
        include_initial_flux=True,
    )
    assert abs(float(same_slope.initial_flux) - (0.2**2 + 1.0**2)) < 1e-6
    assert abs(float(same_slope.values()["interface_flux"]) - 0.8**2) < 1e-6

    torch.manual_seed(0)
    model_1 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1)
    model_2 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0, t_min=0.0, t_max=0.1)
    grad_batch = sample_transient_two_layer(
        problem,
        n_interior=12,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=0,
        device=torch.device("cpu"),
    )
    learned = compute_transient_losses(model_1, model_2, grad_batch, problem, include_initial_flux=True)
    weights = {name: 0.0 for name in learned.values()}
    weights["initial_flux"] = 1.0
    learned.weighted(weights).backward()
    assert _has_gradient(model_1)
    assert _has_gradient(model_2)


def test_weight_changes_only_the_targeted_contribution() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(
        problem,
        n_interior=12,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=2,
        device=torch.device("cpu"),
    )
    model_1 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1)
    model_2 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0, t_min=0.0, t_max=0.1)
    losses = compute_transient_losses(model_1, model_2, batch, problem, include_initial_flux=True)
    base = {name: 1.0 for name in losses.values()}
    silent = dict(base)
    silent["initial_flux"] = 0.0
    assert torch.allclose(losses.weighted(base), losses.weighted(silent))
    physics_low = {name: 0.0 for name in losses.values()}
    physics_low["physics_1"] = 1.0
    physics_high = dict(physics_low)
    physics_high["physics_1"] = 4.0
    delta_physics = losses.weighted(physics_high) - losses.weighted(physics_low)
    assert torch.allclose(delta_physics, 3.0 * losses.physics_1)
    flux_low = {name: 0.0 for name in losses.values()}
    flux_low["initial_flux"] = 1.0
    flux_high = dict(flux_low)
    flux_high["initial_flux"] = 4.0
    delta_flux = losses.weighted(flux_high) - losses.weighted(flux_low)
    assert torch.allclose(delta_flux, 3.0 * losses.initial_flux)


def test_both_networks_still_train_when_initial_flux_is_active() -> None:
    problem = TwoLayerTransient()
    set_seed(0)
    model_1 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1)
    model_2 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0, t_min=0.0, t_max=0.1)
    before_1 = [parameter.detach().clone() for parameter in model_1.parameters()]
    before_2 = [parameter.detach().clone() for parameter in model_2.parameters()]
    batch = sample_transient_two_layer(
        problem,
        n_interior=16,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=0,
        device=torch.device("cpu"),
    )
    trained = train_transient_two_layer(
        model_1,
        model_2,
        batch,
        problem,
        adam_epochs=1,
        adam_lr=0.05,
        lbfgs_steps=0,
        log_every=1,
        lambda_initial_flux=1.0,
    )
    assert "initial_flux" in trained.weights_used
    assert trained.weights_used["initial_flux"] == 1.0
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before_1, model_1.parameters(), strict=True))
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before_2, model_2.parameters(), strict=True))


def test_gradient_norm_logging_does_not_change_the_update() -> None:
    problem = TwoLayerTransient()
    kwargs = {
        "adam_epochs": 2,
        "adam_lr": 1e-3,
        "lbfgs_steps": 0,
        "log_every": 1,
    }
    quiet = _two_step_loss(problem, log_gradient_norms=False, **kwargs)
    logged = _two_step_loss(problem, log_gradient_norms=True, **kwargs)
    assert quiet == logged


def test_time_ranges_partition_the_samples() -> None:
    t = np.linspace(0.0, 0.1, 4001)
    indices = diagnostic_time_indices(t)
    assert indices[0] == 0
    assert indices[-1] == 4000
    assert np.all(np.diff(indices) > 0)
    for target in EARLY_TIMES:
        assert np.min(np.abs(t[indices] - target)) < 1e-8
    masks = [range_mask(t, start, stop, right_closed) for start, stop, right_closed in TIME_RANGES]
    assert sum(int(mask.sum()) for mask in masks) == t.size
    covered = np.zeros(t.shape, dtype=bool)
    for mask in masks:
        assert not np.any(covered & mask)
        covered |= mask
    assert np.all(covered)


def test_selection_prefers_a_broad_improvement_and_keeps_ties() -> None:
    reference = _score_row(1.0)
    better = _score_row(0.5)
    narrow = dict(_score_row(1.0))
    narrow["name"] = "narrow"
    narrow["initial_flux_error"] = 0.1
    narrow["relative_l2"] = 3.0
    chosen, scored = choose_candidate(
        [{"name": "reference", **reference}, {"name": "better", **better}, narrow],
        reference,
    )
    assert chosen["name"] == "better"
    assert all(item["passes_gates"] or item["name"] == "narrow" for item in scored)
    assert not next(item["passes_gates"] for item in scored if item["name"] == "narrow")
    tie = choose_candidate([{"name": "first", **reference}, {"name": "second", **reference}], reference)[0]
    assert tie["name"] == "first"
    assert math.isclose(composite_score(reference, reference), 6.0)


def test_previous_experiment_modules_still_import() -> None:
    from thermal_protection.experiments import exp1_constant_k, exp2_k_of_t, exp3_two_layer_steady, exp4_two_layer_transient

    assert exp4_two_layer_transient.ADAM_EPOCHS == 6000
    assert exp4_two_layer_transient.N_INTERIOR == 4096
    assert callable(exp1_constant_k.main)
    assert callable(exp2_k_of_t.main)
    assert callable(exp3_two_layer_steady.main)


class _ConstantSlope(nn.Module):
    def __init__(self, slope: float) -> None:
        super().__init__()
        self.slope = slope

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # ``t - t`` равен нулю, но оставляет время в графе. Иначе невязка по времени не строится.
        return self.slope * (x - 0.5) + (t - t)


def _two_step_loss(problem: TwoLayerTransient, log_gradient_norms: bool, **kwargs: object) -> list[float]:
    set_seed(0)
    model_1 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1)
    model_2 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0, t_min=0.0, t_max=0.1)
    batch = sample_transient_two_layer(
        problem,
        n_interior=16,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=0,
        device=torch.device("cpu"),
    )
    trained = train_transient_two_layer(
        model_1,
        model_2,
        batch,
        problem,
        log_gradient_norms=log_gradient_norms,
        **kwargs,  # type: ignore[arg-type]
    )
    return trained.history.total


def _score_row(scale: float) -> dict[str, float]:
    return {
        "early_flux_rmse": scale,
        "initial_flux_error": scale,
        "relative_l2": scale,
        "mean_residual_rmse": scale,
        "late_relative_l2": scale,
        "flux_mismatch_over_scale": scale,
    }


def _assert_time_bounds(batch, problem: TwoLayerTransient) -> None:
    for times in (batch.t_interior_1, batch.t_interior_2):
        assert torch.all(times >= problem.t_min)
        assert torch.all(times < problem.t_final)
        assert not torch.isnan(times).any()
    for times in (batch.t_left, batch.t_right, batch.t_interface):
        assert torch.isclose(times[0], torch.tensor(problem.t_min, dtype=times.dtype))
        assert torch.isclose(times[-1], torch.tensor(problem.t_final, dtype=times.dtype))
        assert torch.all(times[1:] > times[:-1])


def _assert_layers(batch, problem: TwoLayerTransient) -> None:
    assert torch.all(batch.x_interior_1 >= problem.x_left)
    assert torch.all(batch.x_interior_1 < problem.interface)
    assert torch.all(batch.x_interior_2 >= problem.interface)
    assert torch.all(batch.x_interior_2 < problem.x_right)


def _has_gradient(model: nn.Module) -> bool:
    return any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model.parameters())
