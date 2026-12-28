"""Временная декомпозиция: выборка, масштабирование, потери и оба режима обучения."""

from __future__ import annotations

import inspect
import math

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.temporal_segments import (
    EARLY_POINT_FRACTION,
    allocate_count,
    sample_decomposition,
)
from thermal_protection.evaluation.temporal_decomposition import evaluate_decomposition
from thermal_protection.experiments.exp4_2_selection import (
    ACCEPT_INITIAL_FLUX,
    ACCEPT_LATE_FACTOR,
    ACCEPT_RESIDUAL_FACTOR,
    composite_score,
    select_full_runs,
)
from thermal_protection.losses.temporal_decomposition import (
    compute_joint_losses,
    compute_late_losses,
    frozen_cut_targets,
    temperature_and_flux,
)
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.models.temporal import TemporalDecomposition
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerMedium,
    cell_centers,
    solve_two_layer_backward_euler,
)
from thermal_protection.training.temporal_decomposition import history_arrays, train_joint, train_sequential


def test_budget_is_neither_equal_nor_proportional_to_a_short_cut() -> None:
    early, late = allocate_count(4096, EARLY_POINT_FRACTION)
    proportional = int(round(4096 * 0.0025 / 0.1))
    assert early + late == 4096
    assert early != late
    assert early != proportional
    assert early > proportional


def test_segment_times_do_not_share_the_cut_and_the_sine_stays_at_zero() -> None:
    problem = TwoLayerTransient()
    first = sample_decomposition(problem, 0.01, 64, 16, 12, 16, 10, seed=3, device=torch.device("cpu"))
    second = sample_decomposition(problem, 0.01, 64, 16, 12, 16, 10, seed=3, device=torch.device("cpu"))
    assert torch.allclose(first.early.x_interior_1, second.early.x_interior_1)
    assert torch.allclose(first.late.t_interior_2, second.late.t_interior_2)
    assert first.counts["early_interior"] + first.counts["late_interior"] == 64
    for segment in (first.early, first.late):
        assert torch.all(segment.x_interior_1 >= problem.x_left)
        assert torch.all(segment.x_interior_1 < problem.interface)
        assert torch.all(segment.x_interior_2 >= problem.interface)
        assert torch.all(segment.x_interior_2 < problem.x_right)
    assert float(first.early.t_interior_1.detach().max()) < first.t_cut
    assert float(first.early.t_interface.max()) < first.t_cut
    assert float(first.early.t_left.max()) < first.t_cut
    assert float(first.late.t_interior_1.detach().min()) > first.t_cut
    assert float(first.late.t_interface.min()) > first.t_cut
    assert math.isclose(float(first.late.t_right.max()), problem.t_final, rel_tol=0.0, abs_tol=1e-6)
    assert torch.all(first.early.t_initial_1 == 0)
    assert first.late.x_initial_1 is None
    assert torch.allclose(first.t_time, torch.full_like(first.t_time, first.t_cut))
    assert torch.any(torch.isclose(first.x_time_1, torch.tensor(problem.interface)))
    assert torch.any(torch.isclose(first.x_time_2, torch.tensor(problem.interface)))


def test_local_time_normalization_scales_the_physical_derivative() -> None:
    torch.manual_seed(1)
    early = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.01)
    full = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1)
    full.network.load_state_dict(early.network.state_dict())
    x = torch.tensor([[0.25]], requires_grad=True)
    t_early = torch.tensor([[0.005]], requires_grad=True)
    t_full = torch.tensor([[0.05]], requires_grad=True)
    y_early = early(x, t_early)
    y_full = full(x.detach(), t_full)
    assert torch.allclose(y_early, y_full, atol=1e-6)
    derivative_early = partial(y_early, t_early)
    derivative_full = partial(y_full, t_full)
    assert float(derivative_full.detach().abs()) > 1e-8
    assert torch.allclose(derivative_early / derivative_full, torch.ones_like(derivative_early) * 10.0, rtol=1e-4, atol=1e-5)
    numeric = (early(x.detach(), t_early.detach() + 1e-4) - early(x.detach(), t_early.detach() - 1e-4)) / 2e-4
    assert torch.allclose(derivative_early, numeric, rtol=1e-3, atol=1e-4)


def test_autograd_matches_the_sine_decay_and_flux_keeps_the_positive_sign() -> None:
    model = _SineDecay()
    x = torch.tensor([[0.3]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.02]], dtype=torch.float64, requires_grad=True)
    temperature = model(x, t)
    slope = partial(temperature, x)
    curvature = partial(slope, x)
    rate = partial(temperature, t)
    assert torch.allclose(curvature, -(math.pi**2) * temperature, atol=1e-8)
    assert torch.allclose(rate, -(math.pi**2) * temperature, atol=1e-8)
    material = ConstantMaterial(1.0)
    residual = layer_residual(model, x, t, material)
    assert float(residual.abs()) < 1e-8
    _value, flux = temperature_and_flux(model, x, t, material)
    assert torch.allclose(flux, slope, atol=1e-8)

    ramp = _Ramp()
    point = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    moment = torch.zeros((1, 1), dtype=torch.float64)
    _left, flux_left = temperature_and_flux(ramp, point, moment, ConstantMaterial(1.0))
    _right, flux_right = temperature_and_flux(ramp, point, moment, ConstantMaterial(5.0))
    assert float(flux_left) > 0.0
    assert float(flux_right) > 0.0
    assert torch.allclose(flux_right, 5.0 * flux_left)


def test_exact_joint_loss_is_small_and_the_sine_does_not_supervise_the_cut() -> None:
    problem = TwoLayerTransient(conductivity_2=1.0)
    batch = sample_decomposition(
        problem,
        0.01,
        24,
        8,
        8,
        8,
        8,
        seed=1,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    exact = _Exact(problem)
    losses = compute_joint_losses(exact, exact, exact, exact, batch, problem, match_time_derivative=True)
    for name, value in losses.floats().items():
        assert value < 1e-5, name
    plain = compute_joint_losses(exact, exact, exact, exact, batch, problem, match_time_derivative=False)
    assert "time_derivative" not in plain.components
    assert "late_initial" not in plain.components
    assert "early_initial" in plain.components

    torch.manual_seed(2)
    model = TemporalDecomposition(problem, 0.01, hidden_dim=8, num_hidden_layers=2)
    batch_32 = sample_decomposition(problem, 0.01, 16, 8, 8, 8, 8, seed=2, device=torch.device("cpu"))
    parts = compute_joint_losses(
        model.early_layer_1,
        model.early_layer_2,
        model.late_layer_1,
        model.late_layer_2,
        batch_32,
        problem,
        match_time_derivative=False,
    )
    model.zero_grad(set_to_none=True)
    parts.components["early_initial"].backward()
    assert _has_gradient(model.early_layer_1)
    assert _has_gradient(model.early_layer_2)
    assert not _has_gradient(model.late_layer_1)
    assert not _has_gradient(model.late_layer_2)

    model.zero_grad(set_to_none=True)
    parts = compute_joint_losses(
        model.early_layer_1,
        model.early_layer_2,
        model.late_layer_1,
        model.late_layer_2,
        batch_32,
        problem,
        match_time_derivative=False,
    )
    parts.components["early_interface_flux"].backward()
    parts = compute_joint_losses(
        model.early_layer_1,
        model.early_layer_2,
        model.late_layer_1,
        model.late_layer_2,
        batch_32,
        problem,
        match_time_derivative=False,
    )
    assert "time_temperature" in parts.components
    assert "early_interface_temperature" in parts.components
    assert "late_interface_flux" in parts.components


def test_joint_step_updates_all_four_networks_and_sequential_freezes_the_early_pair() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(0)
    model = TemporalDecomposition(problem, 0.01, hidden_dim=8, num_hidden_layers=2)
    before = {name: [parameter.detach().clone() for parameter in network.parameters()] for name, network in model.named_networks().items()}
    batch = sample_decomposition(problem, 0.01, 16, 8, 8, 8, 8, seed=0, device=torch.device("cpu"))
    trained = train_joint(model, batch, problem, adam_epochs=1, adam_lr=0.05, lbfgs_steps=0, log_every=1)
    for name, network in model.named_networks().items():
        assert any(not torch.equal(old, parameter) for old, parameter in zip(before[name], network.parameters(), strict=True))
    assert set(trained.gradient_norms_first_step) == set(model.named_networks())
    assert min(trained.gradient_norms_first_step.values()) > 0.0

    torch.manual_seed(0)
    sequential = TemporalDecomposition(problem, 0.01, hidden_dim=8, num_hidden_layers=2)
    result = train_sequential(
        sequential,
        batch,
        problem,
        adam_epochs=1,
        adam_lr=0.05,
        lbfgs_steps=0,
        log_every=1,
        match_time_derivative=True,
    )
    assert result.early_frozen_during_late
    arrays = history_arrays(result.history)
    length = arrays["total"].shape[0]
    for name, values in arrays.items():
        if name == "stage":
            continue
        assert values.shape[0] == length, name
    target_1, target_2 = frozen_cut_targets(sequential.early_layer_1, sequential.early_layer_2, batch)
    assert not target_1.requires_grad
    late = compute_late_losses(
        sequential.late_layer_1,
        sequential.late_layer_2,
        batch,
        problem,
        target_1,
        target_2,
        match_time_derivative=False,
    )
    assert "late_initial" in late.components
    assert "early_initial" not in late.components


def test_routed_field_uses_the_early_network_before_the_cut() -> None:
    problem = TwoLayerTransient()
    medium = TwoLayerMedium(n_cells=8)
    times = np.linspace(problem.t_min, problem.t_final, 41)
    reference = solve_two_layer_backward_euler(
        medium,
        times,
        problem.initial_numpy(cell_centers(medium)),
        np.zeros(times.size),
        np.zeros(times.size),
    )
    model = TemporalDecomposition(problem, 0.05, hidden_dim=4, num_hidden_layers=1)
    model.early_layer_1 = _Shift(0.0)
    model.early_layer_2 = _Shift(0.0)
    model.late_layer_1 = _Shift(1.0)
    model.late_layer_2 = _Shift(1.0)
    indices = np.asarray([0, 20, 40], dtype=np.int64)
    evaluation, diagnostics = evaluate_decomposition(
        model,
        problem,
        reference,
        indices,
        np.asarray([0.0, 0.05, 0.1]),
        torch.device("cpu"),
    )
    assert evaluation.pinn[0].max() < 1e-6
    assert evaluation.pinn[-1].min() > 1.0 - 1e-6
    assert diagnostics.temperature_jump_max > 0.5
    assert abs(float(evaluation.t[1]) - 0.05) < 1e-8
    assert evaluation.pinn[1].min() > 1.0 - 1e-6


def test_training_sources_do_not_call_the_finite_difference_solver() -> None:
    import thermal_protection.collocation.temporal_segments as collocation
    import thermal_protection.losses.temporal_decomposition as losses
    import thermal_protection.training.temporal_decomposition as training

    for module in (collocation, losses, training):
        source = inspect.getsource(module)
        assert "solve_two_layer" not in source
        assert "fd_reference" not in source


def test_full_run_selection_keeps_the_precommitted_rule() -> None:
    assert ACCEPT_INITIAL_FLUX == 0.05
    assert ACCEPT_LATE_FACTOR == 1.5
    assert ACCEPT_RESIDUAL_FACTOR == 1.0
    joint = _scored("joint", False, score=6.0, flux=0.8, gates=True, name="joint")
    sequential = _scored("sequential", False, score=7.0, flux=0.8, gates=True, name="sequential")
    weak_derivative = _scored("joint", True, score=9.0, flux=0.7, gates=True, name="weak")
    chosen = select_full_runs([joint, sequential, weak_derivative])
    assert [item["name"] for item in chosen] == ["joint", "sequential"]
    strong_derivative = _scored("joint", True, score=6.5, flux=0.8, gates=True, name="strong")
    chosen = select_full_runs([joint, sequential, strong_derivative])
    assert [item["name"] for item in chosen] == ["joint", "sequential", "strong"]
    failed = _scored("joint", False, score=4.0, flux=0.2, gates=False, name="fallback")
    other = _scored("joint", False, score=5.0, flux=0.2, gates=False, name="worse")
    chosen = select_full_runs([failed, other, sequential])
    assert chosen[0]["name"] == "fallback"
    assert chosen[0]["used_fallback_without_gates"] is True
    reference = {key: 1.0 for key in (
        "early_flux_rmse",
        "initial_flux_error",
        "relative_l2",
        "mean_residual_rmse",
        "late_relative_l2",
        "flux_mismatch_over_scale",
    )}
    row = dict(reference)
    row.update({"time_temperature_jump_max": 0.0, "time_derivative_relative": 0.0, "time_flux_jump_over_scale": 0.0})
    assert composite_score(row, reference) == 6.0


def _has_gradient(module: nn.Module) -> bool:
    return any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in module.parameters())


def _scored(variant: str, derivative: bool, score: float, flux: float, gates: bool, name: str) -> dict[str, object]:
    return {
        "name": name,
        "variant": variant,
        "match_time_derivative": derivative,
        "label": name,
        "score": score,
        "passes_gates": gates,
        "initial_flux_error": flux,
        "t_cut": 0.01,
    }


class _Exact(nn.Module):
    def __init__(self, problem: TwoLayerTransient) -> None:
        super().__init__()
        self.problem = problem

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.problem.homogeneous_exact(x, t)


class _SineDecay(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.sin(math.pi * x) * torch.exp(-(math.pi**2) * t)


class _Ramp(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x + 0.0 * t


class _Shift(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.value + 0.0 * x + 0.0 * t
