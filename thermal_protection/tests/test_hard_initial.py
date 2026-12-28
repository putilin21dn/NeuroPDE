"""Проверки жёсткого начального условия до полного обучения."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.experiments.exp4_3_selection import SCORE_KEYS, score_screen, select_full_runs
from thermal_protection.losses.transient_two_layer import (
    balance_transient_weights,
    compute_transient_losses,
    layer_residual,
)
from thermal_protection.models.hard_initial import GATE_EXPONENTIAL, GATE_LINEAR, GATE_RATIONAL, HardInitialLayer, build_hard_pair
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerMedium,
    cell_centers,
    solve_two_layer_backward_euler,
)
from thermal_protection.evaluation.hard_initial import _face_flux
from thermal_protection.training.transient_two_layer import train_transient_two_layer


class _ReturnX(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x + 0.0 * t


class _ReturnConstant(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, self.value) + 0.0 * t


class _ScaledFeature(nn.Module):
    def __init__(self, span: float) -> None:
        super().__init__()
        self.span = span

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return 2.0 * t / self.span - 1.0 + 0.0 * x


def test_hard_initial_condition_matches_the_sine_at_zero() -> None:
    problem = TwoLayerTransient()
    x = torch.linspace(0.0, 1.0, 9).view(-1, 1).double()
    t = torch.zeros_like(x)
    for gate, tau in ((GATE_LINEAR, None), (GATE_EXPONENTIAL, 0.001), (GATE_RATIONAL, 0.01)):
        layer, _other = build_hard_pair(problem, gate=gate, tau=tau, t_scale=0.01, hidden_dim=8, num_hidden_layers=2)
        layer = layer.double()
        x_grad = x.detach().clone().requires_grad_(True)
        t_grad = t.detach().clone().requires_grad_(True)
        temperature = layer(x_grad, t_grad)
        slope = partial(temperature, x_grad)
        curvature = partial(slope, x_grad)
        expected = problem.initial_temperature(x_grad)
        assert torch.allclose(temperature, expected, atol=1e-12, rtol=1e-12)
        assert torch.allclose(slope, math.pi * torch.cos(math.pi * x_grad), atol=1e-10, rtol=1e-10)
        assert torch.allclose(curvature, -(math.pi**2) * torch.sin(math.pi * x_grad), atol=1e-8, rtol=1e-8)
        assert float(layer.gate(t_grad[:1]).detach()) == 0.0


def test_gradients_reach_the_network_only_after_zero() -> None:
    problem = TwoLayerTransient()
    layer, _other = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    x = torch.tensor([[0.25]], requires_grad=True)
    later = torch.tensor([[0.02]], requires_grad=True)
    layer(x, later).sum().backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in layer.parameters())
    layer.zero_grad(set_to_none=True)
    layer(x, torch.zeros_like(x)).sum().backward()
    assert all(parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0 for parameter in layer.parameters())


def test_spatial_and_temporal_derivatives_follow_the_product_rule() -> None:
    problem = TwoLayerTransient()
    layer = HardInitialLayer(
        problem,
        problem.x_left,
        problem.interface,
        gate=GATE_LINEAR,
        network=_ReturnX(),
    ).double()
    x = torch.tensor([[0.25], [0.5]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.02], [0.04]], dtype=torch.float64, requires_grad=True)
    temperature = layer(x, t)
    assert torch.allclose(partial(temperature, x), math.pi * torch.cos(math.pi * x) + t, atol=1e-10)
    assert torch.allclose(partial(temperature, t), x, atol=1e-10)


def test_time_scaling_uses_the_chain_rule() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(3)
    layer, _other = build_hard_pair(problem, t_scale=0.01, hidden_dim=8, num_hidden_layers=2)
    x = torch.tensor([[0.3]], requires_grad=True)
    t = torch.tensor([[0.004]], requires_grad=True)
    rate = partial(layer(x, t), t)
    tau = torch.tensor([[0.004 / 0.01]], requires_grad=True)
    scaled = partial(layer.forward_tau(x.detach().clone().requires_grad_(True), tau), tau)
    assert torch.allclose(rate, scaled / layer.t_scale, atol=1e-5, rtol=1e-4)


def test_physical_residual_is_not_written_in_scaled_time() -> None:
    problem = TwoLayerTransient()
    span = 0.01
    layer = HardInitialLayer(
        problem,
        problem.x_left,
        problem.interface,
        gate=GATE_LINEAR,
        t_scale=span,
        network=_ScaledFeature(span),
    ).double()
    x = torch.tensor([[0.25], [0.4]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.004], [0.04]], dtype=torch.float64, requires_grad=True)
    residual = layer_residual(layer, x, t, ConstantMaterial(1.0, 1.0, 1.0))
    expected = 4.0 * t / span - 1.0 + (math.pi**2) * torch.sin(math.pi * x)
    assert torch.allclose(residual, expected, atol=1e-8, rtol=1e-8)


def test_hard_loss_does_not_repeat_the_initial_penalty() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(problem, 16, 4, 4, 4, seed=1, device=torch.device("cpu"), dtype=torch.float64)
    model_1 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1).double()
    model_2 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0, t_min=0.0, t_max=0.1).double()
    full = compute_transient_losses(model_1, model_2, batch, problem, include_initial=True)
    skipped = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    weights = {name: 1.0 for name in full.values()}
    assert full.values()["initial"] > 1e-4
    assert skipped.include_initial is False
    assert float(skipped.initial) == 0.0
    assert skipped.initial.requires_grad is False
    manual = skipped.physics_1 + skipped.physics_2 + skipped.boundary + skipped.interface_temperature + skipped.interface_flux
    assert torch.allclose(skipped.weighted(weights), manual)
    assert not torch.allclose(full.weighted(weights), skipped.weighted(weights))
    assert "initial" not in balance_transient_weights(skipped).weights

    torch.manual_seed(0)
    left, right = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    small = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=torch.device("cpu"))
    trained = train_transient_two_layer(
        left,
        right,
        small,
        problem,
        adam_epochs=1,
        adam_lr=1e-3,
        lbfgs_steps=0,
        log_every=1,
        include_initial=False,
    )
    assert "initial" not in trained.weights_used


def test_temperature_interface_is_the_gate_times_the_network_gap() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(problem, 8, 4, 4, 6, seed=2, device=torch.device("cpu"), dtype=torch.float64)
    left = HardInitialLayer(problem, 0.0, 0.5, network=_ReturnConstant(0.0)).double()
    right = HardInitialLayer(problem, 0.5, 1.0, network=_ReturnConstant(1.0)).double()
    losses = compute_transient_losses(left, right, batch, problem, include_initial=False)
    gap = batch.t_interface - 0.0
    assert torch.allclose(losses.interface_temperature, torch.mean(gap.square()))


def test_flux_interface_uses_both_conductivities_with_the_same_sign() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(problem, 8, 4, 4, 6, seed=3, device=torch.device("cpu"), dtype=torch.float64)
    left = HardInitialLayer(problem, 0.0, 0.5, network=_ReturnX()).double()
    right = HardInitialLayer(problem, 0.5, 1.0, network=_ReturnX()).double()
    losses = compute_transient_losses(left, right, batch, problem, include_initial=False)
    gap = (problem.conductivity_1 - problem.conductivity_2) * batch.t_interface
    assert torch.allclose(losses.interface_flux, torch.mean(gap.square()), atol=1e-10)


def test_gate_derivative_is_finite_and_matches_autograd() -> None:
    problem = TwoLayerTransient()
    t = torch.linspace(0.0, 0.1, 6).view(-1, 1).double().requires_grad_(True)
    cases = (
        (GATE_LINEAR, None, 1.0),
        (GATE_EXPONENTIAL, 0.001, 1.0 / 0.001),
        (GATE_RATIONAL, 0.005, 1.0 / 0.005),
    )
    for gate, tau, derivative_at_zero in cases:
        layer = HardInitialLayer(problem, 0.0, 0.5, gate=gate, tau=tau, network=_ReturnConstant(0.0)).double()
        values = layer.gate(t)
        assert torch.isfinite(values).all()
        assert float(values[0].detach()) == 0.0
        derivative = layer.gate_derivative(t)
        assert torch.isfinite(derivative).all()
        if gate == GATE_LINEAR:
            expected_zero = derivative_at_zero
        else:
            expected_zero = 1.0 / float(layer.tau)
        assert math.isclose(float(derivative[0].detach()), expected_zero, rel_tol=1e-6, abs_tol=1e-8)
        assert math.isclose(expected_zero, derivative_at_zero, rel_tol=1e-5, abs_tol=0.0)
        assert torch.allclose(derivative, partial(values, t), atol=1e-8, rtol=1e-6)


def test_reconstructed_face_flux_matches_the_stored_interface_flux() -> None:
    problem = TwoLayerTransient()
    medium = TwoLayerMedium(
        x_left=problem.x_left,
        x_right=problem.x_right,
        interface=problem.interface,
        conductivity_1=problem.conductivity_1,
        conductivity_2=problem.conductivity_2,
        density_1=problem.density_1,
        density_2=problem.density_2,
        specific_heat_1=problem.specific_heat_1,
        specific_heat_2=problem.specific_heat_2,
        n_cells=8,
    )
    centers = cell_centers(medium)
    times = np.linspace(problem.t_min, problem.t_final, 5)
    reference = solve_two_layer_backward_euler(
        medium,
        times,
        problem.initial_numpy(centers),
        np.zeros(times.size),
        np.zeros(times.size),
    )
    for row, stored in zip(reference.temperature, reference.interface_flux, strict=True):
        flux = _face_flux(row, reference, problem)
        assert abs(float(flux[medium.n_cells // 2 - 1]) - float(stored)) < 1e-12


def test_full_interval_scale_matches_the_unscaled_hard_condition() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(5)
    plain, _ignored = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    torch.manual_seed(5)
    scaled, _ignored = build_hard_pair(problem, t_scale=problem.t_final, hidden_dim=8, num_hidden_layers=2)
    x = torch.linspace(0.05, 0.45, 5).view(-1, 1)
    t = torch.linspace(0.0, 0.1, 5).view(-1, 1)
    assert torch.allclose(plain(x, t), scaled(x, t), atol=0.0, rtol=0.0)
    left_x = x.detach().clone().requires_grad_(True)
    left_t = t.detach().clone().requires_grad_(True)
    right_x = x.detach().clone().requires_grad_(True)
    right_t = t.detach().clone().requires_grad_(True)
    assert torch.allclose(partial(plain(left_x, left_t), left_t), partial(scaled(right_x, right_t), right_t), atol=1e-6, rtol=1e-5)


def test_selection_keeps_two_runs_and_skips_the_baseline() -> None:
    reference = {key: 1.0 for key in SCORE_KEYS}
    rows = [
        _row("baseline", "baseline", 1.0),
        _row("hard", "hard_initial", 1.2),
        _row("scaled", "time_scaled", 1.1),
        _row("layer", "initial_layer", 1.05),
        _row("bad", "time_scaled", 10.0),
        _row("broken", "initial_layer", float("nan")),
    ]
    scored = score_screen(rows, reference)
    selected = select_full_runs(scored)
    assert len(selected) == 2
    assert {item["family"] for item in selected} == {"initial_layer", "time_scaled"}
    assert all(item["family"] != "baseline" for item in selected)
    assert all(item["name"] != "broken" for item in selected)
    assert all(not item["used_fallback_without_gates"] for item in selected)

    failing = score_screen([_row("hard", "hard_initial", 10.0), _row("scaled", "time_scaled", 9.0)], reference)
    fallback = select_full_runs(failing)
    assert len(fallback) == 2
    assert all(item["used_fallback_without_gates"] for item in fallback)


def _row(name: str, family: str, relative_l2: float) -> dict[str, object]:
    row = {key: 1.0 for key in SCORE_KEYS}
    row["name"] = name
    row["family"] = family
    row["relative_l2"] = relative_l2
    row["initial_flux_error"] = 0.01
    return row
