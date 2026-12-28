"""Проверки локального слоя до полного обучения эксперимента 4.4."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from thermal_protection.collocation.local_sampling import enrichment_ratio, sample_local_two_layer
from thermal_protection.collocation.transient_two_layer import (
    TransientTwoLayerCollocation,
    sample_transient_two_layer,
)
from thermal_protection.evaluation.local_residual import PROFILE_TIMES, diagnose_residual_fields
from thermal_protection.experiments.exp4_3_hard_initial import SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS
from thermal_protection.experiments.exp4_4_local_initial import _screen_specs
from thermal_protection.experiments.exp4_4_selection import (
    EARLY_FRACTION,
    EPSILONS,
    FULL_ADAM_EPOCHS,
    FULL_LBFGS_STEPS,
    LOCAL_FRACTION,
    SCORE_KEYS,
    TIME_WINDOWS,
    score_screen,
    screen_configurations,
    select_full_runs,
)
from thermal_protection.experiments.exp4_two_layer_transient import ADAM_EPOCHS, LBFGS_STEPS, N_INTERIOR
from thermal_protection.losses.transient_two_layer import (
    balance_transient_weights,
    compute_transient_losses,
    layer_residual,
)
from thermal_protection.models.local_layer import MODE_HEAD, MODE_NETWORK, LocalCorrectionLayer, build_local_pair
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.transient_two_layer import train_transient_two_layer


class _Zeros(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x) + 0.0 * t


class _Ones(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x) + 0.0 * t


class _HeadNM(nn.Module):
    def __init__(self, amplitude: float, local_amplitude: str) -> None:
        super().__init__()
        self.amplitude = amplitude
        self.local_amplitude = local_amplitude

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        first = torch.full_like(x, self.amplitude)
        if self.local_amplitude == "one":
            second = torch.ones_like(x)
        elif self.local_amplitude == "zero":
            second = torch.zeros_like(x)
        elif self.local_amplitude == "x":
            second = x
        else:
            raise ValueError(self.local_amplitude)
        return torch.cat((first, second), dim=1) + 0.0 * t


def test_hard_initial_condition_remains_exact() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(0)
    layer, _other = build_local_pair(problem, mode=MODE_HEAD, epsilon=0.05, hidden_dim=8, num_hidden_layers=2)
    layer = layer.double()
    x = torch.linspace(0.05, 0.5, 7, dtype=torch.float64).view(-1, 1).requires_grad_(True)
    t = torch.zeros_like(x)
    temperature = layer(x, t)
    slope = partial(temperature, x)
    curvature = partial(slope, x)
    assert torch.allclose(temperature, torch.sin(math.pi * x), atol=1e-12, rtol=1e-12)
    assert torch.allclose(slope, math.pi * torch.cos(math.pi * x), atol=1e-10, rtol=1e-10)
    assert torch.allclose(curvature, -(math.pi**2) * torch.sin(math.pi * x), atol=1e-8, rtol=1e-8)


def test_window_decays_away_from_the_interface() -> None:
    problem = TwoLayerTransient()
    epsilon = 0.05
    layer = LocalCorrectionLayer(
        problem,
        problem.x_left,
        problem.interface,
        mode=MODE_HEAD,
        epsilon=epsilon,
        main_network=_HeadNM(0.0, "one"),
    ).double()
    distance = torch.tensor([[0.0], [epsilon], [2 * epsilon], [3 * epsilon], [4 * epsilon]], dtype=torch.float64)
    x = problem.interface + distance
    window = layer.window(x)
    stored = layer.epsilon
    expected = torch.exp(-distance.square() / (2.0 * stored.square()))
    assert torch.allclose(window, expected, atol=1e-12, rtol=1e-12)
    assert torch.allclose(window[:1], torch.ones(1, 1, dtype=torch.float64), atol=1e-12)
    assert torch.all(window[1:] < window[:-1])
    t = torch.full_like(x, 0.02)
    _amplitude, _local, correction = layer.components(x, t)
    ratio = correction[-1] / correction[0]
    assert torch.allclose(ratio, window[-1] / window[0], atol=1e-12, rtol=1e-12)


def test_local_correction_is_zero_at_t0() -> None:
    problem = TwoLayerTransient()
    layer = LocalCorrectionLayer(
        problem,
        problem.interface,
        problem.x_right,
        mode=MODE_NETWORK,
        epsilon=0.02,
        main_network=_Ones(),
        local_network=_Ones(),
    ).double()
    x = torch.linspace(0.5, 1.0, 6, dtype=torch.float64).view(-1, 1)
    _amplitude, _local, correction = layer.components(x, torch.zeros_like(x))
    assert torch.count_nonzero(correction) == 0
    assert torch.allclose(layer(x, torch.zeros_like(x)), torch.sin(math.pi * x), atol=1e-12)


def test_spatial_and_temporal_derivatives() -> None:
    problem = TwoLayerTransient()
    epsilon = 0.05
    layer = LocalCorrectionLayer(
        problem,
        problem.x_left,
        problem.interface,
        mode=MODE_HEAD,
        epsilon=epsilon,
        main_network=_HeadNM(0.0, "one"),
    ).double()
    x = torch.tensor([[0.42], [0.5]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.0], [0.03]], dtype=torch.float64, requires_grad=True)
    temperature = layer(x, t)
    distance = x - problem.interface
    window = torch.exp(-distance.square() / (2.0 * layer.epsilon.square()))
    window_x = -(distance / layer.epsilon.square()) * window
    assert torch.allclose(partial(temperature, x), math.pi * torch.cos(math.pi * x) + t * window_x, atol=1e-10)
    assert torch.allclose(partial(temperature, t), window, atol=1e-10)


def test_residual_uses_physical_coordinates() -> None:
    problem = TwoLayerTransient()
    epsilon = 0.05
    layer = LocalCorrectionLayer(
        problem,
        problem.x_left,
        problem.interface,
        mode=MODE_NETWORK,
        epsilon=epsilon,
        main_network=_Zeros(),
        local_network=_Ones(),
    ).double()
    x = torch.tensor([[0.25], [0.48], [0.5]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.0], [0.01], [0.04]], dtype=torch.float64, requires_grad=True)
    residual = layer_residual(layer, x, t, ConstantMaterial(1.0, 1.0, 1.0))
    distance = x - problem.interface
    window = torch.exp(-distance.square() / (2.0 * layer.epsilon.square()))
    window_xx = window * (distance.square() / layer.epsilon.pow(4) - 1.0 / layer.epsilon.square())
    expected = window + (math.pi**2) * torch.sin(math.pi * x) - t * window_xx
    assert torch.allclose(residual, expected, atol=1e-8, rtol=1e-8)


def test_gradients_reach_main_and_local_networks() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(1)
    pair = build_local_pair(problem, mode=MODE_NETWORK, epsilon=0.05, hidden_dim=8, num_hidden_layers=2)
    layer = pair[0]
    x = torch.linspace(0.42, 0.49, 4).view(-1, 1)
    layer(x, torch.full_like(x, 0.02)).sum().backward()
    assert _moved(layer.main)
    assert _moved(layer.local)
    layer.zero_grad(set_to_none=True)
    layer(x, torch.zeros_like(x)).sum().backward()
    assert not _moved(layer.main)
    assert not _moved(layer.local)

    torch.manual_seed(2)
    head, _other = build_local_pair(problem, mode=MODE_HEAD, epsilon=0.05, hidden_dim=8, num_hidden_layers=2)
    head(x, torch.full_like(x, 0.02)).sum().backward()
    last = head.main.network[-1]
    assert last.weight.grad is not None
    assert float(last.weight.grad[0].abs().sum()) > 0.0
    assert float(last.weight.grad[1].abs().sum()) > 0.0
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in head.main.network[:-1].parameters())


def test_temperature_and_flux_coupling_use_both_sides() -> None:
    problem = TwoLayerTransient()
    left = LocalCorrectionLayer(
        problem,
        problem.x_left,
        problem.interface,
        mode=MODE_HEAD,
        epsilon=0.05,
        main_network=_HeadNM(0.0, "one"),
    ).double()
    right_jump = LocalCorrectionLayer(
        problem,
        problem.interface,
        problem.x_right,
        mode=MODE_HEAD,
        epsilon=0.05,
        main_network=_HeadNM(0.0, "zero"),
    ).double()
    right_flux = LocalCorrectionLayer(
        problem,
        problem.interface,
        problem.x_right,
        mode=MODE_HEAD,
        epsilon=0.05,
        main_network=_HeadNM(0.0, "x"),
    ).double()
    left_flux = LocalCorrectionLayer(
        problem,
        problem.x_left,
        problem.interface,
        mode=MODE_HEAD,
        epsilon=0.05,
        main_network=_HeadNM(0.0, "x"),
    ).double()
    moment = 0.02
    batch = _interface_batch(moment)
    temperature_loss = compute_transient_losses(left, right_jump, batch, problem, include_initial=False)
    flux_loss = compute_transient_losses(left_flux, right_flux, batch, problem, include_initial=False)
    assert temperature_loss.include_initial is False
    assert "initial" not in balance_transient_weights(temperature_loss).weights
    assert torch.allclose(temperature_loss.interface_temperature, torch.tensor(moment**2, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(flux_loss.interface_flux, torch.tensor((4.0 * moment) ** 2, dtype=torch.float64), atol=1e-8)
    assert not any("interface" in name for name, _parameter in left.named_parameters())


def test_training_step_updates_the_local_network() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(4)
    model_1, model_2 = build_local_pair(problem, mode=MODE_NETWORK, epsilon=0.05, hidden_dim=8, num_hidden_layers=2)
    before = torch.cat([parameter.detach().reshape(-1) for parameter in model_1.local.parameters()])
    batch = sample_local_two_layer(
        problem,
        16,
        4,
        4,
        4,
        seed=4,
        device=torch.device("cpu"),
        space="uniform",
        time_law="uniform",
    )
    train_transient_two_layer(
        model_1,
        model_2,
        batch,
        problem,
        adam_epochs=1,
        adam_lr=1e-3,
        lbfgs_steps=0,
        log_every=1,
        include_initial=False,
    )
    after = torch.cat([parameter.detach().reshape(-1) for parameter in model_1.local.parameters()])
    assert float(torch.max(torch.abs(after - before))) > 0.0


def test_local_sampling_keeps_the_budget_and_the_uniform_path() -> None:
    problem = TwoLayerTransient()
    device = torch.device("cpu")
    plain = sample_transient_two_layer(problem, 32, 8, 8, 8, seed=5, device=device)
    same = sample_local_two_layer(problem, 32, 8, 8, 8, seed=5, device=device, space="uniform", time_law="uniform")
    assert torch.equal(plain.x_interior_1, same.x_interior_1)
    assert torch.equal(plain.t_interior_1, same.t_interior_1)
    assert torch.equal(plain.x_interior_2, same.x_interior_2)
    assert torch.equal(plain.t_interior_2, same.t_interior_2)
    assert torch.equal(plain.t_interface, same.t_interface)

    band = sample_local_two_layer(
        problem,
        64,
        8,
        8,
        8,
        seed=6,
        device=device,
        space="interface",
        time_law="early",
        epsilon=0.05,
        time_window=0.01,
        local_fraction=1.0,
        early_fraction=1.0,
    )
    assert band.x_interior_1.shape == (64, 1)
    assert torch.all(band.x_interior_1 >= 0.45)
    assert torch.all(band.x_interior_1 < 0.5)
    assert torch.all(band.x_interior_2 >= 0.5)
    assert torch.all(band.x_interior_2 < 0.55)
    assert torch.all(band.t_interior_1 >= 0.0)
    assert torch.all(band.t_interior_1 < 0.01)
    assert band.t_interface.shape == (8, 1)
    residual = layer_residual(
        build_local_pair(problem, mode=MODE_HEAD, epsilon=0.05, hidden_dim=8, num_hidden_layers=2)[0],
        band.x_interior_1[:4],
        band.t_interior_1[:4],
        ConstantMaterial(1.0, 1.0, 1.0),
    )
    assert residual.shape == (4, 1)
    assert torch.isfinite(residual).all()
    mixed = sample_local_two_layer(
        problem,
        100,
        8,
        8,
        10,
        seed=7,
        device=device,
        space="interface",
        time_law="uniform",
        epsilon=0.02,
        local_fraction=0.5,
    )
    inside = torch.count_nonzero((mixed.x_interior_1 >= 0.48) & (mixed.x_interior_1 < 0.5))
    assert int(inside) >= 50
    assert mixed.x_interior_1.shape[0] == 100
    assert enrichment_ratio(0.5, 0.5, 0.02) == pytest.approx(26.0)
    assert enrichment_ratio(0.5, 0.1, 0.001) == pytest.approx(101.0)


def test_residual_zones_keep_the_corner_and_can_drop_one_cell() -> None:
    x_1 = np.asarray([0.2, 0.47, 0.49, 0.499], dtype=np.float64)
    x_2 = np.asarray([0.501, 0.51, 0.55, 0.8], dtype=np.float64)
    times = np.asarray(PROFILE_TIMES, dtype=np.float64)
    field_1 = np.zeros((times.size, x_1.size), dtype=np.float64)
    field_2 = np.zeros((times.size, x_2.size), dtype=np.float64)
    field_1[0, 3] = 10.0
    field_2[0, 0] = 10.0
    diagnostics = diagnose_residual_fields(x_1, x_2, times, field_1, field_2, 0.5)
    corner = diagnostics["corner"]
    assert isinstance(corner, dict)
    assert corner["rmse_without_corner_cell"] == 0.0
    assert float(corner["rmse_full"]) > 0.0
    assert float(corner["neighborhood_sse_share"]) == 1.0
    distance = diagnostics["distance_bins"]
    assert isinstance(distance, list)
    assert abs(sum(float(item["sse_share"]) for item in distance) - 1.0) < 1e-12
    windows = diagnostics["time_windows"]
    assert isinstance(windows, list)
    assert abs(sum(float(item["sse_share"]) for item in windows) - 1.0) < 1e-12
    constant_1 = np.ones_like(field_1)
    constant_2 = np.ones_like(field_2)
    flat = diagnose_residual_fields(x_1, x_2, times, constant_1, constant_2, 0.5)
    flat_corner = flat["corner"]
    assert isinstance(flat_corner, dict)
    assert abs(float(flat_corner["rmse_full"]) - 1.0) < 1e-12
    assert abs(float(flat_corner["rmse_without_corner_cell"]) - 1.0) < 1e-12


def test_screen_protocol_is_fixed_and_selects_at_most_two() -> None:
    assert EPSILONS == (0.02, 0.05, 0.1)
    assert TIME_WINDOWS == (0.001, 0.005, 0.01)
    assert LOCAL_FRACTION == 0.5
    assert EARLY_FRACTION == 0.5
    assert FULL_ADAM_EPOCHS == ADAM_EPOCHS == 6000
    assert FULL_LBFGS_STEPS == LBFGS_STEPS == 40
    assert SCREEN_ADAM_EPOCHS == 1200
    assert SCREEN_LBFGS_STEPS == 6
    assert N_INTERIOR == 4096
    configs = screen_configurations()
    assert len(configs) == 22
    assert configs[0]["family"] == "control"
    assert sum(item["family"] == "local_sampling" for item in configs) == 15
    assert sum(item["mode"] == "head" for item in configs) == 3
    assert sum(item["mode"] == "network" for item in configs) == 3
    assert len(_screen_specs()) == 22

    reference = {key: 1.0 for key in SCORE_KEYS}
    better = _metric_row("network", "local_network", 0.8)
    sampling = _metric_row("sampling", "local_sampling", 0.9)
    other_sampling = _metric_row("sampling_b", "local_sampling", 0.95)
    control = _metric_row("control", "control", 0.1)
    scored = score_screen([control, sampling, other_sampling, better], reference)
    selected = select_full_runs(scored)
    assert len(selected) == 2
    assert selected[0]["family"] == "local_network"
    assert selected[1]["family"] == "local_sampling"
    assert all(row["family"] != "control" for row in selected)
    assert all(not row["used_fallback_without_gates"] for row in selected)

    weak = [_metric_row("a", "local_sampling", 2.0), _metric_row("b", "local_network", 3.0)]
    fallback = select_full_runs(score_screen(weak, reference))
    assert len(fallback) == 2
    assert all(row["used_fallback_without_gates"] for row in fallback)
    assert not any(row["used_sanity_fallback"] for row in fallback)

    broken = [_metric_row("a", "local_sampling", 20.0), _metric_row("b", "local_representation", 30.0)]
    last = select_full_runs(score_screen(broken, reference))
    assert all(row["used_sanity_fallback"] for row in last)


def _metric_row(name: str, family: str, scale: float) -> dict[str, object]:
    row: dict[str, object] = {"name": name, "label": name, "family": family}
    for key in SCORE_KEYS:
        row[key] = scale
    row["initial_flux_error"] = 1e-6
    return row


def _moved(module: nn.Module) -> bool:
    return any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in module.parameters())


def _interface_batch(moment: float) -> TransientTwoLayerCollocation:
    count = 4
    x_left = torch.linspace(0.1, 0.4, count, dtype=torch.float64).view(-1, 1).requires_grad_(True)
    x_right = torch.linspace(0.6, 0.9, count, dtype=torch.float64).view(-1, 1).requires_grad_(True)
    t_left = torch.full((count, 1), moment, dtype=torch.float64).requires_grad_(True)
    t_right = torch.full((count, 1), moment, dtype=torch.float64).requires_grad_(True)
    x_interface = torch.full((count, 1), 0.5, dtype=torch.float64).requires_grad_(True)
    t_interface = torch.full((count, 1), moment, dtype=torch.float64)
    zeros = torch.zeros((count, 1), dtype=torch.float64)
    return TransientTwoLayerCollocation(
        x_interior_1=x_left,
        t_interior_1=t_left,
        x_interior_2=x_right,
        t_interior_2=t_right,
        x_left=torch.zeros_like(x_left),
        t_left=t_interface.detach().clone(),
        x_right=torch.ones_like(x_right),
        t_right=t_interface.detach().clone(),
        x_initial_1=x_left.detach().clone(),
        t_initial_1=zeros,
        x_initial_2=x_right.detach().clone(),
        t_initial_2=zeros.clone(),
        x_interface=x_interface,
        t_interface=t_interface,
    )
