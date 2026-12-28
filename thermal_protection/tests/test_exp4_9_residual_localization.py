"""Проверки диагностики 4.9 на точном решении, без смены физики."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation.residual_localization import (
    RATIO_FLOOR,
    channel_output_gradients,
    compare_cells,
    distance_bin_index,
    interface_coupling,
    layer_balance_rows,
    mean_layer_rmse,
    protected_ratio,
    scan_models,
    time_bin_index,
)
from thermal_protection.models.multichannel_time import build_multichannel_pair
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.numerics.quadrature import gauss_legendre
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient


class _Decay(nn.Module):
    """``T = sin(πx) exp(-π² k t / (ρ c))`` — точное решение одного слоя."""

    def __init__(self, conductivity: float = 1.0, capacity: float = 1.0) -> None:
        super().__init__()
        self.conductivity = conductivity
        self.capacity = capacity

    def forward(self, x, t):
        rate = (math.pi**2) * self.conductivity / self.capacity
        return torch.sin(math.pi * x) * torch.exp(-rate * t)


class _Linear(nn.Module):
    def __init__(self, slope: float, offset: float = 0.0) -> None:
        super().__init__()
        self.slope = slope
        self.offset = offset

    def forward(self, x, t):
        return self.slope * x + self.offset + 0.0 * t


def test_mean_layer_rmse_is_the_half_sum() -> None:
    assert math.isclose(mean_layer_rmse(0.2, 0.4), 0.3)


def test_bins_follow_the_half_open_edges() -> None:
    time = np.array([0.0, 1e-4 - 1e-8, 1e-4, 1e-3, 5e-3, 0.01, 0.02, 0.1])
    assert list(time_bin_index(time)) == [0, 0, 1, 2, 3, 4, 5, 5]
    distance = np.array([0.0, 0.0049, 0.005, 0.01, 0.02, 0.05, 0.2])
    assert list(distance_bin_index(distance)) == [0, 0, 1, 2, 3, 4, 4]


def test_ratio_floor_blocks_zero_division() -> None:
    numerator = np.array([0.2, -0.4])
    denominator = np.array([0.0, 1e-16])
    ratio = protected_ratio(numerator, denominator, floor=1e-8)
    assert np.allclose(ratio, np.array([0.2, 0.4]) / 1e-8)
    assert math.isclose(RATIO_FLOOR, 1e-8)


def test_exact_decay_has_zero_strong_form_residual_and_matching_derivatives() -> None:
    model = _Decay().double()
    material = ConstantMaterial(1.0, 1.0, 1.0)
    x = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.0], [0.01], [0.1]], dtype=torch.float64, requires_grad=True)
    residual = layer_residual(model, x, t, material)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-8)
    temperature = model(x, t)
    rate = math.pi**2
    expected_t = -rate * temperature
    expected_x = math.pi * torch.cos(math.pi * x) * torch.exp(-rate * t)
    expected_xx = -(math.pi**2) * temperature
    slope = partial(temperature, x)
    assert torch.allclose(partial(temperature, t), expected_t, atol=1e-8)
    assert torch.allclose(slope, expected_x, atol=1e-8)
    assert torch.allclose(partial(slope, x), expected_xx, atol=1e-8)
    flux = material.thermal_conductivity(temperature) * slope
    assert torch.allclose(flux, expected_x, atol=1e-8)


def test_standing_sine_is_not_reported_as_a_zero_residual() -> None:
    class Standing(nn.Module):
        def forward(self, x, t):
            return torch.sin(math.pi * x) + 0.0 * t

    x = torch.tensor([[0.25]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    residual = layer_residual(Standing().double(), x, t, ConstantMaterial(1.0, 1.0, 1.0))
    assert float(residual.detach()) > 1.0


def test_exact_layer_energy_matches_the_closed_form() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0)
    model = _Decay().double()
    device = torch.device("cpu")
    nodes, weights = gauss_legendre(40, dtype=torch.float64, device=device)
    from thermal_protection.losses.conservative import energy_statement

    t_a, t_b = 0.0, 0.1
    statement = energy_statement(
        model,
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([[0.5]], dtype=torch.float64),
        torch.tensor([[t_a]], dtype=torch.float64),
        torch.tensor([[t_b]], dtype=torch.float64),
        ConstantMaterial(1.0, 1.0, 1.0),
        nodes,
        weights,
    )
    rate = math.pi**2
    storage_exact = (math.exp(-rate * t_b) - math.exp(-rate * t_a)) / math.pi
    assert abs(float(statement["storage"].detach()) - storage_exact) < 1e-8
    assert abs(float(statement["flow"].detach()) - storage_exact) < 1e-8
    assert abs(float(statement["raw"].detach())) < 1e-8
    rows = layer_balance_rows(model.float(), model.float(), problem, device, order=24)
    full = rows[-1]
    assert abs(full["identity_gap"]) < 1e-5
    assert full["t_b"] == 0.1


def test_rising_temperature_stores_energy_with_zero_flux() -> None:
    class Rising(nn.Module):
        def forward(self, x, t):
            return t + 0.0 * x

    problem = TwoLayerTransient()
    model = Rising()
    rows = layer_balance_rows(model, model, problem, torch.device("cpu"), order=8)
    early = rows[0]
    length = 1.0
    expected = problem.density_1 * problem.specific_heat_1 * length * (0.001 - 0.0)
    assert abs(early["global_storage"] - expected) < 1e-5
    assert abs(early["global_boundary_flow"]) < 1e-5
    assert early["global_raw"] > 0.0


def test_interface_metrics_read_both_networks_at_the_same_point() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=5.0)
    left = _Linear(slope=0.2)
    right = _Linear(slope=0.2, offset=0.01)
    result = interface_coupling(left, right, problem, np.linspace(0.0, 0.1, 11), torch.device("cpu"))
    summary = result["summary"]
    assert abs(summary["temperature_jump_max"] - 0.01) < 1e-6
    assert abs(summary["flux_mismatch_max"] - 0.8) < 1e-5
    assert abs(summary["flux_mismatch_rmse"] - 0.8) < 1e-5
    assert summary["flux_scale"] > 0.0
    assert "flux_mismatch_over_scale" not in summary


def test_output_gradients_separate_the_hard_gate_from_the_network() -> None:
    problem = TwoLayerTransient()
    layer, _other = build_multichannel_pair(problem, hidden_dim=8, num_hidden_layers=2)
    stats = channel_output_gradients(layer, problem.x_left, problem.interface, problem, torch.device("cpu"))
    assert stats["mean_abs_dT_d_tau_linear_at_0"] < 1e-6
    assert stats["mean_abs_dT_d_tau_log_at_0"] < 1e-6
    assert stats["mean_abs_dN_d_tau_linear"] > 0.0
    assert math.isfinite(stats["mean_abs_dN_d_tau_log"])


def test_scan_of_the_exact_field_stays_small_and_cell_comparison_flags_a_worse_bin() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0)
    model = _Decay().float()
    x = np.linspace(0.05, 0.95, 21)
    x = x[np.abs(x - problem.interface) > 1e-6]
    time = np.array([0.0, 1e-4, 1e-3, 0.01, 0.05, 0.1])
    summary = scan_models(model, model, problem, x, time, torch.device("cpu"), batch_size=64)
    assert summary["strong_form_rmse"] < 1e-4
    assert summary["t0"]["strong_form_rmse"] < 1e-4
    assert len(summary["cells"]) == 30
    cells = [
        {"time": "early", "distance": "near", "time_index": 0, "distance_index": 0, "rmse": 1.0, "sum_sq": 4.0},
        {"time": "late", "distance": "far", "time_index": 1, "distance_index": 1, "rmse": 2.0, "sum_sq": 8.0},
    ]
    worse = compare_cells(cells, [{**cell, "rmse": cell["rmse"] * 2.0, "sum_sq": cell["sum_sq"] * 4.0} for cell in cells])
    assert [row["verdict"] for row in worse] == ["хуже", "хуже"]
    assert abs(sum(row["share_of_positive_excess"] for row in worse) - 1.0) < 1e-8
    assert abs(worse[0]["share_of_positive_excess"] - 12.0 / 36.0) < 1e-8
