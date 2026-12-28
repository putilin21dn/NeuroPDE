"""Физика и потери стационарной двухслойной задачи. Обучение сюда не входит."""

from __future__ import annotations

import torch
from torch import nn

from thermal_protection.collocation.two_layer import sample_two_layer
from thermal_protection.losses.two_layer import compute_two_layer_losses
from thermal_protection.models.mlp import SpatialMLP
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerSteady


def test_analytical_temperature_on_each_layer() -> None:
    problem = TwoLayerSteady()
    assert problem.flux == 1.0 / 0.6
    assert problem.temperature_numpy(0.0) == 0.0
    assert problem.temperature_numpy(1.0) == 1.0
    assert abs(problem.temperature_numpy(0.25) - (5.0 / 12.0)) < 1e-12
    assert abs(problem.temperature_numpy(0.75) - (11.0 / 12.0)) < 1e-12


def test_analytical_temperature_is_continuous_at_interface() -> None:
    problem = TwoLayerSteady()
    left = problem.temperature_left + problem.slope_1 * problem.length_1
    right = problem.interface_temperature
    assert abs(left - right) < 1e-12
    assert abs(problem.temperature_numpy(problem.interface) - problem.interface_temperature) < 1e-12


def test_analytical_flux_is_continuous() -> None:
    problem = TwoLayerSteady()
    flux_1 = problem.conductivity_1 * problem.slope_1
    flux_2 = problem.conductivity_2 * problem.slope_2
    assert abs(flux_1 - problem.flux) < 1e-12
    assert abs(flux_2 - problem.flux) < 1e-12


def test_analytical_derivatives() -> None:
    problem = TwoLayerSteady()
    assert abs(problem.slope_1 - problem.flux / problem.conductivity_1) < 1e-12
    assert abs(problem.slope_2 - problem.flux / problem.conductivity_2) < 1e-12
    assert problem.slope_1 != problem.slope_2


def test_autograd_matches_piecewise_linear_solution() -> None:
    problem = TwoLayerSteady()
    x_1 = torch.linspace(0.05, 0.45, 7, dtype=torch.float64).view(-1, 1).requires_grad_(True)
    gradient_1 = partial(problem.temperature_1(x_1), x_1)
    assert torch.allclose(gradient_1, torch.full_like(gradient_1, problem.slope_1), atol=1e-10)
    assert torch.max(torch.abs(gradient_1 - gradient_1[0])).item() == 0.0

    x_2 = torch.linspace(0.55, 0.95, 7, dtype=torch.float64).view(-1, 1).requires_grad_(True)
    gradient_2 = partial(problem.temperature_2(x_2), x_2)
    assert torch.allclose(gradient_2, torch.full_like(gradient_2, problem.slope_2), atol=1e-10)

    x = torch.linspace(0.1, 0.9, 9, dtype=torch.float64).view(-1, 1).requires_grad_(True)
    cubic = x**3
    first = partial(cubic, x)
    second = partial(first, x)
    assert torch.allclose(first, 3.0 * x.square(), atol=1e-10)
    assert torch.allclose(second, 6.0 * x, atol=1e-10)


def test_each_loss_component_on_exact_and_perturbed_fields() -> None:
    problem = TwoLayerSteady()
    batch = sample_two_layer(problem, n_interior=16, n_interface=4, seed=1, device=torch.device("cpu"))
    exact = compute_two_layer_losses(_ExactLayer(problem, 1), _ExactLayer(problem, 2), batch, problem)
    for value in exact.values().values():
        assert value < 1e-8

    shifted = compute_two_layer_losses(_ShiftedLayer(problem), _ExactLayer(problem, 2), batch, problem)
    assert shifted.physics_1 < 1e-8
    assert shifted.physics_2 < 1e-8
    assert shifted.interface_flux < 1e-8
    assert abs(shifted.boundary - 0.01) < 1e-6
    assert abs(shifted.interface_temperature - 0.01) < 1e-6

    flat_second = compute_two_layer_losses(_ExactLayer(problem, 1), _FlatSecondLayer(problem), batch, problem)
    assert flat_second.physics_2 < 1e-8
    assert flat_second.interface_temperature < 1e-8
    assert abs(flat_second.interface_flux - problem.flux**2) < 1e-5


def test_collocation_points_stay_inside_layers() -> None:
    problem = TwoLayerSteady()
    batch = sample_two_layer(problem, n_interior=1000, n_interface=8, seed=3, device=torch.device("cpu"))
    assert torch.all(batch.x_interior_1 >= problem.x_left)
    assert torch.all(batch.x_interior_1 < problem.interface)
    assert torch.all(batch.x_interior_2 >= problem.interface)
    assert torch.all(batch.x_interior_2 < problem.x_right)
    assert torch.all(batch.x_interface == problem.interface)
    assert batch.x_left.item() == problem.x_left
    assert batch.x_right.item() == problem.x_right
    assert batch.x_interior_1.requires_grad
    assert batch.x_interior_2.requires_grad
    assert batch.x_interface.requires_grad


def test_one_optimizer_step_updates_both_networks() -> None:
    problem = TwoLayerSteady()
    torch.manual_seed(0)
    model_1 = SpatialMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5)
    model_2 = SpatialMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0)
    before_1 = [parameter.detach().clone() for parameter in model_1.parameters()]
    before_2 = [parameter.detach().clone() for parameter in model_2.parameters()]
    batch = sample_two_layer(problem, n_interior=32, n_interface=4, seed=0, device=torch.device("cpu"))
    optimizer = torch.optim.Adam(list(model_1.parameters()) + list(model_2.parameters()), lr=0.05)
    optimizer.zero_grad(set_to_none=True)
    loss = compute_two_layer_losses(model_1, model_2, batch, problem).weighted(
        {name: 1.0 for name in ("physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux")}
    )
    loss.backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model_1.parameters())
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model_2.parameters())
    optimizer.step()
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before_1, model_1.parameters(), strict=True))
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before_2, model_2.parameters(), strict=True))


class _ExactLayer(nn.Module):
    def __init__(self, problem: TwoLayerSteady, layer: int) -> None:
        super().__init__()
        self.problem = problem
        self.layer = layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer == 1:
            return self.problem.temperature_1(x)
        return self.problem.temperature_2(x)


class _ShiftedLayer(nn.Module):
    def __init__(self, problem: TwoLayerSteady) -> None:
        super().__init__()
        self.problem = problem

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.problem.temperature_1(x) + 0.1


class _FlatSecondLayer(nn.Module):
    def __init__(self, problem: TwoLayerSteady) -> None:
        super().__init__()
        self.problem = problem

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.problem.interface_temperature + 0.0 * x
