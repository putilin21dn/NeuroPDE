"""Проверки производных и manufactured solution до обучения."""

from __future__ import annotations

import math

import torch

from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.heat import conduction_divergence
from thermal_protection.physics.problems import ConstantDiffusivityHeat, LinearConductivityHeat


def _field(count: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    x = torch.rand(count, 1, generator=generator, dtype=torch.float64).requires_grad_(True)
    t = torch.rand(count, 1, generator=generator, dtype=torch.float64).requires_grad_(True)
    return x, t


def test_autograd_matches_constant_diffusivity_solution() -> None:
    problem = ConstantDiffusivityHeat()
    x, t = _field()
    temperature = problem.exact(x, t)
    temperature_t = partial(temperature, t)
    temperature_x = partial(temperature, x)
    temperature_xx = partial(temperature_x, x)
    expected_t = -torch.exp(-t) * torch.sin(2.0 * math.pi * x)
    expected_xx = -(2.0 * math.pi) ** 2 * temperature
    assert torch.allclose(temperature_t, expected_t, atol=1e-10, rtol=1e-10)
    assert torch.allclose(temperature_xx, expected_xx, atol=1e-10, rtol=1e-10)
    residual = temperature_t - problem.diffusivity * temperature_xx
    assert torch.max(torch.abs(residual)).item() < 1e-10


def test_flux_divergence_keeps_conductivity_derivative() -> None:
    x, t = _field()
    temperature = torch.sin(math.pi * x) * torch.exp(-t)
    temperature_x = partial(temperature, x)
    temperature_xx = partial(temperature_x, x)
    beta = 0.2
    conductivity = 1.0 + beta * temperature
    flux = conductivity * temperature_x
    divergence = partial(flux, x)
    expanded = conduction_divergence(
        temperature_x,
        temperature_xx,
        conductivity,
        torch.full_like(temperature, beta),
    )
    assert torch.allclose(divergence, expanded, atol=1e-10, rtol=1e-10)
    without_chain_rule = conductivity * temperature_xx
    assert torch.max(torch.abs(divergence - without_chain_rule)).item() > 1e-3


def test_manufactured_source_cancels_nonlinear_residual() -> None:
    problem = LinearConductivityHeat()
    x, t = _field()

    class ExactField(torch.nn.Module):
        def forward(self, x_value: torch.Tensor, t_value: torch.Tensor) -> torch.Tensor:
            return problem.exact(x_value, t_value)

    residual = problem.residual(ExactField(), x, t)
    assert torch.max(torch.abs(residual)).item() < 1e-9


def test_coordinate_mlp_second_derivative_is_finite() -> None:
    model = CoordinateMLP(hidden_dim=8, num_hidden_layers=2)
    x = torch.linspace(0.0, 1.0, 16).view(-1, 1).requires_grad_(True)
    t = torch.full_like(x, 0.3).requires_grad_(True)
    temperature = model(x, t)
    temperature_x = partial(temperature, x)
    temperature_xx = partial(temperature_x, x)
    assert torch.isfinite(temperature_xx).all()
