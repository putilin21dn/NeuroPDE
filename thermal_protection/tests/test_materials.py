"""Интерфейс материала и потоковая невязка. Обучение сюда не входит."""

from __future__ import annotations

import math

import torch
from torch import nn

from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.heat import conduction_divergence
from thermal_protection.physics.materials import (
    ConstantMaterial,
    ExponentialConductivityMaterial,
    LinearConductivityMaterial,
)
from thermal_protection.physics.multilayer import TwoLayerSteady
from thermal_protection.losses.transient_two_layer import layer_residual


def test_constant_conductivity_matches_scalar_second_derivative() -> None:
    material = ConstantMaterial(conductivity=1.7, density=1.3, specific_heat=0.8)
    x, t = _field()
    temperature = torch.sin(math.pi * x) * torch.exp(-t)
    temperature_t = partial(temperature, t)
    temperature_x = partial(temperature, x)
    temperature_xx = partial(temperature_x, x)

    class Field(nn.Module):
        def forward(self, x_value: torch.Tensor, t_value: torch.Tensor) -> torch.Tensor:
            return torch.sin(math.pi * x_value) * torch.exp(-t_value)

    residual = layer_residual(Field(), x, t, material)
    expected = material.density * material.specific_heat * temperature_t - material.conductivity * temperature_xx
    assert torch.allclose(residual, expected, atol=1e-10, rtol=1e-10)
    assert material.thermal_conductivity(temperature).shape == temperature.shape
    assert material.volumetric_heat_capacity(temperature).shape == temperature.shape


def test_constant_material_does_not_change_steady_flux() -> None:
    problem = TwoLayerSteady()
    assert abs(problem.flux - 5.0 / 3.0) < 1e-12
    assert abs(problem.interface_temperature - 5.0 / 6.0) < 1e-12


def test_linear_and_exponential_have_different_values_and_shapes() -> None:
    temperature = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    linear = LinearConductivityMaterial(k0=2.0, alpha=0.1)
    exponential = ExponentialConductivityMaterial(k0=2.0, alpha=0.1)
    linear_values = linear.thermal_conductivity(temperature)
    exponential_values = exponential.thermal_conductivity(temperature)
    assert linear_values.shape == temperature.shape
    assert exponential_values.shape == temperature.shape
    assert torch.allclose(linear_values, torch.tensor([[2.0], [2.2]], dtype=torch.float64))
    assert torch.allclose(exponential_values[0], torch.tensor([2.0], dtype=torch.float64))
    expected_hot = 2.0 * math.exp(0.1)
    assert abs(float(exponential_values[1]) - expected_hot) < 1e-12
    assert not torch.allclose(linear_values, exponential_values)


def test_autograd_flux_residual_keeps_conductivity_derivative() -> None:
    x, t = _field()
    linear = LinearConductivityMaterial(k0=1.5, alpha=0.25, density=1.2, specific_heat=0.5)
    exponential = ExponentialConductivityMaterial(k0=0.8, alpha=-0.3, density=1.0, specific_heat=1.0)

    class Field(nn.Module):
        def forward(self, x_value: torch.Tensor, t_value: torch.Tensor) -> torch.Tensor:
            return torch.sin(math.pi * x_value) * torch.exp(-0.4 * t_value)

    for material, derivative_of_k in (
        (linear, lambda temperature: material.k0 * material.alpha),
        (exponential, lambda temperature: material.alpha * material.thermal_conductivity(temperature)),
    ):
        temperature = Field()(x, t)
        temperature_t = partial(temperature, t)
        temperature_x = partial(temperature, x)
        temperature_xx = partial(temperature_x, x)
        conductivity = material.thermal_conductivity(temperature)
        expanded = material.density * material.specific_heat * temperature_t - conduction_divergence(
            temperature_x,
            temperature_xx,
            conductivity,
            derivative_of_k(temperature) * torch.ones_like(temperature),
        )
        residual = layer_residual(Field(), x, t, material)
        without_chain_rule = (
            material.density * material.specific_heat * temperature_t - conductivity * temperature_xx
        )
        assert torch.allclose(residual, expanded, atol=1e-9, rtol=1e-9)
        assert torch.max(torch.abs(residual - without_chain_rule)).item() > 1e-3


def test_exact_constant_mode_has_zero_flux_residual() -> None:
    material = ConstantMaterial(conductivity=1.4, density=1.1, specific_heat=0.9)
    diffusivity = material.conductivity / (material.density * material.specific_heat)
    x, t = _field()

    class Field(nn.Module):
        def forward(self, x_value: torch.Tensor, t_value: torch.Tensor) -> torch.Tensor:
            return torch.sin(math.pi * x_value) * torch.exp(-diffusivity * math.pi**2 * t_value)

    residual = layer_residual(Field(), x, t, material)
    assert torch.max(torch.abs(residual)).item() < 1e-9


def _field(count: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(5)
    x = torch.rand(count, 1, generator=generator, dtype=torch.float64).requires_grad_(True)
    t = torch.rand(count, 1, generator=generator, dtype=torch.float64).requires_grad_(True)
    return x, t
