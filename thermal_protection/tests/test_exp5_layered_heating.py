"""Проверки постановок, решателя и потерь серии 5."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.physics.layered_heating import (
    CASES,
    eigenmode_problem,
    heating_problem,
    manufactured_problem,
    quintic_ramp,
    sine_problem,
    tps_problem,
    truncated_sine_problem,
)
from thermal_protection.physics.tps_materials import SIP_MULTIPLE_USE_LIMIT, PolynomialMaterial
from thermal_protection.solvers.finite_difference import TwoLayerMedium, cell_centers, solve_two_layer_backward_euler
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, build_layers, loss_components, sample_points, state_and_flux


def _exact_table(problem, solution) -> np.ndarray:
    tt, xx = np.meshgrid(solution.t, solution.x, indexing="ij")
    x, t = torch.from_numpy(xx.reshape(-1, 1).copy()), torch.from_numpy(tt.reshape(-1, 1).copy())
    values = torch.where(x < problem.interface, problem.exact_1(x, t), problem.exact_2(x, t))
    return values.numpy().reshape(tt.shape)


@pytest.mark.parametrize("factory", [eigenmode_problem, manufactured_problem])
def test_solver_is_second_order_against_exact_solution(factory) -> None:
    problem = factory()
    errors = []
    for cells, times in ((40, 41), (80, 81), (160, 161)):
        solution = solve_nonlinear_two_layer(problem, cells, times)
        errors.append(float(np.sqrt(np.mean((solution.temperature - _exact_table(problem, solution)) ** 2))))
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert min(orders) > 1.7
    assert errors[-1] < 1e-3


@pytest.mark.parametrize("factory", [eigenmode_problem, manufactured_problem])
def test_exact_fields_satisfy_equation_and_interface(factory) -> None:
    problem = factory()
    t = torch.linspace(0.0, problem.t_final, 9, dtype=torch.float64).view(-1, 1)
    face = torch.full_like(t, problem.interface).requires_grad_(True)
    value_1, flux_1 = state_and_flux(problem.exact_1, face, t, problem.material_1)
    value_2, flux_2 = state_and_flux(problem.exact_2, face, t, problem.material_2)
    assert torch.max(torch.abs(value_1 - value_2)) < 1e-12
    assert torch.max(torch.abs(flux_1 - flux_2)) < 1e-11
    for exact, material, source, x0 in (
        (problem.exact_1, problem.material_1, problem.source_1, 0.2),
        (problem.exact_2, problem.material_2, problem.source_2, 0.8),
    ):
        x = torch.full_like(t, x0).requires_grad_(True)
        time = t.clone().requires_grad_(True)
        residual = layer_residual(exact, x, time, material)
        if source is not None:
            residual = residual - source(x, time)
        assert torch.max(torch.abs(residual)) < 1e-10


def test_corner_is_incompatible_only_for_the_sine() -> None:
    for problem, compatible in ((sine_problem(), False), (eigenmode_problem(), True), (heating_problem(), True)):
        rates = []
        for initial, material in ((problem.initial_1, problem.material_1), (problem.initial_2, problem.material_2)):
            x = torch.full((1, 1), problem.interface, dtype=torch.float64, requires_grad=True)
            values = initial(x) + 0.0 * x
            slope = torch.autograd.grad(values.sum(), x, create_graph=True)[0]
            if not slope.requires_grad:
                rates.append(0.0)
                continue
            curvature = torch.autograd.grad(slope.sum(), x, allow_unused=True)[0]
            rates.append(0.0 if curvature is None else float(material.conductivity[0] * curvature))
        assert (abs(rates[0] - rates[1]) < 1e-9) is compatible


def test_solver_matches_the_experiment_4_scheme() -> None:
    problem = sine_problem()
    new = solve_nonlinear_two_layer(problem, 200, 2001)
    medium = TwoLayerMedium(n_cells=200)
    zeros = np.zeros(2001)
    old = solve_two_layer_backward_euler(medium, new.t, np.sin(np.pi * cell_centers(medium)), zeros, zeros)
    assert np.max(np.abs(new.temperature - old.temperature)) < 2e-3
    assert np.max(np.abs(new.temperature[1000:] - old.temperature[1000:])) < 5e-4


def test_steady_flux_is_uniform_for_nonlinear_conductivity() -> None:
    """При больших временах поток обоих слоёв равен потоку преобразования Кирхгофа."""
    from dataclasses import replace

    problem = replace(heating_problem(5.0, 1.0), t_final=20.0)
    solution = solve_nonlinear_two_layer(problem, 200, 2001)
    face = solution.interface_temperature[-1]
    potential = lambda value: value + 0.5 * value**2  # noqa: E731
    flux_1 = (potential(face) - potential(1.0)) / 0.5
    flux_2 = 5.0 * (potential(0.0) - potential(face)) / 0.5
    assert abs(flux_1 - flux_2) < 1e-4 * abs(flux_1)
    assert abs(solution.interface_flux[-1] - flux_1) < 1e-4 * abs(flux_1)


def test_ramp_starts_flat_and_ends_at_one() -> None:
    t = torch.tensor([[0.0], [1e-4], [1.0], [2.0]], dtype=torch.float64)
    values = quintic_ramp(t, 1.0).reshape(-1)
    assert values[0] == 0.0 and values[1] < 1e-10
    assert values[2] == 1.0 and values[3] == 1.0


def test_tps_fit_stays_inside_measurement_uncertainty() -> None:
    errors = tps_problem().info["fit_max_relative_error"]
    assert errors["tile_k"] < 0.18 and errors["tile_c"] < 0.10
    assert errors["pad_k"] < 0.05 and errors["pad_c"] < 0.05


def test_polynomial_material_matches_numpy() -> None:
    material = PolynomialMaterial((1.0, 0.3, -0.1), (2.0, 0.5))
    theta = np.linspace(0.0, 1.0, 11)
    tensor = torch.from_numpy(theta)
    assert np.allclose(material.thermal_conductivity(tensor).numpy(), material.conductivity_numpy(theta))
    assert np.allclose(material.volumetric_heat_capacity(tensor).numpy(), material.capacity_numpy(theta))


@pytest.mark.parametrize("case", list(CASES))
def test_loss_is_finite_and_initial_condition_is_exact(case: str) -> None:
    problem = CASES[case]()
    config = TrainConfig(hidden_dim=8, num_hidden_layers=2, n_interior=32, n_boundary=8, n_interface=8)
    device = torch.device("cpu")
    layer_1, layer_2 = build_layers(problem, config, device)
    losses = loss_components(layer_1, layer_2, problem, sample_points(problem, config, 0, device))
    total = sum(losses.values())
    total.backward()
    assert all(torch.isfinite(value) for value in losses.values())
    assert ("right_flux" in losses) is (problem.right is None)
    x = torch.linspace(0.0, problem.interface, 5).view(-1, 1)
    assert torch.equal(layer_1(x, torch.zeros_like(x)), problem.initial_1(x))


def test_tps_temperatures_stay_inside_the_tables() -> None:
    problem = tps_problem()
    solution = solve_nonlinear_two_layer(problem, 270, 1001)
    kelvin = problem.info["initial_kelvin"] + problem.info["temperature_scale_kelvin"] * solution.temperature
    pad = solution.x > problem.interface
    assert kelvin[:, pad].max() < SIP_MULTIPLE_USE_LIMIT
    assert kelvin[:, ~pad].max() < problem.info["fit_range_kelvin"]["tile_c"][1]


def test_insulated_back_adds_a_flux_condition() -> None:
    problem = tps_problem(insulated_back=True)
    config = TrainConfig(hidden_dim=8, num_hidden_layers=2, n_interior=32, n_boundary=8, n_interface=8)
    device = torch.device("cpu")
    losses = loss_components(*build_layers(problem, config, device), problem, sample_points(problem, config, 0, device))
    assert torch.isfinite(losses["right_flux"])


def test_truncated_sine_is_close_to_sine_and_compatible() -> None:
    problem = truncated_sine_problem()
    x_1 = torch.linspace(0.0, 0.5, 201, dtype=torch.float64).view(-1, 1)
    x_2 = torch.linspace(0.5, 1.0, 201, dtype=torch.float64).view(-1, 1)
    assert (problem.initial_1(x_1) - torch.sin(torch.pi * x_1)).abs().max() < 0.05
    assert (problem.initial_2(x_2) - torch.sin(torch.pi * x_2)).abs().max() < 0.05

    rates, fluxes = [], []
    for exact, material in ((problem.exact_1, problem.material_1), (problem.exact_2, problem.material_2)):
        x = torch.full((1, 1), 0.5, dtype=torch.float64, requires_grad=True)
        t = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
        value = exact(x, t)
        rates.append(torch.autograd.grad(value, t, retain_graph=True)[0].item())
        fluxes.append((material.thermal_conductivity(value) * torch.autograd.grad(value, x)[0]).item())
    assert abs(rates[0] - rates[1]) < 1e-8 * abs(rates[0])
    assert abs(fluxes[0] - fluxes[1]) < 1e-8


def test_truncated_sine_matches_the_finite_volume_solution() -> None:
    problem = truncated_sine_problem()
    solution = solve_nonlinear_two_layer(problem, 400, 2001)
    x = torch.from_numpy(solution.x).view(-1, 1)
    t = torch.full_like(x, float(solution.t[-1]))
    exact = torch.where(x < problem.interface, problem.exact_1(x, t), problem.exact_2(x, t)).numpy().reshape(-1)
    assert abs(solution.temperature[-1] - exact).max() < 1e-4 * abs(exact).max()
