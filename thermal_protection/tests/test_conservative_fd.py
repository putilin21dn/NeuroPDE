"""Консервативная двухслойная схема. PINN в этих проверках не используется."""

from __future__ import annotations

import numpy as np

from thermal_protection.evaluation import field_metrics
from thermal_protection.physics.multilayer import TwoLayerSteady, TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerMedium,
    face_flux_temperature_dependent,
    harmonic_face_conductivity,
    solve_two_layer_backward_euler,
    solve_two_layer_steady,
)


def test_harmonic_mean_matches_resistance_formula() -> None:
    equal = harmonic_face_conductivity(1.0, 5.0, 0.25, 0.25)
    assert abs(equal - (2.0 * 1.0 * 5.0) / (1.0 + 5.0)) < 1e-12
    stretched = harmonic_face_conductivity(1.0, 5.0, 0.2, 0.4)
    assert abs(stretched - (0.6 / (0.2 / 1.0 + 0.4 / 5.0))) < 1e-12
    same = harmonic_face_conductivity(3.0, 3.0, 0.1, 0.2)
    assert abs(same - 3.0) < 1e-12


def test_temperature_dependent_face_is_not_a_solver() -> None:
    try:
        face_flux_temperature_dependent()
    except NotImplementedError as exc:
        assert "k(T)" in str(exc)
    else:
        raise AssertionError("nonlinear face flux must stay unimplemented")


def test_interface_flux_matches_harmonic_definition_and_both_sides() -> None:
    result = _run(n_cells=8, n_times=5, conductivity=(1.0, 5.0), density=(1.2, 0.8), heat=(0.9, 1.4))
    assert abs(result.interface_conductivity - (2.0 * 1.0 * 5.0) / 6.0) < 1e-12
    left = result.n_left - 1
    right = result.n_left
    reconstructed = result.interface_conductivity * (result.temperature[:, right] - result.temperature[:, left]) / result.dx
    assert np.max(np.abs(reconstructed - result.interface_flux)) < 1e-12
    assert np.max(np.abs(result.interface_temperature_gap)) < 1e-10


def test_energy_balance_with_unequal_properties() -> None:
    result = _run(
        n_cells=10,
        n_times=7,
        conductivity=(1.0, 5.0),
        density=(1.2, 0.7),
        heat=(0.9, 1.4),
        temperature_left=0.2,
        temperature_right=-0.1,
        initial_value=0.4,
    )
    scale = max(float(np.max(np.abs(result.energy))), 1e-12)
    assert np.max(np.abs(result.energy_balance_error)) / scale < 1e-8
    _assert_layer_balance(result, density=(1.2, 0.7), heat=(0.9, 1.4))


def test_initial_condition_is_kept() -> None:
    result = _run(n_cells=12, n_times=4)
    expected = np.sin(np.pi * result.x)
    assert np.max(np.abs(result.temperature[0] - expected)) < 1e-14
    assert np.array_equal(result.left_values, np.zeros(4))
    assert np.array_equal(result.right_values, np.zeros(4))


def test_dirichlet_steady_state_matches_analytical_profile() -> None:
    medium = TwoLayerMedium(conductivity_1=1.0, conductivity_2=5.0, n_cells=20)
    temperature = solve_two_layer_steady(medium, temperature_left=0.0, temperature_right=1.0)
    exact = TwoLayerSteady().temperature_numpy(_centers(medium))
    assert np.max(np.abs(temperature - exact)) < 1e-8

    uniform = TwoLayerMedium(conductivity_1=2.0, conductivity_2=2.0, n_cells=16, interface=0.25)
    linear = solve_two_layer_steady(uniform, temperature_left=0.0, temperature_right=1.0)
    assert np.max(np.abs(linear - _centers(uniform))) < 1e-10


def test_zero_state_is_preserved() -> None:
    medium = TwoLayerMedium(n_cells=8)
    t = np.linspace(0.0, 0.2, 6)
    zeros = np.zeros(medium.n_cells)
    result = solve_two_layer_backward_euler(medium, t, zeros, np.zeros(t.size), np.zeros(t.size))
    assert np.max(np.abs(result.temperature)) < 1e-14
    assert np.max(np.abs(result.interface_flux)) < 1e-14
    assert np.max(np.abs(result.energy)) < 1e-14


def test_convergence_when_dx_and_dt_decrease() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0)
    both = [_homogeneous_error(problem, n_cells, n_times) for n_cells, n_times in ((16, 17), (32, 33), (64, 65))]
    space = [_homogeneous_error(problem, n_cells, 129) for n_cells in (16, 32, 64)]
    time = [_homogeneous_error(problem, 96, n_times) for n_times in (9, 17, 33)]
    assert both[1] < both[0]
    assert both[2] < both[1]
    assert space[1] < space[0]
    assert space[2] < space[1]
    assert time[1] < time[0]
    assert time[2] < time[1]
    assert both[-1] < 5e-3


def test_homogeneous_solution_does_not_depend_on_artificial_interface() -> None:
    fields = []
    for interface in (0.25, 0.5, 0.75):
        medium = TwoLayerMedium(
            interface=interface,
            conductivity_1=1.3,
            conductivity_2=1.3,
            density_1=0.8,
            density_2=0.8,
            specific_heat_1=1.1,
            specific_heat_2=1.1,
            n_cells=32,
        )
        t = np.linspace(0.0, 0.05, 21)
        initial = np.sin(np.pi * _centers(medium))
        result = solve_two_layer_backward_euler(
            medium,
            t,
            initial,
            np.zeros(t.size),
            np.zeros(t.size),
        )
        fields.append(result.temperature)
    assert np.max(np.abs(fields[0] - fields[1])) < 1e-12
    assert np.max(np.abs(fields[1] - fields[2])) < 1e-12


def test_equal_layer_parameters_match_exact_sine() -> None:
    problem = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0, t_final=0.1)
    error = _homogeneous_error(problem, n_cells=80, n_times=401)
    assert error < 2e-3


def test_interface_off_a_face_is_rejected() -> None:
    medium = TwoLayerMedium(n_cells=5, interface=0.5)
    try:
        solve_two_layer_steady(medium, 0.0, 0.0)
    except ValueError as exc:
        assert "cell face" in str(exc)
    else:
        raise AssertionError("a face mismatch must be rejected")


def _homogeneous_error(problem: TwoLayerTransient, n_cells: int, n_times: int) -> float:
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
        n_cells=n_cells,
    )
    t = np.linspace(problem.t_min, problem.t_final, n_times)
    x = _centers(medium)
    result = solve_two_layer_backward_euler(
        medium,
        t,
        problem.initial_numpy(x),
        np.full(n_times, problem.temperature_left),
        np.full(n_times, problem.temperature_right),
    )
    exact = problem.homogeneous_exact_numpy(x[None, :], t[:, None])
    return field_metrics(result.temperature, exact).rmse


def _assert_layer_balance(result, density: tuple[float, float], heat: tuple[float, float]) -> None:
    capacity_1 = density[0] * heat[0]
    capacity_2 = density[1] * heat[1]
    left = result.n_left
    change_1 = capacity_1 * result.dx * np.sum(np.diff(result.temperature[:, :left], axis=0), axis=1)
    change_2 = capacity_2 * result.dx * np.sum(np.diff(result.temperature[:, left:], axis=0), axis=1)
    expected_1 = result.dt * (result.interface_flux[1:] - result.left_boundary_flux[1:])
    expected_2 = result.dt * (result.right_boundary_flux[1:] - result.interface_flux[1:])
    assert np.max(np.abs(change_1 - expected_1)) < 1e-8
    assert np.max(np.abs(change_2 - expected_2)) < 1e-8


def _run(
    n_cells: int,
    n_times: int,
    conductivity: tuple[float, float] = (1.0, 5.0),
    density: tuple[float, float] = (1.0, 1.0),
    heat: tuple[float, float] = (1.0, 1.0),
    temperature_left: float = 0.0,
    temperature_right: float = 0.0,
    initial_value: float | None = None,
):
    medium = TwoLayerMedium(
        conductivity_1=conductivity[0],
        conductivity_2=conductivity[1],
        density_1=density[0],
        density_2=density[1],
        specific_heat_1=heat[0],
        specific_heat_2=heat[1],
        n_cells=n_cells,
    )
    t = np.linspace(0.0, 0.1, n_times)
    x = _centers(medium)
    initial = np.full(n_cells, initial_value) if initial_value is not None else np.sin(np.pi * x)
    return solve_two_layer_backward_euler(
        medium,
        t,
        initial,
        np.full(n_times, temperature_left),
        np.full(n_times, temperature_right),
    )


def _centers(medium: TwoLayerMedium) -> np.ndarray:
    dx = (medium.x_right - medium.x_left) / medium.n_cells
    return medium.x_left + (np.arange(medium.n_cells) + 0.5) * dx
