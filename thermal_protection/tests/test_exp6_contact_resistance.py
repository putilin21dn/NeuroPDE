"""Проверки контактного сопротивления и модели измерений серии 6."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal_protection.inverse.contact_resistance import (
    Grid,
    Sensor,
    back_flux_readings,
    contact_problem,
    relative_uncertainty,
    sensitivities,
    sensor_readings,
)
from thermal_protection.inverse.estimators import fit_finite_volume, fit_pinn, remove_common_scale, synthetic_measurements
from thermal_protection.physics.layered_heating import heating_problem, tps_problem
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer
from thermal_protection.training.layered_heating import TrainConfig, build_layers, loss_components, sample_points

REFERENCES = Path(__file__).resolve().parents[1] / "experiments" / "E5" / "references"
TIMES = np.arange(100.0, 2000.1, 100.0)
FACES = (Sensor("tile", 50.8, 1), Sensor("pad", 50.8, 2))
COARSE = Grid(135, 401)


def test_steady_state_matches_series_resistances() -> None:
    resistance = 0.3
    problem = replace(heating_problem(5.0, 0.0), t_final=20.0, contact_resistance=resistance)
    solution = solve_nonlinear_two_layer(problem, 100, 2001)
    flux = -1.0 / (0.5 / 1.0 + resistance + 0.5 / 5.0)
    assert solution.interface_flux[-1] == pytest.approx(flux, rel=1e-5)
    jump = solution.interface_temperature_2 - solution.interface_temperature
    assert jump == pytest.approx(resistance * solution.interface_flux, abs=1e-12)
    assert solution.interface_temperature[-1] == pytest.approx(1.0 + 0.5 * flux, rel=1e-5)


def test_zero_resistance_reproduces_series_5() -> None:
    path = REFERENCES / "E5.4_li900_sip.npz"
    if not path.is_file():
        pytest.skip("series 5 references are not built")
    solution = solve_nonlinear_two_layer(tps_problem(), 810, 4001)
    with np.load(path) as saved:
        assert np.max(np.abs(solution.temperature - saved["temperature"])) < 1e-10
    assert np.allclose(solution.interface_temperature, solution.interface_temperature_2, atol=1e-13)


def test_sensors_see_the_physical_jump() -> None:
    resistance = 1e-2
    problem = contact_problem(resistance)
    readings = sensor_readings(problem, FACES, TIMES, COARSE)
    solution = solve_nonlinear_two_layer(problem, COARSE.n_cells, COARSE.n_times)
    info = problem.info
    flux = solution.interface_flux[-1] / info["contact_resistance_unit"] * info["temperature_scale_kelvin"]
    assert readings[-1, 0] - readings[-1, 1] == pytest.approx(-resistance * flux, rel=1e-9)


def test_back_flux_uses_the_same_physical_unit_as_the_interface() -> None:
    problem = contact_problem(1e-2)
    flux = back_flux_readings(problem, TIMES, COARSE)
    assert flux.shape == TIMES.shape
    assert np.all(np.isfinite(flux))
    assert float(np.max(np.abs(flux))) > 0.0
    scaled = contact_problem(1e-2 / 1.1, {name: math.log(1.1) for name in ("tile_k", "tile_c", "pad_k", "pad_c")})
    original_t = sensor_readings(problem, FACES, TIMES, COARSE)
    scaled_t = sensor_readings(scaled, FACES, TIMES, COARSE)
    scaled_q = back_flux_readings(scaled, TIMES, COARSE)
    assert np.max(np.abs(original_t - scaled_t)) < 1e-4
    assert np.max(np.abs(scaled_q / flux - 1.1)) < 0.05


def test_common_scale_of_properties_cannot_be_separated_from_resistance() -> None:
    """``k, C → αk, αC`` и ``R → R/α`` не меняют температуру."""
    shift = 0.15
    scales = {name: shift for name in ("tile_k", "tile_c", "pad_k", "pad_c")}
    original = sensor_readings(contact_problem(1e-2), FACES, TIMES, COARSE)
    rescaled = sensor_readings(contact_problem(1e-2 * np.exp(-shift), scales), FACES, TIMES, COARSE)
    assert np.max(np.abs(original - rescaled)) < 1e-6


def test_property_errors_only_increase_the_uncertainty() -> None:
    table = sensitivities(1e-2, FACES, TIMES, COARSE)
    result = relative_uncertainty(table, 0.5)
    assert 0.0 < result["noise_only"] < result["with_properties"]


def test_sensor_outside_its_layer_is_rejected() -> None:
    with pytest.raises(ValueError):
        sensor_readings(contact_problem(1e-2), (Sensor("wrong", 52.0, 1),), TIMES, COARSE)


SENSORS = (Sensor("tile", 47.8, 1), Sensor("pad", 52.832, 2))


def test_finite_volume_fit_recovers_resistance_from_clean_readings() -> None:
    data = synthetic_measurements(1e-2, SENSORS, TIMES, 0.0, 0)
    result = fit_finite_volume(data, fit_properties=False)
    assert result["converged"]
    assert result["resistance"] == pytest.approx(1e-2, rel=5e-3)


def test_contact_loss_has_the_sign_of_the_solver() -> None:
    """``T_2 - T_1 = R q``: потеря равна нулю именно при таком знаке."""
    problem = replace(heating_problem(), contact_resistance=0.2)
    config = TrainConfig(hidden_dim=8, num_hidden_layers=2, n_interior=16, n_boundary=8, n_interface=8)
    device = torch.device("cpu")
    points = sample_points(problem, config, 0, device)

    def fields(sign: float):
        # Поток -1 в обоих слоях: наклоны -1/k, скачок на стыке sign * R * q.
        layer_1 = lambda x, t: -(x - 0.5) + 0.0 * t  # noqa: E731
        layer_2 = lambda x, t: -(x - 0.5) / 5.0 + sign * 0.2 * (-1.0) + 0.0 * t  # noqa: E731
        return layer_1, layer_2

    assert loss_components(*fields(1.0), problem, points)["interface_temperature"] < 1e-12
    assert loss_components(*fields(-1.0), problem, points)["interface_temperature"] > 1e-2
    trainable = torch.tensor(0.2, requires_grad=True)
    layers = build_layers(problem, config, device)
    loss_components(*layers, problem, points, trainable)["interface_temperature"].backward()
    assert trainable.grad is not None and torch.isfinite(trainable.grad)


@pytest.mark.parametrize("fit_properties", [False, True])
def test_pinn_fit_updates_resistance(fit_properties: bool) -> None:
    data = synthetic_measurements(1e-2, SENSORS, TIMES, 0.5, 0)
    config = TrainConfig(
        hidden_dim=8, num_hidden_layers=2, n_interior=32, n_boundary=8, n_interface=8, adam_epochs=5, lbfgs_steps=1
    )
    *_, trajectory, report = fit_pinn(data, config, 0, torch.device("cpu"), fit_properties)
    assert trajectory.size == 6
    assert np.isfinite(report["resistance"]) and trajectory[0] != pytest.approx(1e-3, rel=1e-6)
    assert (any(report["log_scales"].values())) is fit_properties


def test_common_scale_is_set_by_the_prior() -> None:
    prior = torch.tensor([0.18, 0.10, 0.10, 0.10])
    raw = torch.tensor([0.3, -0.1, 0.05, 0.2])
    centered = remove_common_scale(raw, prior)
    shifted = remove_common_scale(raw + 0.7, prior)
    assert torch.allclose(centered, shifted, atol=1e-6)
    assert torch.allclose(centered - centered[0], raw - raw[0], atol=1e-6)
    for delta in (-0.01, 0.01):
        assert ((centered + delta) / prior).square().sum() > (centered / prior).square().sum()
