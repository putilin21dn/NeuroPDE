"""Проверки восстановления ``k_i(T)`` серии 8."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from thermal_protection.inverse.conductivity import (
    CHOSEN_DEGREES,
    START_FACTOR,
    TABLE_DEGREES,
    TrainablePolynomialMaterial,
    conductivity_errors,
    fit_finite_volume,
    pack_capacity,
    pack_coefficients,
    physical_conductivity,
    sensor_loss,
    start_coefficients,
    synthetic_measurements,
    table_problem,
    with_capacity,
    with_capacity_scale,
    with_conductivity,
    with_layer_capacity_scales,
)
from thermal_protection.inverse.contact_resistance import Sensor
from thermal_protection.inverse.estimators import ScaledMaterial
from thermal_protection.physics.layered_heating import tps_problem

TIMES = np.arange(100.0, 2000.1, 100.0)
SENSORS = (Sensor("tile", 47.8, 1), Sensor("pad", 52.832, 2))


def test_scaled_material_is_unchanged() -> None:
    problem = tps_problem()
    material = ScaledMaterial(problem.material_1, torch.tensor(0.0), torch.tensor(0.0))
    theta = torch.tensor([0.0, 0.2, 0.5])
    assert torch.allclose(material.thermal_conductivity(theta), problem.material_1.thermal_conductivity(theta))


def test_trainable_material_matches_polynomial_and_keeps_capacity() -> None:
    problem = table_problem(CHOSEN_DEGREES)
    coefficients = torch.nn.Parameter(torch.tensor(problem.material_1.conductivity, dtype=torch.float64))
    trainable = TrainablePolynomialMaterial(coefficients, problem.material_1.capacity, "tile")
    theta = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
    assert torch.allclose(trainable.thermal_conductivity(theta), problem.material_1.thermal_conductivity(theta))
    assert torch.allclose(
        trainable.volumetric_heat_capacity(theta), problem.material_1.volumetric_heat_capacity(theta)
    )
    coefficients.data *= 1.1
    assert not torch.allclose(trainable.thermal_conductivity(theta), problem.material_1.thermal_conductivity(theta))
    scaled = TrainablePolynomialMaterial(
        torch.tensor(problem.material_1.conductivity, dtype=torch.float64),
        problem.material_1.capacity,
        "tile",
        1.1,
    )
    assert torch.allclose(
        scaled.volumetric_heat_capacity(theta),
        1.1 * problem.material_1.volumetric_heat_capacity(theta),
    )


def test_chosen_polynomials_stay_positive() -> None:
    problem = table_problem(CHOSEN_DEGREES)
    kelvin = np.linspace(300.0, 1300.0, 201)
    assert np.min(physical_conductivity(problem, problem.material_1, kelvin)) > 0.0
    pad = np.linspace(300.0, 457.0, 158)
    assert np.min(physical_conductivity(problem, problem.material_2, pad)) > 0.0
    started = with_conductivity(problem, start_coefficients(problem), 0.0)
    assert np.min(physical_conductivity(problem, started.material_1, kelvin)) > 0.0
    assert START_FACTOR < 1.0


def test_finite_volume_fit_recovers_coefficients_from_clean_readings() -> None:
    truth = table_problem(CHOSEN_DEGREES)
    data = synthetic_measurements(truth, 0.0, SENSORS, TIMES, 0.0, 0)
    result = fit_finite_volume(data, truth, 0.0, curvature_weight=0.0, fit_resistance=False)
    recovered = np.concatenate((result["coefficients"]["tile"], result["coefficients"]["pad"]))
    target = pack_coefficients(truth)
    assert result["converged"]
    assert result["positive"]
    assert recovered == pytest.approx(target, rel=5e-2, abs=5e-3)
    assert result["errors"]["tile_rmse"] < 0.05
    assert result["errors"]["pad_rmse"] < 0.05
    assert result["errors"]["tile_min_k"] > 0.0
    assert result["errors"]["pad_min_k"] > 0.0


def test_capacity_roundtrip_and_scale() -> None:
    problem = table_problem(CHOSEN_DEGREES)
    packed = pack_capacity(problem)
    restored = with_capacity(problem, packed)
    assert restored.material_1.capacity == pytest.approx(problem.material_1.capacity)
    assert restored.material_2.capacity == pytest.approx(problem.material_2.capacity)
    scaled = with_capacity_scale(problem, 1.1)
    assert pack_capacity(scaled) == pytest.approx(1.1 * packed)
    assert pack_coefficients(scaled) == pytest.approx(pack_coefficients(problem))
    layered = with_layer_capacity_scales(problem, 1.1, 0.9)
    assert pack_capacity(layered)[: len(problem.material_1.capacity)] == pytest.approx(
        1.1 * packed[: len(problem.material_1.capacity)]
    )
    assert pack_capacity(layered)[len(problem.material_1.capacity) :] == pytest.approx(
        0.9 * packed[len(problem.material_1.capacity) :]
    )


def test_reduced_polynomials_differ_from_table_degrees() -> None:
    table = table_problem(TABLE_DEGREES)
    chosen = table_problem(CHOSEN_DEGREES)
    errors = conductivity_errors(table, chosen)
    assert errors["tile_rmse"] > 0.01
    assert errors["pad_rmse"] > 0.01


def test_adaptive_sensor_loss_upweights_the_worst_point() -> None:
    class Constant(torch.nn.Module):
        def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(t)

    times = torch.zeros(3, 1)
    observed = [(Constant(), times, torch.tensor([[0.0], [0.0], [3.0]]))]
    plain = sensor_loss(observed, times, adaptive=False)
    adaptive = sensor_loss(observed, times, adaptive=True)
    assert plain == pytest.approx(3.0)
    assert adaptive > plain
