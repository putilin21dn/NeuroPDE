"""Восстановление ``R_c``: подбор под конечные объёмы и PINN с обучаемым ``ln R_c``.

Оба метода получают одни и те же показания и номинальные свойства и стартуют
с ``START_RESISTANCE``, то есть с почти идеального контакта.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.optimize import least_squares

from thermal_protection.inverse.contact_resistance import (
    PROPERTY_PRIOR,
    Grid,
    Sensor,
    contact_problem,
    sensor_readings,
)
from thermal_protection.physics.tps_materials import PolynomialMaterial
from thermal_protection.training.layered_heating import (
    TrainConfig,
    build_layers,
    initial_weights,
    loss_components,
    optimize,
    sample_points,
)

START_RESISTANCE = 1e-3
RESISTANCE_BOUNDS = (1e-5, 1.0)
RESISTANCE_LR = 1e-2
PROPERTY_LR = 1e-3
ZERO_NOISE_SIGMA = 0.5
DATA_GRID = Grid(540, 2001)
FIT_GRID = Grid(270, 501)


@dataclass(frozen=True)
class Measurements:
    sensors: tuple[Sensor, ...]
    times: np.ndarray
    kelvin: np.ndarray
    noise_kelvin: float


def synthetic_measurements(
    resistance: float,
    sensors: Sequence[Sensor],
    times: np.ndarray,
    noise_kelvin: float,
    seed: int,
    log_scales: Mapping[str, float] | None = None,
) -> Measurements:
    """Показания на мелкой сетке ``DATA_GRID`` с независимым гауссовым шумом."""
    clean = sensor_readings(contact_problem(resistance, log_scales), sensors, times, DATA_GRID)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, clean.shape) * noise_kelvin
    return Measurements(tuple(sensors), times, clean + noise, noise_kelvin)


def fit_finite_volume(data: Measurements, fit_properties: bool) -> dict[str, object]:
    """Наименьшие квадраты по ``ln R_c``; при ``fit_properties`` ещё и по свойствам с априорными погрешностями."""
    sigma = data.noise_kelvin or ZERO_NOISE_SIGMA
    names = list(PROPERTY_PRIOR) if fit_properties else []
    prior = np.array([PROPERTY_PRIOR[name] for name in names])
    calls = 0

    def residuals(parameters: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        problem = contact_problem(math.exp(parameters[0]), dict(zip(names, parameters[1:], strict=True)))
        misfit = (sensor_readings(problem, data.sensors, data.times, FIT_GRID) - data.kelvin).reshape(-1) / sigma
        return np.concatenate((misfit, parameters[1:] / prior))

    low, high = (math.log(value) for value in RESISTANCE_BOUNDS)
    start = np.array([math.log(START_RESISTANCE), *np.zeros(len(names))])
    bounds = ([low, *[-1.0] * len(names)], [high, *[1.0] * len(names)])
    # Абсолютный шаг 0.01: шаг scipy относителен параметру, а здесь параметры — логарифмы.
    def jacobian(parameters: np.ndarray) -> np.ndarray:
        columns = []
        for index in range(parameters.size):
            shift = np.zeros_like(parameters)
            shift[index] = 0.01
            columns.append((residuals(parameters + shift) - residuals(parameters - shift)) / 0.02)
        return np.column_stack(columns)

    result = least_squares(residuals, start, jac=jacobian, bounds=bounds, xtol=1e-8, ftol=1e-10)
    covariance = np.linalg.inv(result.jac.T @ result.jac)
    return {
        "resistance": math.exp(result.x[0]),
        "relative_sigma": float(covariance[0, 0] ** 0.5),
        "log_scales": dict(zip(names, map(float, result.x[1:]), strict=True)),
        "misfit_rms_kelvin": float(np.sqrt(np.mean(result.fun[: data.kelvin.size] ** 2)) * sigma),
        "converged": bool(result.success),
        "solver_calls": calls,
    }


@dataclass(frozen=True)
class ScaledMaterial:
    """Материал с обучаемыми множителями ``exp(log_k)`` и ``exp(log_c)``."""

    base: PolynomialMaterial
    log_k: torch.Tensor
    log_c: torch.Tensor

    def thermal_conductivity(self, temperature: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_k) * self.base.thermal_conductivity(temperature)

    def volumetric_heat_capacity(self, temperature: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_c) * self.base.volumetric_heat_capacity(temperature)


def remove_common_scale(raw: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Вычитает общий сдвиг, на который априорное слагаемое указывает точно.

    Сдвиг всех ``ln``-множителей вместе с ``-ln R_c`` не меняет температуру, так
    что его лучшее значение даёт только априорная часть: взвешенное среднее
    ``s/σ_s²`` равно нулю. Градиентный спуск это направление не удерживает.
    """
    precision = prior**-2
    return raw - (raw * precision).sum() / precision.sum()


def fit_pinn(data: Measurements, config: TrainConfig, seed: int, device: torch.device, fit_properties: bool = False):
    """Две сети и ``ln R_c`` обучаются вместе.

    При ``fit_properties`` обучаются и множители свойств с теми же априорными
    погрешностями, что у ``fit_finite_volume``. Общий множитель всех свойств по
    температуре не определяется, а невязку уменьшает простым сжатием, поэтому
    уравнения и поток делятся на множитель ``C`` плитки: он входит только в
    ``R_c`` и в априорное слагаемое.
    """
    problem = contact_problem(START_RESISTANCE)
    info = problem.info
    unit = float(info["contact_resistance_unit"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    layer_1, layer_2 = build_layers(problem, config, device)
    points = sample_points(problem, config, seed, device)
    log_resistance = torch.nn.Parameter(torch.tensor(math.log(START_RESISTANCE), device=device))

    def tensor(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values.reshape(-1, 1), dtype=torch.float32, device=device)

    t_data = tensor(data.times / info["duration_seconds"])
    observed = []
    for column, sensor in enumerate(data.sensors):
        layer = layer_1 if sensor.layer == 1 else layer_2
        x = torch.full_like(t_data, sensor.depth_mm * 1e-3 / info["length_m"])
        theta = tensor((data.kelvin[:, column] - info["initial_kelvin"]) / info["temperature_scale_kelvin"])
        observed.append((layer, x, theta))

    names = list(PROPERTY_PRIOR)
    raw_scales = torch.nn.Parameter(torch.zeros(len(names), device=device))
    prior = torch.tensor(list(PROPERTY_PRIOR.values()), device=device)

    def components() -> dict[str, torch.Tensor]:
        resistance, active = torch.exp(log_resistance) / unit, problem
        if fit_properties:
            log_scales = remove_common_scale(raw_scales, prior)
            scale = dict(zip(names, log_scales, strict=True))
            gauge = scale["tile_c"]
            active = replace(
                problem,
                material_1=ScaledMaterial(problem.material_1, scale["tile_k"] - gauge, torch.zeros_like(gauge)),
                material_2=ScaledMaterial(problem.material_2, scale["pad_k"] - gauge, scale["pad_c"] - gauge),
            )
            resistance = resistance * torch.exp(gauge)
        losses = loss_components(layer_1, layer_2, active, points, resistance)
        losses["sensors"] = sum((layer(x, t_data) - theta).square().mean() for layer, x, theta in observed)
        if fit_properties:
            losses["prior"] = (log_scales / prior).square().sum()
        return losses

    opening, weights = initial_weights(components())
    if fit_properties:
        # Отношение весов как в наименьших квадратах: сумма (ΔT/σ)² + сумма (s/σ_s)².
        sigma = (data.noise_kelvin or ZERO_NOISE_SIGMA) / info["temperature_scale_kelvin"]
        weights["prior"] = weights["sensors"] * sigma**2 / data.times.size

    def total():
        losses = components()
        return sum(weights[name] * value for name, value in losses.items()), losses

    trajectory: list[torch.Tensor] = []
    groups = [
        {"params": [*layer_1.parameters(), *layer_2.parameters()]},
        {"params": [log_resistance], "lr": RESISTANCE_LR},
    ]
    if fit_properties:
        groups.append({"params": [raw_scales], "lr": PROPERTY_LR})
    history, report = optimize(
        total, groups, config, device, observe=lambda: trajectory.append(log_resistance.detach().clone()),
    )
    report.update(weights=weights, opening_losses=opening, resistance=math.exp(float(log_resistance.detach())))
    report["log_scales"] = dict(zip(names, map(float, remove_common_scale(raw_scales, prior).detach().cpu()), strict=True)) if fit_properties else {}
    return layer_1, layer_2, history, np.exp(torch.stack(trajectory).cpu().numpy()), report
