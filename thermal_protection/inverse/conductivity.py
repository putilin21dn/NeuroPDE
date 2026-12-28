"""Восстановление полиномиальных ``k_i(T)``: постановка, измерения, классический подбор и PINN.

``C_i(T)`` известна. Данные считаются на мелкой сетке, подбор — на более грубой.
Старт обоих методов: табличные коэффициенты ``k``, умноженные на ``START_FACTOR``.
Степени по умолчанию — решение идентифицируемости серии 8: плитка 2, SIP 1.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.optimize import least_squares

from thermal_protection.inverse.contact_resistance import Grid, Sensor, back_flux_readings, sensor_readings
from thermal_protection.physics.layered_heating import LayeredProblem, tps_problem
from thermal_protection.physics.tps_materials import (
    LI900_CONDUCTIVITY,
    LI900_DENSITY,
    SIP_CONDUCTIVITY,
    PolynomialMaterial,
    fit_table,
)
from thermal_protection.training.layered_heating import (
    TrainConfig,
    build_layers,
    initial_weights,
    loss_components,
    optimize,
    sample_points,
    state_and_flux,
)

START_FACTOR = 0.8
ZERO_NOISE_SIGMA = 0.5
DATA_GRID = Grid(540, 2001)
FIT_GRID = Grid(270, 501)
TILE_K_RANGE = (0.0, 1.0)
PAD_K_RANGE = (0.0, 0.157)
POSITIVITY_FLOOR = 1e-4
COEFFICIENT_LR = 1e-2
RESISTANCE_LR = 1e-2
START_RESISTANCE = 1e-3
RESISTANCE_BOUNDS = (1e-5, 1.0)
SENSOR_TILE_MAX_K = 540.0
SENSOR_PAD_MAX_K = 386.0
ADAPTIVE_SENSOR_WMAX = 200.0


@dataclass(frozen=True)
class DegreePair:
    tile: int
    pad: int


TABLE_DEGREES = DegreePair(3, 2)
CHOSEN_DEGREES = DegreePair(2, 1)


@dataclass(frozen=True)
class Measurements:
    sensors: tuple[Sensor, ...]
    times: np.ndarray
    kelvin: np.ndarray
    noise_kelvin: float


@dataclass
class TrainablePolynomialMaterial:
    """Полином ``k(θ)`` с обучаемыми коэффициентами; ``C(θ)`` остаётся табличной."""

    conductivity: torch.Tensor
    capacity: tuple[float, ...]
    name: str = "trainable"
    capacity_scale: torch.Tensor | float = 1.0

    def thermal_conductivity(self, temperature: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(temperature) + self.conductivity[-1]
        for value in reversed(tuple(self.conductivity[:-1])):
            result = result * temperature + value
        return result

    def volumetric_heat_capacity(self, temperature: torch.Tensor) -> torch.Tensor:
        result = torch.full_like(temperature, self.capacity[-1])
        for value in reversed(self.capacity[:-1]):
            result = result * temperature + value
        return result * self.capacity_scale

    def conductivity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        coefficients = self.conductivity.detach().cpu().numpy().astype(np.float64)
        return np.polynomial.polynomial.polyval(np.asarray(temperature, dtype=np.float64), coefficients)

    def capacity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        scale = (
            float(self.capacity_scale.detach().cpu())
            if isinstance(self.capacity_scale, torch.Tensor)
            else float(self.capacity_scale)
        )
        return scale * np.polynomial.polynomial.polyval(np.asarray(temperature, dtype=np.float64), self.capacity)


def diffusion_scale(problem: LayeredProblem) -> float:
    return float(problem.info["duration_seconds"]) / (
        LI900_DENSITY * 1150.0 * float(problem.info["length_m"]) ** 2
    )


def table_problem(degrees: DegreePair = CHOSEN_DEGREES) -> LayeredProblem:
    """Пакет E5.4 с полиномами ``k`` заданной степени, построенными по тем же таблицам."""
    if degrees == TABLE_DEGREES:
        problem = tps_problem()
        info = dict(problem.info)
        info["k_degrees"] = {"tile": 3, "pad": 2}
        return replace(problem, info=info)
    base = tps_problem()
    initial = float(base.info["initial_kelvin"])
    scale = float(base.info["temperature_scale_kelvin"])
    diffusion = diffusion_scale(base)
    tile_fit = fit_table(LI900_CONDUCTIVITY, degrees.tile, 250.0, 1650.0, initial, scale)
    pad_fit = fit_table(SIP_CONDUCTIVITY, degrees.pad, 250.0, 700.0, initial, scale)
    tile = replace(
        base.material_1,
        conductivity=tuple(value * diffusion for value in tile_fit.coefficients),
    )
    pad = replace(
        base.material_2,
        conductivity=tuple(value * diffusion for value in pad_fit.coefficients),
    )
    tile.require_positive(*TILE_K_RANGE)
    pad.require_positive(0.0, 0.4)
    info = dict(base.info)
    info["k_degrees"] = {"tile": degrees.tile, "pad": degrees.pad}
    errors = dict(base.info["fit_max_relative_error"])
    errors["tile_k"] = tile_fit.max_relative_error
    errors["pad_k"] = pad_fit.max_relative_error
    info["fit_max_relative_error"] = errors
    return replace(base, material_1=tile, material_2=pad, info=info)


def pack_coefficients(problem: LayeredProblem) -> np.ndarray:
    return np.concatenate(
        (
            np.asarray(problem.material_1.conductivity, dtype=np.float64),
            np.asarray(problem.material_2.conductivity, dtype=np.float64),
        )
    )


def unpack_coefficients(
    problem: LayeredProblem, coefficients: np.ndarray
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    n_tile = len(problem.material_1.conductivity)
    tile = tuple(float(value) for value in coefficients[:n_tile])
    pad = tuple(float(value) for value in coefficients[n_tile:])
    return tile, pad


def with_conductivity(
    problem: LayeredProblem,
    coefficients: np.ndarray,
    resistance: float = 0.0,
) -> LayeredProblem:
    tile, pad = unpack_coefficients(problem, coefficients)
    unit = float(problem.info["contact_resistance_unit"])
    return replace(
        problem,
        name="li900_sip_conductivity",
        material_1=replace(problem.material_1, conductivity=tile),
        material_2=replace(problem.material_2, conductivity=pad),
        contact_resistance=resistance / unit,
    )


def start_coefficients(problem: LayeredProblem) -> np.ndarray:
    return START_FACTOR * pack_coefficients(problem)


def pack_capacity(problem: LayeredProblem) -> np.ndarray:
    return np.concatenate(
        (
            np.asarray(problem.material_1.capacity, dtype=np.float64),
            np.asarray(problem.material_2.capacity, dtype=np.float64),
        )
    )


def with_capacity(problem: LayeredProblem, capacity: np.ndarray) -> LayeredProblem:
    n_tile = len(problem.material_1.capacity)
    tile = tuple(float(value) for value in capacity[:n_tile])
    pad = tuple(float(value) for value in capacity[n_tile:])
    return replace(
        problem,
        material_1=replace(problem.material_1, capacity=tile),
        material_2=replace(problem.material_2, capacity=pad),
    )


def with_capacity_scale(problem: LayeredProblem, scale: float) -> LayeredProblem:
    return with_capacity(problem, scale * pack_capacity(problem))


def with_layer_capacity_scales(
    problem: LayeredProblem, tile_scale: float, pad_scale: float
) -> LayeredProblem:
    return replace(
        problem,
        material_1=replace(
            problem.material_1,
            capacity=tuple(tile_scale * value for value in problem.material_1.capacity),
        ),
        material_2=replace(
            problem.material_2,
            capacity=tuple(pad_scale * value for value in problem.material_2.capacity),
        ),
    )


def conductivity_kelvin_grid(layer: str, sensor_range: bool = False) -> np.ndarray:
    if layer == "tile":
        high = SENSOR_TILE_MAX_K if sensor_range else 1300.0
        return np.arange(300.0, high + 0.1, 10.0)
    high = SENSOR_PAD_MAX_K if sensor_range else 457.0
    return np.arange(300.0, high + 0.1, 1.0)


def physical_conductivity(problem: LayeredProblem, material: PolynomialMaterial, kelvin: np.ndarray) -> np.ndarray:
    theta = (kelvin - float(problem.info["initial_kelvin"])) / float(problem.info["temperature_scale_kelvin"])
    return material.conductivity_numpy(theta) / diffusion_scale(problem)


def conductivity_errors(problem: LayeredProblem, recovered: LayeredProblem) -> dict[str, float]:
    report = {}
    for layer, truth, estimate in (
        ("tile", problem.material_1, recovered.material_1),
        ("pad", problem.material_2, recovered.material_2),
    ):
        for suffix, sensor_range in (("", False), ("_sensor", True)):
            kelvin = conductivity_kelvin_grid(layer, sensor_range)
            target = physical_conductivity(problem, truth, kelvin)
            predicted = physical_conductivity(problem, estimate, kelvin)
            relative = predicted / target - 1.0
            report[f"{layer}_rmse{suffix}"] = float(np.sqrt(np.mean(relative**2)))
            report[f"{layer}_max{suffix}"] = float(np.max(np.abs(relative)))
        report[f"{layer}_min_k"] = float(
            np.min(physical_conductivity(problem, estimate, conductivity_kelvin_grid(layer)))
        )
    return report


def _second_derivative(coefficients: np.ndarray, theta: np.ndarray) -> np.ndarray:
    second = np.zeros_like(theta)
    for power, value in enumerate(coefficients):
        if power >= 2:
            second += value * power * (power - 1) * theta ** (power - 2)
    return second


def curvature_penalty(coefficients: np.ndarray, n_tile: int) -> float:
    tile, pad = coefficients[:n_tile], coefficients[n_tile:]
    theta_tile = np.linspace(*TILE_K_RANGE, 201)
    theta_pad = np.linspace(*PAD_K_RANGE, 201)
    return float(
        np.trapezoid(_second_derivative(tile, theta_tile) ** 2, theta_tile)
        + np.trapezoid(_second_derivative(pad, theta_pad) ** 2, theta_pad)
    )


def positivity_violation(problem: LayeredProblem, coefficients: np.ndarray) -> float:
    tile, pad = unpack_coefficients(problem, coefficients)
    tile_k = np.polynomial.polynomial.polyval(np.linspace(*TILE_K_RANGE, 401), tile)
    pad_k = np.polynomial.polynomial.polyval(np.linspace(0.0, 0.4, 401), pad)
    return float(max(0.0, POSITIVITY_FLOOR - float(np.min(tile_k)), POSITIVITY_FLOOR - float(np.min(pad_k))))


def synthetic_measurements(
    truth: LayeredProblem,
    resistance: float,
    sensors: Sequence[Sensor],
    times: np.ndarray,
    noise_kelvin: float,
    seed: int,
) -> Measurements:
    clean = sensor_readings(with_conductivity(truth, pack_coefficients(truth), resistance), sensors, times, DATA_GRID)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, clean.shape) * noise_kelvin
    return Measurements(tuple(sensors), times, clean + noise, noise_kelvin)


def coefficient_sensitivities(
    problem: LayeredProblem,
    resistance: float,
    sensors: Sequence[Sensor],
    times: np.ndarray,
    grid: Grid = Grid(),
    relative_step: float = 0.02,
) -> np.ndarray:
    """Столбцы ``∂T/∂a_j`` формы ``(n_times * n_sensors, n_coefficients)``."""
    base = pack_coefficients(problem)
    columns = []
    for index, value in enumerate(base):
        step = relative_step * max(abs(value), 1e-6)
        plus, minus = base.copy(), base.copy()
        plus[index] += step
        minus[index] -= step
        high = sensor_readings(with_conductivity(problem, plus, resistance), sensors, times, grid)
        low = sensor_readings(with_conductivity(problem, minus, resistance), sensors, times, grid)
        columns.append(((high - low) / (2.0 * step)).reshape(-1))
    return np.column_stack(columns)


def capacity_sensitivities(
    problem: LayeredProblem,
    resistance: float,
    sensors: Sequence[Sensor],
    times: np.ndarray,
    grid: Grid = Grid(),
    relative_step: float = 0.02,
) -> np.ndarray:
    """Столбцы ``∂T/∂c_j`` формы ``(n_times * n_sensors, n_capacity)``."""
    base = pack_capacity(problem)
    known = with_conductivity(problem, pack_coefficients(problem), resistance)
    columns = []
    for index, value in enumerate(base):
        step = relative_step * max(abs(value), 1e-6)
        plus, minus = base.copy(), base.copy()
        plus[index] += step
        minus[index] -= step
        high = sensor_readings(with_capacity(known, plus), sensors, times, grid)
        low = sensor_readings(with_capacity(known, minus), sensors, times, grid)
        columns.append(((high - low) / (2.0 * step)).reshape(-1))
    return np.column_stack(columns)


def resistance_sensitivity(
    problem: LayeredProblem,
    resistance: float,
    sensors: Sequence[Sensor],
    times: np.ndarray,
    grid: Grid = Grid(),
    step: float = 0.02,
) -> np.ndarray:
    coefficients = pack_coefficients(problem)
    high = sensor_readings(
        with_conductivity(problem, coefficients, resistance * math.exp(step)), sensors, times, grid
    )
    low = sensor_readings(
        with_conductivity(problem, coefficients, resistance * math.exp(-step)), sensors, times, grid
    )
    return ((high - low) / (2.0 * step)).reshape(-1)


def scaled_readings(
    problem: LayeredProblem,
    resistance: float,
    sensors: Sequence[Sensor],
    times: np.ndarray,
    conductivity_scale: float = 1.0,
    capacity_scale: float = 1.0,
    grid: Grid = DATA_GRID,
) -> np.ndarray:
    scaled_resistance = resistance / conductivity_scale if capacity_scale == conductivity_scale else resistance
    scaled = replace(
        problem,
        material_1=replace(
            problem.material_1,
            conductivity=tuple(conductivity_scale * value for value in problem.material_1.conductivity),
            capacity=tuple(capacity_scale * value for value in problem.material_1.capacity),
        ),
        material_2=replace(
            problem.material_2,
            conductivity=tuple(conductivity_scale * value for value in problem.material_2.conductivity),
            capacity=tuple(capacity_scale * value for value in problem.material_2.capacity),
        ),
        contact_resistance=scaled_resistance / float(problem.info["contact_resistance_unit"]),
    )
    return sensor_readings(scaled, sensors, times, grid)


def fit_finite_volume(
    data: Measurements,
    truth: LayeredProblem,
    resistance: float | None,
    curvature_weight: float,
    fit_resistance: bool = False,
    start_k: np.ndarray | None = None,
    start_resistance: float = START_RESISTANCE,
    grid: Grid = FIT_GRID,
) -> dict[str, object]:
    """Наименьшие квадраты по коэффициентам ``k``; ``fit_resistance`` включает ``ln R_c``."""
    started = time.perf_counter()
    sigma = data.noise_kelvin or ZERO_NOISE_SIGMA
    n_tile = len(truth.material_1.conductivity)
    start_k = start_coefficients(truth) if start_k is None else np.asarray(start_k, dtype=np.float64)
    known_resistance = 0.0 if resistance is None else float(resistance)
    start = start_k if not fit_resistance else np.concatenate((start_k, [math.log(start_resistance)]))
    calls = 0

    def split(parameters: np.ndarray) -> tuple[np.ndarray, float]:
        if fit_resistance:
            return parameters[:-1], math.exp(float(parameters[-1]))
        return parameters, known_resistance

    def residuals(parameters: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        coefficients, current_resistance = split(parameters)
        problem = with_conductivity(truth, coefficients, current_resistance)
        misfit = (sensor_readings(problem, data.sensors, data.times, grid) - data.kelvin).reshape(-1) / sigma
        pieces = [misfit]
        if curvature_weight > 0.0:
            pieces.append(
                np.array([math.sqrt(curvature_weight) * math.sqrt(max(curvature_penalty(coefficients, n_tile), 0.0))])
            )
        violation = positivity_violation(truth, coefficients)
        if violation > 0.0:
            pieces.append(np.array([1e3 * violation]))
        return np.concatenate(pieces)

    def jacobian(parameters: np.ndarray) -> np.ndarray:
        columns = []
        for index in range(parameters.size):
            shift = np.zeros_like(parameters)
            coefficients, _ = split(parameters)
            if index < coefficients.size:
                shift[index] = 0.02 * max(abs(float(coefficients[index])), 1e-4)
            else:
                shift[index] = 0.01
            columns.append((residuals(parameters + shift) - residuals(parameters - shift)) / (2.0 * shift[index]))
        return np.column_stack(columns)

    lower = [-np.inf] * start_k.size
    upper = [np.inf] * start_k.size
    if fit_resistance:
        low, high = (math.log(value) for value in RESISTANCE_BOUNDS)
        lower.append(low)
        upper.append(high)
    result = least_squares(residuals, start, jac=jacobian, bounds=(lower, upper), xtol=1e-8, ftol=1e-10)
    coefficients, recovered_resistance = split(result.x)
    recovered = with_conductivity(truth, coefficients, recovered_resistance)
    misfit = sensor_readings(recovered, data.sensors, data.times, grid) - data.kelvin
    tile, pad = unpack_coefficients(truth, coefficients)
    return {
        "coefficients": {"tile": list(tile), "pad": list(pad)},
        "resistance": recovered_resistance,
        "misfit_rms_kelvin": float(np.sqrt(np.mean(misfit**2))),
        "converged": bool(result.success),
        "solver_calls": calls,
        "grid": {"n_cells": grid.n_cells, "n_times": grid.n_times},
        "seconds": time.perf_counter() - started,
        "positive": positivity_violation(truth, coefficients) == 0.0,
        "errors": conductivity_errors(truth, recovered),
        "curvature_weight": curvature_weight,
        "start_factor": START_FACTOR if start_k is None else None,
    }


def fit_resistance_given_conductivity(
    data: Measurements,
    truth: LayeredProblem,
    coefficients: np.ndarray,
    start_resistance: float = START_RESISTANCE,
) -> dict[str, object]:
    """Одномерный подбор ``ln R_c`` при уже заданных коэффициентах ``k``."""
    sigma = data.noise_kelvin or ZERO_NOISE_SIGMA

    def residuals(parameters: np.ndarray) -> np.ndarray:
        problem = with_conductivity(truth, coefficients, math.exp(float(parameters[0])))
        return ((sensor_readings(problem, data.sensors, data.times, FIT_GRID) - data.kelvin).reshape(-1) / sigma)

    low, high = (math.log(value) for value in RESISTANCE_BOUNDS)
    result = least_squares(
        residuals,
        np.array([math.log(start_resistance)]),
        bounds=([low], [high]),
        xtol=1e-8,
        ftol=1e-10,
    )
    return {"resistance": math.exp(float(result.x[0])), "converged": bool(result.success)}


def fit_block(
    data: Measurements,
    truth: LayeredProblem,
    curvature_weight: float,
    rounds: int = 6,
) -> dict[str, object]:
    """По очереди уточняет ``R_c`` при текущем ``k`` и ``k`` при текущем ``R_c``."""
    started = time.perf_counter()
    coefficients = start_coefficients(truth)
    resistance = START_RESISTANCE
    history = []
    for _ in range(rounds):
        resistance_fit = fit_resistance_given_conductivity(data, truth, coefficients, resistance)
        resistance = float(resistance_fit["resistance"])
        conductivity_fit = fit_finite_volume(
            data, truth, resistance, curvature_weight, fit_resistance=False, start_k=coefficients
        )
        coefficients = np.concatenate(
            (conductivity_fit["coefficients"]["tile"], conductivity_fit["coefficients"]["pad"])
        )
        history.append(
            {
                "resistance": resistance,
                "tile_rmse": conductivity_fit["errors"]["tile_rmse"],
                "pad_rmse": conductivity_fit["errors"]["pad_rmse"],
                "misfit_rms_kelvin": conductivity_fit["misfit_rms_kelvin"],
            }
        )
    recovered = with_conductivity(truth, coefficients, resistance)
    tile, pad = unpack_coefficients(truth, coefficients)
    return {
        "coefficients": {"tile": list(tile), "pad": list(pad)},
        "resistance": resistance,
        "misfit_rms_kelvin": history[-1]["misfit_rms_kelvin"],
        "converged": True,
        "seconds": time.perf_counter() - started,
        "positive": positivity_violation(truth, coefficients) == 0.0,
        "errors": conductivity_errors(truth, recovered),
        "history": history,
        "curvature_weight": curvature_weight,
    }


def _positivity_torch(conductivity: torch.Tensor, low: float, high: float) -> torch.Tensor:
    theta = torch.linspace(low, high, 64, device=conductivity.device, dtype=conductivity.dtype)
    values = torch.zeros_like(theta) + conductivity[-1]
    for coefficient in reversed(tuple(conductivity[:-1])):
        values = values * theta + coefficient
    return torch.relu(POSITIVITY_FLOOR - values).square().mean()


def _curvature_torch(conductivity: torch.Tensor, low: float, high: float) -> torch.Tensor:
    if conductivity.numel() < 3:
        return conductivity.new_zeros(())
    theta = torch.linspace(low, high, 64, device=conductivity.device, dtype=conductivity.dtype)
    second = torch.zeros_like(theta)
    for power in range(2, int(conductivity.numel())):
        second = second + conductivity[power] * power * (power - 1) * theta ** (power - 2)
    return torch.trapezoid(second.square(), theta)


def sensor_loss(
    observed: list[tuple[torch.nn.Module, torch.Tensor, torch.Tensor]],
    times: torch.Tensor,
    adaptive: bool = False,
) -> torch.Tensor:
    """Средняя квадратичная невязка датчиков. Адаптивный режим поднимает вес плохо подогнанных точек."""
    residuals = [(layer(x, times) - theta).reshape(-1) for layer, x, theta in observed]
    if not adaptive:
        return sum(item.square().mean() for item in residuals)
    stacked = torch.cat(residuals)
    errors = stacked.detach().abs()
    order = torch.argsort(errors)
    ranks = torch.empty_like(errors)
    ranks[order] = torch.arange(1, errors.numel() + 1, device=errors.device, dtype=errors.dtype)
    weights = 1.0 + (ADAPTIVE_SENSOR_WMAX - 1.0) * (ranks / errors.numel())
    return (weights * stacked.square()).sum() / weights.sum()


def fit_pinn(
    data: Measurements,
    truth: LayeredProblem,
    config: TrainConfig,
    seed: int,
    device: torch.device,
    resistance: float | None,
    curvature_weight: float,
    fit_resistance: bool = False,
    sensor_scale: float = 1.0,
    freeze_adam_epochs: int = 0,
    adaptive_sensors: bool = False,
    capacity_scales: str | None = None,
    back_flux: np.ndarray | None = None,
    flux_noise: float | None = None,
):
    """Две сети и коэффициенты ``k`` обучаются вместе; ``C(T)`` фиксирована.

    ``capacity_scales``: ``None`` — множители ``C`` равны 1; ``common`` — один
    множитель на оба слоя; ``layers`` — отдельный множитель плитки и SIP.
    """
    if capacity_scales not in (None, "common", "layers"):
        raise ValueError("capacity_scales must be None, 'common' or 'layers'")
    unit = float(truth.info["contact_resistance_unit"])
    start = start_coefficients(truth)
    n_tile = len(truth.material_1.conductivity)
    known = 0.0 if resistance is None else float(resistance)
    initial_resistance = START_RESISTANCE if fit_resistance else known
    problem = with_conductivity(truth, start, initial_resistance)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    # Логарифмы держат коэффициенты положительными: у выбранных степеней все табличные коэффициенты > 0.
    tile_log = torch.nn.Parameter(torch.log(torch.tensor(start[:n_tile], dtype=torch.float32, device=device)))
    pad_log = torch.nn.Parameter(torch.log(torch.tensor(start[n_tile:], dtype=torch.float32, device=device)))
    active = problem
    layer_1, layer_2 = build_layers(problem, config, device)
    points = sample_points(problem, config, seed, device)
    log_resistance = torch.nn.Parameter(
        torch.tensor(math.log(max(initial_resistance, 1e-12)), device=device)
    )
    n_capacity_scales = 0 if capacity_scales is None else (1 if capacity_scales == "common" else 2)
    log_capacity = torch.nn.Parameter(torch.zeros(n_capacity_scales, dtype=torch.float32, device=device))

    def tensor(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values.reshape(-1, 1), dtype=torch.float32, device=device)

    t_data = tensor(data.times / truth.info["duration_seconds"])
    observed = []
    for column, sensor in enumerate(data.sensors):
        layer = layer_1 if sensor.layer == 1 else layer_2
        x = torch.full_like(t_data, sensor.depth_mm * 1e-3 / truth.info["length_m"])
        theta = tensor((data.kelvin[:, column] - truth.info["initial_kelvin"]) / truth.info["temperature_scale_kelvin"])
        observed.append((layer, x, theta))
    flux_target = None
    flux_sigma = None
    x_back = None
    if back_flux is not None:
        if flux_noise is None or flux_noise <= 0.0:
            raise ValueError("flux_noise must be positive when back_flux is given")
        unit = float(truth.info["contact_resistance_unit"])
        scale = float(truth.info["temperature_scale_kelvin"])
        flux_target = tensor(np.asarray(back_flux, dtype=np.float64) * unit / scale)
        flux_sigma = float(flux_noise) * unit / scale
        x_back = torch.ones_like(t_data).requires_grad_(True)

    def current_problem() -> tuple[LayeredProblem, torch.Tensor, torch.Tensor]:
        tile_coeff, pad_coeff = torch.exp(tile_log), torch.exp(pad_log)
        if capacity_scales is None:
            tile_capacity_scale: torch.Tensor | float = 1.0
            pad_capacity_scale: torch.Tensor | float = 1.0
        elif capacity_scales == "common":
            tile_capacity_scale = torch.exp(log_capacity[0])
            pad_capacity_scale = tile_capacity_scale
        else:
            tile_capacity_scale = torch.exp(log_capacity[0])
            pad_capacity_scale = torch.exp(log_capacity[1])
        material_1 = TrainablePolynomialMaterial(
            tile_coeff, truth.material_1.capacity, "tile", tile_capacity_scale
        )
        material_2 = TrainablePolynomialMaterial(
            pad_coeff, truth.material_2.capacity, "pad", pad_capacity_scale
        )
        contact = torch.exp(log_resistance) / unit if fit_resistance else problem.contact_resistance
        return replace(active, material_1=material_1, material_2=material_2, contact_resistance=contact), tile_coeff, pad_coeff

    def components() -> dict[str, torch.Tensor]:
        current, tile_coeff, pad_coeff = current_problem()
        resistance_value = current.contact_resistance if fit_resistance else None
        losses = loss_components(layer_1, layer_2, current, points, resistance_value)
        losses["sensors"] = sensor_loss(observed, t_data, adaptive_sensors)
        if flux_target is not None:
            _, predicted_flux = state_and_flux(layer_2, x_back, t_data, current.material_2)
            losses["back_flux"] = ((predicted_flux - flux_target) / flux_sigma).square().mean()
        losses["positivity"] = _positivity_torch(tile_coeff, *TILE_K_RANGE) + _positivity_torch(pad_coeff, 0.0, 0.4)
        if curvature_weight > 0.0:
            losses["curvature"] = _curvature_torch(tile_coeff, *TILE_K_RANGE) + _curvature_torch(
                pad_coeff, *PAD_K_RANGE
            )
        return losses

    opening, weights = initial_weights(components())
    weights["positivity"] = 100.0
    weights["sensors"] = weights["sensors"] * sensor_scale
    if back_flux is not None:
        weights["back_flux"] = max(weights["back_flux"], weights["sensors"])
    if curvature_weight > 0.0:
        weights["curvature"] = curvature_weight

    def total():
        losses = components()
        value = sum(weights[name] * losses[name] for name in losses)
        return value, losses

    trajectory: list[torch.Tensor] = []
    network = [*layer_1.parameters(), *layer_2.parameters()]
    groups = [
        {"params": network},
        {"params": [tile_log, pad_log], "lr": COEFFICIENT_LR},
    ]
    if fit_resistance:
        groups.append({"params": [log_resistance], "lr": RESISTANCE_LR})
    if capacity_scales is not None:
        groups.append({"params": [log_capacity], "lr": COEFFICIENT_LR})
    observe = lambda: trajectory.append(
        torch.cat((torch.exp(tile_log.detach()), torch.exp(pad_log.detach()))).clone()
    )
    if freeze_adam_epochs > 0:
        tile_log.requires_grad_(False)
        pad_log.requires_grad_(False)
        frozen = replace(config, adam_epochs=freeze_adam_epochs, lbfgs_steps=0)
        history, frozen_report = optimize(total, [{"params": network}], frozen, device, observe=observe)
        tile_log.requires_grad_(True)
        pad_log.requires_grad_(True)
        rest = replace(config, adam_epochs=config.adam_epochs - freeze_adam_epochs)
        history_rest, report = optimize(total, groups, rest, device, observe=observe)
        history = np.concatenate((history, history_rest))
        report["seconds"] = float(frozen_report["seconds"]) + float(report["seconds"])
    else:
        history, report = optimize(total, groups, config, device, observe=observe)
    recovered_coeff = np.concatenate(
        (torch.exp(tile_log.detach()).cpu().numpy(), torch.exp(pad_log.detach()).cpu().numpy())
    ).astype(np.float64)
    recovered_resistance = math.exp(float(log_resistance.detach())) if fit_resistance else known
    recovered = with_conductivity(truth, recovered_coeff, recovered_resistance)
    recovered_scales = (
        torch.exp(log_capacity.detach()).cpu().numpy().astype(np.float64).tolist()
        if capacity_scales is not None
        else [1.0, 1.0]
    )
    if capacity_scales == "common":
        recovered = with_layer_capacity_scales(recovered, recovered_scales[0], recovered_scales[0])
    elif capacity_scales == "layers":
        recovered = with_layer_capacity_scales(recovered, recovered_scales[0], recovered_scales[1])
    try:
        misfit = sensor_readings(recovered, data.sensors, data.times, FIT_GRID) - data.kelvin
        misfit_rms = float(np.sqrt(np.mean(misfit**2)))
        flux_misfit = (
            float(np.sqrt(np.mean((back_flux_readings(recovered, data.times, FIT_GRID) - back_flux) ** 2)))
            if back_flux is not None
            else None
        )
        solver_ok = True
    except RuntimeError:
        misfit_rms = float("nan")
        flux_misfit = float("nan") if back_flux is not None else None
        solver_ok = False
    report.update(
        weights=weights,
        opening_losses=opening,
        coefficients={"tile": recovered_coeff[:n_tile].tolist(), "pad": recovered_coeff[n_tile:].tolist()},
        resistance=recovered_resistance,
        capacity_scales=recovered_scales,
        errors=conductivity_errors(truth, recovered),
        misfit_rms_kelvin=misfit_rms,
        flux_misfit_rms_w_m2=flux_misfit,
        solver_ok=solver_ok,
        positive=positivity_violation(truth, recovered_coeff) == 0.0,
        curvature_weight=curvature_weight,
        start_factor=START_FACTOR,
    )
    stacked = torch.stack(trajectory).cpu().numpy() if trajectory else recovered_coeff.reshape(1, -1)
    return layer_1, layer_2, history, stacked, report, recovered
