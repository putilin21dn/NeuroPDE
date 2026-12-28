"""Модель измерений для восстановления контактного сопротивления ``R_c``.

Температуры в кельвинах, ``R_c`` в м²·К/Вт. Свойства материалов входят с
множителями ``exp(s)``: ``s`` — относительная ошибка свойства, её априорное
стандартное отклонение задано в ``PROPERTY_PRIOR``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from thermal_protection.physics.layered_heating import LayeredProblem, tps_problem
from thermal_protection.physics.tps_materials import PolynomialMaterial
from thermal_protection.solvers.nonlinear_two_layer import solve_nonlinear_two_layer

# LI-900: погрешность NASA TPSX, принята за одно стандартное отклонение.
# Для SIP погрешность в таблицах не указана, 10 % — допущение.
PROPERTY_PRIOR = {"tile_k": 0.18, "tile_c": 0.10, "pad_k": 0.10, "pad_c": 0.10}


@dataclass(frozen=True)
class Sensor:
    """Термопара: глубина от нагреваемой поверхности; у стыка важна сторона."""

    name: str
    depth_mm: float
    layer: int


@dataclass(frozen=True)
class Grid:
    n_cells: int = 270
    n_times: int = 1001


def contact_problem(resistance: float, log_scales: Mapping[str, float] | None = None) -> LayeredProblem:
    """Пакет E5.4 с ``R_c`` и, при необходимости, искажёнными свойствами."""
    base = tps_problem()
    scale = {name: float(np.exp((log_scales or {}).get(name, 0.0))) for name in PROPERTY_PRIOR}

    def scaled(material: PolynomialMaterial, prefix: str) -> PolynomialMaterial:
        return replace(
            material,
            conductivity=tuple(value * scale[f"{prefix}_k"] for value in material.conductivity),
            capacity=tuple(value * scale[f"{prefix}_c"] for value in material.capacity),
        )

    return replace(
        base,
        name="li900_sip_contact",
        material_1=scaled(base.material_1, "tile"),
        material_2=scaled(base.material_2, "pad"),
        contact_resistance=resistance / float(base.info["contact_resistance_unit"]),
    )


def physical_flux(problem: LayeredProblem, solver_flux: np.ndarray) -> np.ndarray:
    """Безразмерный поток решателя ``k θ_ξ`` в Вт/м²."""
    info = problem.info
    return np.asarray(solver_flux, dtype=np.float64) / float(info["contact_resistance_unit"]) * float(
        info["temperature_scale_kelvin"]
    )


def back_flux_readings(problem: LayeredProblem, times: np.ndarray, grid: Grid = Grid()) -> np.ndarray:
    """Тыльный поток ``q = k T_x``, форма ``(len(times),)``, Вт/м²; ``times`` в секундах."""
    if problem.right is None:
        raise ValueError("back flux needs a Dirichlet back side")
    solution = solve_nonlinear_two_layer(problem, grid.n_cells, grid.n_times)
    info = problem.info
    seconds = solution.t * info["duration_seconds"]
    dx = 1.0 / grid.n_cells
    theta = solution.temperature[:, -1]
    face_theta = 0.5 * theta
    conductivity = problem.material_2.conductivity_numpy(face_theta)
    solver_flux = conductivity * (0.0 - theta) / (0.5 * dx)
    flux = physical_flux(problem, solver_flux)
    return np.interp(times, seconds, flux)


def sensor_readings(
    problem: LayeredProblem, sensors: Sequence[Sensor], times: np.ndarray, grid: Grid = Grid()
) -> np.ndarray:
    """Показания без шума, форма ``(len(times), len(sensors))``, К; ``times`` в секундах."""
    solution = solve_nonlinear_two_layer(problem, grid.n_cells, grid.n_times)
    info = problem.info
    seconds = solution.t * info["duration_seconds"]
    left = solution.x < problem.interface
    edge = {1: solution.interface_temperature, 2: solution.interface_temperature_2}
    columns = []
    for sensor in sensors:
        position = sensor.depth_mm * 1e-3 / info["length_m"]
        mask = left if sensor.layer == 1 else ~left
        # Узлы слоя дополняются гранью стыка своей стороны: скачок не сглаживается.
        nodes = np.append(solution.x[mask], problem.interface)
        values = np.column_stack((solution.temperature[:, mask], edge[sensor.layer]))
        order = np.argsort(nodes)
        nodes, values = nodes[order], values[:, order]
        if not nodes[0] - 1e-9 <= position <= nodes[-1] + 1e-9:
            raise ValueError(f"{sensor.name}: sensor is outside layer {sensor.layer}")
        index = int(np.clip(np.searchsorted(nodes, position), 1, nodes.size - 1))
        weight = (position - nodes[index - 1]) / (nodes[index] - nodes[index - 1])
        trace = (1.0 - weight) * values[:, index - 1] + weight * values[:, index]
        columns.append(np.interp(times, seconds, trace))
    return info["initial_kelvin"] + info["temperature_scale_kelvin"] * np.column_stack(columns)


def sensitivities(
    resistance: float, sensors: Sequence[Sensor], times: np.ndarray, grid: Grid = Grid(), step: float = 0.02
) -> dict[str, np.ndarray]:
    """``∂T/∂ln R_c`` и ``∂T/∂s`` центральными разностями, К."""
    result = {
        "R_c": (
            sensor_readings(contact_problem(resistance * np.exp(step)), sensors, times, grid)
            - sensor_readings(contact_problem(resistance * np.exp(-step)), sensors, times, grid)
        ) / (2.0 * step)
    }
    for name in PROPERTY_PRIOR:
        result[name] = (
            sensor_readings(contact_problem(resistance, {name: step}), sensors, times, grid)
            - sensor_readings(contact_problem(resistance, {name: -step}), sensors, times, grid)
        ) / (2.0 * step)
    return result


def relative_uncertainty(table: Mapping[str, np.ndarray], noise_kelvin: float) -> dict[str, float]:
    """Линейная оценка относительной погрешности ``R_c`` (одно ст. отклонение).

    ``noise_only`` — свойства известны точно; ``with_properties`` — свойства
    уточняются вместе с ``R_c`` при априорной погрешности ``PROPERTY_PRIOR``.
    """
    names = ["R_c", *PROPERTY_PRIOR]
    jacobian = np.column_stack([table[name].reshape(-1) for name in names]) / noise_kelvin
    information = jacobian.T @ jacobian
    prior = np.diag([0.0, *(1.0 / value**2 for value in PROPERTY_PRIOR.values())])
    covariance = np.linalg.inv(information + prior)
    return {
        "noise_only": float(information[0, 0] ** -0.5),
        "with_properties": float(covariance[0, 0] ** 0.5),
    }
