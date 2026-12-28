"""Отслоение: восстановление профиля ``R_c(y)`` по решётке термопар.

``ln R_c`` задан в узлах вдоль стыка, между узлами линейная интерполяция.
Априорно это гладкий гауссов процесс, общий для классического метода и PINN:
``ln R = mean + F z``, ``z ~ N(0, I)``. Параметры априорного распределения
выбраны до расчётов и под дефект не подстраивались.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from concurrent.futures import Executor
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from thermal_protection.inverse.contact_resistance import PROPERTY_PRIOR, contact_problem
from thermal_protection.solvers.contact_2d import Grid2D, solve_contact_2d

WIDTH_MM = 152.4
SENSOR_DEPTHS_MM = ((47.8, 1), (52.832, 2))
SENSOR_Y_MM = (np.arange(8) + 0.5) * WIDTH_MM / 8
TIMES = np.arange(10.0, 2000.1, 10.0)
DATA_GRID = Grid2D(n_tile=100, n_pad=16, n_y=128, n_times=801)
# Систематическая ошибка сетки должна быть заметно меньше σ/√200 = 0.035 К на датчик:
# на сетке 40×6 (0.08 К) подбор выдумывал колебания R_c между датчиками.
FIT_GRID = Grid2D(n_tile=80, n_pad=12, n_y=64, n_times=201)

NODES_MM = np.linspace(0.0, WIDTH_MM, 25)
PRIOR_MEAN = math.log(5e-3)
PRIOR_SIGMA = 1.0
PRIOR_LENGTH_MM = 15.0
STEP = 0.02


@dataclass(frozen=True)
class Debond:
    """Хороший контакт ``bond`` и отслоение ``gap`` с размытыми краями, м²·К/Вт."""

    center_mm: float = 0.0
    size_mm: float = 0.0
    bond: float = 3e-3
    gap: float = 2e-2
    edge_mm: float = 3.0
    log_scales: dict[str, float] = field(default_factory=dict)

    def resistance(self, y_mm: np.ndarray) -> np.ndarray:
        if self.size_mm == 0.0:
            return np.full_like(y_mm, self.bond)
        low, high = self.center_mm - 0.5 * self.size_mm, self.center_mm + 0.5 * self.size_mm
        shape = 0.5 * (np.tanh((y_mm - low) / self.edge_mm) - np.tanh((y_mm - high) / self.edge_mm))
        return self.bond + self.gap * shape


def prior_factor() -> np.ndarray:
    distance = NODES_MM[:, None] - NODES_MM[None, :]
    covariance = PRIOR_SIGMA**2 * np.exp(-0.5 * (distance / PRIOR_LENGTH_MM) ** 2)
    return np.linalg.cholesky(covariance + 1e-6 * np.eye(NODES_MM.size))


def readings(resistance_of_y, log_scales: Mapping[str, float] | None, grid: Grid2D) -> np.ndarray:
    """Показания без шума, К, форма ``(время, глубина, y)``. ``resistance_of_y`` принимает мм."""
    problem = contact_problem(0.0, log_scales)
    info = problem.info
    length_mm = info["length_m"] * 1e3
    centers = (np.arange(grid.n_y) + 0.5) * WIDTH_MM / grid.n_y
    solution = solve_contact_2d(
        problem, resistance_of_y(centers) / info["contact_resistance_unit"], WIDTH_MM / length_mm, grid
    )
    seconds = solution.t * info["duration_seconds"]
    result = np.empty((TIMES.size, len(SENSOR_DEPTHS_MM), SENSOR_Y_MM.size))
    for index, (depth, layer) in enumerate(SENSOR_DEPTHS_MM):
        position = depth / length_mm
        if layer == 1:
            nodes = np.append(solution.x[: grid.n_tile], problem.interface)
            values = np.concatenate((solution.temperature[..., : grid.n_tile], solution.face_1[..., None]), axis=2)
        else:
            nodes = np.insert(solution.x[grid.n_tile :], 0, problem.interface)
            values = np.concatenate((solution.face_2[..., None], solution.temperature[..., grid.n_tile :]), axis=2)
        # Четыре ближайших узла: линейная интерполяция у стыка даёт систематические ~0.1 К.
        start = int(np.clip(np.searchsorted(nodes, position) - 2, 0, nodes.size - 4))
        trace = values[..., start : start + 4] @ _lagrange(nodes[start : start + 4], position)
        at_sensors = CubicSpline(centers, trace, axis=1)(SENSOR_Y_MM)
        result[:, index] = CubicSpline(seconds, at_sensors, axis=0)(TIMES)
    return info["initial_kelvin"] + info["temperature_scale_kelvin"] * result


def _lagrange(nodes: np.ndarray, position: float) -> np.ndarray:
    return np.array([
        np.prod([(position - other) / (node - other) for other in np.delete(nodes, index)])
        for index, node in enumerate(nodes)
    ])


def profile(z: np.ndarray, factor: np.ndarray):
    """``R_c(y)`` по коэффициентам ``z``."""
    logs = PRIOR_MEAN + factor @ z
    return lambda y_mm: np.exp(np.interp(y_mm, NODES_MM, logs))


def _model(parameters: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    split = NODES_MM.size
    scales = dict(zip(names, parameters[split:], strict=True))
    return readings(profile(parameters[:split], prior_factor()), scales, FIT_GRID).reshape(-1)


def fit_classic(kelvin: np.ndarray, noise_kelvin: float, fit_properties: bool, pool: Executor) -> dict[str, object]:
    """Максимум апостериорной плотности методом Гаусса — Ньютона; якобиан — разности, по процессам."""
    names = tuple(PROPERTY_PRIOR) if fit_properties else ()
    scale = np.concatenate((np.ones(NODES_MM.size), [PROPERTY_PRIOR[name] for name in names]))
    target = kelvin.reshape(-1)

    def residuals(unit: np.ndarray) -> np.ndarray:
        return np.concatenate(((_model(unit * scale, names) - target) / noise_kelvin, unit))

    def jacobian(unit: np.ndarray) -> np.ndarray:
        shifts = [unit * scale]
        for index in range(unit.size):
            for sign in (1.0, -1.0):
                moved = unit.copy()
                moved[index] += sign * STEP
                shifts.append(moved * scale)
        outputs = list(pool.map(_model, shifts[1:], [names] * (len(shifts) - 1)))
        columns = [(outputs[2 * i] - outputs[2 * i + 1]) / (2.0 * STEP * noise_kelvin) for i in range(unit.size)]
        return np.vstack((np.column_stack(columns), np.eye(unit.size)))

    fit = least_squares(residuals, np.zeros(scale.size), jac=jacobian, method="trf", xtol=1e-4, ftol=1e-6, max_nfev=30)
    covariance = np.linalg.inv(fit.jac.T @ fit.jac)
    factor = prior_factor()
    logs = PRIOR_MEAN + factor @ fit.x[: NODES_MM.size]
    spread = factor @ covariance[: NODES_MM.size, : NODES_MM.size] @ factor.T
    return {
        "nodes_mm": NODES_MM.tolist(), "log_resistance": logs.tolist(),
        "log_sigma": np.sqrt(np.diag(spread)).tolist(),
        "log_scales": dict(zip(names, (fit.x[NODES_MM.size :] * scale[NODES_MM.size :]).tolist(), strict=True)),
        "misfit_rms_kelvin": float(np.sqrt(np.mean(fit.fun[: target.size] ** 2)) * noise_kelvin),
        "iterations": int(fit.njev), "converged": bool(fit.success),
    }


def profile_metrics(log_resistance: np.ndarray, truth: Debond, threshold: float = 1e-2) -> dict[str, float | None]:
    """Ошибка профиля и положение дефекта: область, где ``R_c > threshold``."""
    y = np.linspace(0.0, WIDTH_MM, 1525)
    estimate = np.interp(y, NODES_MM, log_resistance)
    actual = np.log(truth.resistance(y))
    found, real = estimate > math.log(threshold), actual > math.log(threshold)
    step = y[1] - y[0]
    result: dict[str, float | None] = {
        "log_rmse": float(np.sqrt(np.mean((estimate - actual) ** 2))),
        "peak_resistance": float(np.exp(estimate.max())),
        "found_size_mm": float(found.sum() * step), "true_size_mm": float(real.sum() * step),
        "center_error_mm": None,
        "overlap": None,
    }
    if real.any():
        result["overlap"] = float((found & real).sum() / (found | real).sum())
        if found.any():
            result["center_error_mm"] = float(y[found].mean() - y[real].mean())
    return result
