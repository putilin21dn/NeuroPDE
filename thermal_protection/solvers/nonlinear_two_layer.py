"""Конечные объёмы для двух слоёв с ``k_i(T)`` и ``C_i(T)``.

Время — BDF2 (первый шаг неявный Эйлер), нелинейность — итерации Пикара.
Поток через стык берётся по последовательному сопротивлению двух полуячеек.
Температура грани при этом сама неизвестна и уточняется вместе с ``k_i``:
гармоническое среднее по температурам центров не подставляется.
Контактное сопротивление включается последовательно с полуячейками, тогда у
грани две температуры: со стороны слоя 1 и со стороны слоя 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import solve_banded

from thermal_protection.physics.layered_heating import LayeredProblem

PICARD_LIMIT = 60
PICARD_TOLERANCE = 1e-11
FACE_ITERATIONS = 4


@dataclass
class NonlinearReference:
    x: np.ndarray
    t: np.ndarray
    temperature: np.ndarray
    interface_temperature: np.ndarray
    interface_flux: np.ndarray
    max_picard_iterations: int
    interface_temperature_2: np.ndarray | None = None


def solve_nonlinear_two_layer(problem: LayeredProblem, n_cells: int, n_times: int) -> NonlinearReference:
    if n_times < 3:
        raise ValueError("BDF2 needs at least three time levels")
    dx = 1.0 / n_cells
    n_left = int(round(problem.interface / dx))
    if abs(n_left * dx - problem.interface) > 1e-10 or not 1 < n_left < n_cells - 1:
        raise ValueError("interface must be a cell face with at least two cells on each side")
    x = (np.arange(n_cells) + 0.5) * dx
    t = np.linspace(0.0, problem.t_final, n_times)
    dt = float(t[1] - t[0])
    left = _time_values(problem.left, t)
    right = None if problem.right is None else _time_values(problem.right, t)
    source = _source_table(problem, x, t, n_left)

    field = np.empty((n_times, n_cells))
    field[0, :n_left] = _space_values(problem.initial_1, x[:n_left])
    field[0, n_left:] = _space_values(problem.initial_2, x[n_left:])
    face_temperature = np.empty(n_times)
    face_temperature_2 = np.empty(n_times)
    face_flux = np.empty(n_times)
    face_temperature[0], face_temperature_2[0], face_flux[0], _ = _interface_state(problem, field[0], n_left, dx)

    worst = 0
    for step in range(1, n_times):
        if step == 1:
            lead, history = 1.0 / dt, field[0] / dt
            guess = field[0].copy()
        else:
            lead = 1.5 / dt
            history = (2.0 * field[step - 1] - 0.5 * field[step - 2]) / dt
            guess = 2.0 * field[step - 1] - field[step - 2]
        for iteration in range(1, PICARD_LIMIT + 1):
            updated = _linear_step(
                problem, guess, history, lead, source[step], left[step],
                None if right is None else right[step], n_left, dx,
            )
            change = float(np.max(np.abs(updated - guess)))
            guess = updated
            if change < PICARD_TOLERANCE:
                break
        else:
            raise RuntimeError(f"Picard did not converge at step {step}: {change:.3e}")
        worst = max(worst, iteration)
        field[step] = guess
        face_temperature[step], face_temperature_2[step], face_flux[step], _ = _interface_state(problem, guess, n_left, dx)
    return NonlinearReference(x, t, field, face_temperature, face_flux, worst, face_temperature_2)


def _linear_step(problem, guess, history, lead, source, left, right, n_left, dx) -> np.ndarray:
    k1 = problem.material_1.conductivity_numpy
    k2 = problem.material_2.conductivity_numpy
    capacity = np.concatenate(
        (problem.material_1.capacity_numpy(guess[:n_left]), problem.material_2.capacity_numpy(guess[n_left:]))
    )
    middle = 0.5 * (guess[:-1] + guess[1:])
    conductance = np.empty(guess.size - 1)
    conductance[: n_left - 1] = k1(middle[: n_left - 1]) / dx
    conductance[n_left:] = k2(middle[n_left:]) / dx
    conductance[n_left - 1] = _interface_state(problem, guess, n_left, dx)[3]
    left_conductance = float(k1(np.asarray(0.5 * (guess[0] + left)))) / (0.5 * dx)

    diagonal = capacity * lead
    diagonal[:-1] += conductance / dx
    diagonal[1:] += conductance / dx
    rhs = capacity * history + source
    diagonal[0] += left_conductance / dx
    rhs[0] += left_conductance * left / dx
    if right is not None:
        right_conductance = float(k2(np.asarray(0.5 * (guess[-1] + right)))) / (0.5 * dx)
        diagonal[-1] += right_conductance / dx
        rhs[-1] += right_conductance * right / dx
    bands = np.zeros((3, guess.size))
    bands[0, 1:] = -conductance / dx
    bands[1] = diagonal
    bands[2, :-1] = -conductance / dx
    return solve_banded((1, 1), bands, rhs)


def _interface_state(problem, values, n_left: int, dx: float) -> tuple[float, float, float, float]:
    """Температуры двух сторон грани, поток ``k T_x`` и проводимость между центрами."""
    t_left, t_right = float(values[n_left - 1]), float(values[n_left])
    face_1 = face_2 = 0.5 * (t_left + t_right)
    for _ in range(FACE_ITERATIONS):
        half_1 = 0.5 * dx / float(problem.material_1.conductivity_numpy(np.asarray(0.5 * (t_left + face_1))))
        half_2 = 0.5 * dx / float(problem.material_2.conductivity_numpy(np.asarray(0.5 * (face_2 + t_right))))
        conductance = 1.0 / (half_1 + problem.contact_resistance + half_2)
        flux = conductance * (t_right - t_left)
        face_1, face_2 = t_left + flux * half_1, t_right - flux * half_2
    return face_1, face_2, flux, conductance

def _space_values(function, x: np.ndarray) -> np.ndarray:
    return function(torch.from_numpy(x.reshape(-1, 1).copy())).numpy().reshape(-1)


def _time_values(function, t: np.ndarray) -> np.ndarray:
    return function(torch.from_numpy(t.reshape(-1, 1).copy())).numpy().reshape(-1)


def _source_table(problem: LayeredProblem, x: np.ndarray, t: np.ndarray, n_left: int) -> np.ndarray:
    table = np.zeros((t.size, x.size))
    for source, columns in ((problem.source_1, slice(0, n_left)), (problem.source_2, slice(n_left, x.size))):
        if source is None:
            continue
        x_part = x[columns]
        for start in range(0, t.size, 200):
            t_part = t[start : start + 200]
            tt, xx = np.meshgrid(t_part, x_part, indexing="ij")
            values = source(torch.from_numpy(xx.reshape(-1, 1).copy()), torch.from_numpy(tt.reshape(-1, 1).copy()))
            table[start : start + 200, columns] = values.numpy().reshape(tt.shape)
    return table
