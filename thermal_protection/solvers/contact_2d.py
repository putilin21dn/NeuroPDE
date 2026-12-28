"""Двумерные конечные объёмы для пакета с контактным сопротивлением ``R(y)``.

``x`` — по толщине (Дирихле на обоих торцах), ``y`` — вдоль стыка (боковые
стороны теплоизолированы). Время — BDF2, свойства берутся по экстраполяции
``2T^{n-1} - T^{n-2}``: шаг линейный и второго порядка, итераций нет.
Координаты и ``R`` безразмерные, как в ``LayeredProblem``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import solveh_banded

from thermal_protection.physics.layered_heating import LayeredProblem

FACE_ITERATIONS = 4


@dataclass(frozen=True)
class Grid2D:
    n_tile: int
    n_pad: int
    n_y: int
    n_times: int


@dataclass
class Solution2D:
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    temperature: np.ndarray  # (время, y, x)
    face_1: np.ndarray  # (время, y)
    face_2: np.ndarray
    flux: np.ndarray


def solve_contact_2d(problem: LayeredProblem, resistance: np.ndarray, width: float, grid: Grid2D) -> Solution2D:
    """``resistance`` — значения ``R`` в центрах ячеек по ``y``. Начальное поле нулевое."""
    if problem.right is None or problem.source_1 is not None or problem.source_2 is not None:
        raise ValueError("only Dirichlet ends and no sources are supported")
    if resistance.shape != (grid.n_y,) or np.any(resistance < 0.0):
        raise ValueError("resistance must be non-negative with one value per y cell")
    n1, n_x, n_y = grid.n_tile, grid.n_tile + grid.n_pad, grid.n_y
    dx = np.concatenate((
        np.full(n1, problem.interface / n1), np.full(grid.n_pad, (1.0 - problem.interface) / grid.n_pad)
    ))
    x = np.cumsum(dx) - 0.5 * dx
    dy = width / n_y
    y = (np.arange(n_y) + 0.5) * dy
    t = np.linspace(0.0, problem.t_final, grid.n_times)
    dt = float(t[1] - t[0])
    column = torch.from_numpy(t.reshape(-1, 1))
    left, right = (side(column).numpy().reshape(-1) for side in (problem.left, problem.right))

    field = np.zeros((grid.n_times, n_y, n_x))
    face_1, face_2, flux = (np.zeros((grid.n_times, n_y)) for _ in range(3))
    for step in range(1, grid.n_times):
        previous = field[step - 1]
        if step == 1:
            lead, history, guess = 1.0 / dt, previous / dt, previous
        else:
            older = field[step - 2]
            lead, history, guess = 1.5 / dt, (2.0 * previous - 0.5 * older) / dt, 2.0 * previous - older
        bands, rhs = _assemble(problem, guess, history, lead, left[step], right[step], resistance, dx, dy, n1)
        field[step] = solveh_banded(bands, rhs, lower=True, overwrite_ab=True, check_finite=False).reshape(n_y, n_x)
        face_1[step], face_2[step], flux[step], _ = _interface(problem, field[step], resistance, dx, n1)
    return Solution2D(x, y, t, field, face_1, face_2, flux)


def _assemble(problem, guess, history, lead, left, right, resistance, dx, dy, n1):
    k1, k2 = problem.material_1.conductivity_numpy, problem.material_2.conductivity_numpy
    n_y, n_x = guess.shape

    def by_layer(function_1, function_2, values: np.ndarray, split: int) -> np.ndarray:
        return np.concatenate((function_1(values[:, :split]), function_2(values[:, split:])), axis=1)

    capacity = by_layer(problem.material_1.capacity_numpy, problem.material_2.capacity_numpy, guess, n1)
    middle = 0.5 * (guess[:, :-1] + guess[:, 1:])
    along_x = by_layer(k1, k2, middle, n1 - 1) / (0.5 * (dx[:-1] + dx[1:]))
    along_x[:, n1 - 1] = _interface(problem, guess, resistance, dx, n1)[3]
    along_y = by_layer(k1, k2, 0.5 * (guess[:-1] + guess[1:]), n1) / dy**2 * dx
    wall_left = k1(0.5 * (guess[:, 0] + left)) / (0.5 * dx[0])
    wall_right = k2(0.5 * (guess[:, -1] + right)) / (0.5 * dx[-1])

    diagonal = capacity * lead * dx
    diagonal[:, :-1] += along_x
    diagonal[:, 1:] += along_x
    diagonal[:-1] += along_y
    diagonal[1:] += along_y
    diagonal[:, 0] += wall_left
    diagonal[:, -1] += wall_right
    rhs = capacity * history * dx
    rhs[:, 0] += wall_left * left
    rhs[:, -1] += wall_right * right

    bands = np.zeros((n_x + 1, n_y * n_x))
    bands[0] = diagonal.reshape(-1)
    coupling = np.zeros((n_y, n_x))
    coupling[:, :-1] = -along_x
    bands[1] = coupling.reshape(-1)
    bands[n_x, : (n_y - 1) * n_x] = -along_y.reshape(-1)
    return bands, rhs.reshape(-1)


def _interface(problem, values, resistance, dx, n1):
    """Температуры сторон стыка, поток ``k T_x`` и проводимость для каждого ``y``."""
    t_left, t_right = values[:, n1 - 1], values[:, n1]
    face_1 = face_2 = 0.5 * (t_left + t_right)
    for _ in range(FACE_ITERATIONS):
        half_1 = 0.5 * dx[n1 - 1] / problem.material_1.conductivity_numpy(0.5 * (t_left + face_1))
        half_2 = 0.5 * dx[n1] / problem.material_2.conductivity_numpy(0.5 * (face_2 + t_right))
        conductance = 1.0 / (half_1 + resistance + half_2)
        flux = conductance * (t_right - t_left)
        face_1, face_2 = t_left + flux * half_1, t_right - flux * half_2
    return face_1, face_2, flux, conductance
