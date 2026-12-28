"""Консервативные одномерные схемы для проверки PINN.

Однородные схемы экспериментов 1 и 2 не менялись. Двухслойная схема —
неявный Эйлер в конечных объёмах: поток на грани между разными
постоянными ``k`` берётся по сопротивлению полуячеек. Для ``k(T)``
готового решателя нет.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


def crank_nicolson_dirichlet(
    diffusivity: float,
    x: np.ndarray,
    t: np.ndarray,
    initial_values: np.ndarray,
    left_values: np.ndarray,
    right_values: np.ndarray,
) -> np.ndarray:
    """Неявная схема Кранка–Николсон для ``T_t = a T_xx`` с условиями Дирихле.

    Возвращает поле формы ``(len(t), len(x))``.
    """
    _require_uniform_grid(x, t)
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    r = diffusivity * dt / dx**2
    n_interior = x.size - 2
    solution = np.zeros((t.size, x.size), dtype=np.float64)
    solution[0] = initial_values
    solution[:, 0] = left_values
    solution[:, -1] = right_values

    bands = np.zeros((3, n_interior), dtype=np.float64)
    bands[0, 1:] = -0.5 * r
    bands[1, :] = 1.0 + r
    bands[2, :-1] = -0.5 * r

    current = initial_values[1:-1].astype(np.float64, copy=True)
    rhs_diagonal = 1.0 - r
    rhs_off = 0.5 * r
    for step in range(t.size - 1):
        rhs = rhs_diagonal * current
        rhs[1:] += rhs_off * current[:-1]
        rhs[:-1] += rhs_off * current[1:]
        rhs[0] += 0.5 * r * (solution[step, 0] + left_values[step + 1])
        rhs[-1] += 0.5 * r * (solution[step, -1] + right_values[step + 1])
        current = solve_banded((1, 1), bands, rhs)
        solution[step + 1, 1:-1] = current
    return solution


def backward_euler_nonlinear_dirichlet(
    x: np.ndarray,
    t: np.ndarray,
    initial_values: np.ndarray,
    left_values: np.ndarray,
    right_values: np.ndarray,
    conductivity: Callable[[np.ndarray], np.ndarray],
    source: Callable[[np.ndarray, float], np.ndarray],
    volumetric_heat_capacity: float = 1.0,
    picard_iterations: int = 20,
    picard_tolerance: float = 1e-10,
) -> np.ndarray:
    """Неявная консервативная схема для ``ρ c T_t = ∂_x(k(T) T_x) + q``.

    Проводимость на грани замораживается итерациями Пикара. Поток записывается
    в дивергентной форме, без отдельного раскрытия ``k'(T)``.
    """
    _require_uniform_grid(x, t)
    if volumetric_heat_capacity <= 0.0:
        raise ValueError("volumetric heat capacity must be positive")
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    capacity_over_dt = volumetric_heat_capacity / dt
    n_interior = x.size - 2
    solution = np.zeros((t.size, x.size), dtype=np.float64)
    solution[0] = initial_values
    solution[:, 0] = left_values
    solution[:, -1] = right_values
    interior_x = x[1:-1]

    for step in range(t.size - 1):
        guess = solution[step].copy()
        guess[0] = left_values[step + 1]
        guess[-1] = right_values[step + 1]
        previous = solution[step, 1:-1]
        forcing = np.asarray(source(interior_x, float(t[step + 1])), dtype=np.float64)
        for _ in range(picard_iterations):
            updated = _solve_frozen_conductivity(
                guess,
                previous,
                forcing,
                conductivity,
                capacity_over_dt,
                dx,
                n_interior,
            )
            change = float(np.max(np.abs(updated - guess[1:-1])))
            guess[1:-1] = updated
            if change < picard_tolerance:
                break
        solution[step + 1] = guess
    return solution


def _solve_frozen_conductivity(
    guess: np.ndarray,
    previous: np.ndarray,
    forcing: np.ndarray,
    conductivity: Callable[[np.ndarray], np.ndarray],
    capacity_over_dt: float,
    dx: float,
    n_interior: int,
) -> np.ndarray:
    face_temperature = 0.5 * (guess[:-1] + guess[1:])
    face_conductivity = np.asarray(conductivity(face_temperature), dtype=np.float64)
    if np.any(face_conductivity <= 0.0):
        raise ValueError("conductivity must stay positive on the finite-difference faces")
    scale = face_conductivity / dx**2
    left_face = scale[:n_interior]
    right_face = scale[1 : n_interior + 1]
    bands = np.zeros((3, n_interior), dtype=np.float64)
    bands[0, 1:] = -right_face[:-1]
    bands[1, :] = capacity_over_dt + left_face + right_face
    bands[2, :-1] = -left_face[1:]
    rhs = capacity_over_dt * previous + forcing
    rhs[0] += left_face[0] * guess[0]
    rhs[-1] += right_face[-1] * guess[-1]
    return solve_banded((1, 1), bands, rhs)


@dataclass(frozen=True)
class TwoLayerMedium:
    """Постоянные свойства двух слоёв и равномерная сетка ячеек.

    Стык обязан попасть на грань. При ``x ∈ [0, 1]`` и ``ξ = 0.5`` для этого
    достаточно чётного ``n_cells``.
    """

    x_left: float = 0.0
    x_right: float = 1.0
    interface: float = 0.5
    conductivity_1: float = 1.0
    conductivity_2: float = 5.0
    density_1: float = 1.0
    density_2: float = 1.0
    specific_heat_1: float = 1.0
    specific_heat_2: float = 1.0
    n_cells: int = 100

    def __post_init__(self) -> None:
        if not self.x_left < self.interface < self.x_right:
            raise ValueError("interface must lie strictly inside the domain")
        if self.n_cells < 2:
            raise ValueError("n_cells must be at least 2")
        for name in (
            "conductivity_1",
            "conductivity_2",
            "density_1",
            "density_2",
            "specific_heat_1",
            "specific_heat_2",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass
class TwoLayerFiniteDifferenceResult:
    x: np.ndarray
    t: np.ndarray
    temperature: np.ndarray
    interface_flux: np.ndarray
    interface_temperature: np.ndarray
    interface_temperature_gap: np.ndarray
    left_boundary_flux: np.ndarray
    right_boundary_flux: np.ndarray
    energy: np.ndarray
    energy_from_flux: np.ndarray
    energy_balance_error: np.ndarray
    dx: float
    dt: float
    n_left: int
    interface_conductivity: float
    left_values: np.ndarray
    right_values: np.ndarray


def harmonic_face_conductivity(
    k_left: float | np.ndarray,
    k_right: float | np.ndarray,
    distance_left: float,
    distance_right: float,
) -> float | np.ndarray:
    """Проводимость грани при постоянных ``k`` по последовательному сопротивлению.

    ``distance_left`` и ``distance_right`` — расстояния от центров соседних
    ячеек до грани. При равных расстояниях формула совпадает с
    ``2 k_left k_right / (k_left + k_right)``. Для ``k(T)`` её нельзя
    подставлять вместо решения на грани.
    """
    left = np.asarray(k_left, dtype=np.float64)
    right = np.asarray(k_right, dtype=np.float64)
    if np.any(left <= 0.0) or np.any(right <= 0.0):
        raise ValueError("conductivities must be positive")
    if distance_left <= 0.0 or distance_right <= 0.0:
        raise ValueError("face distances must be positive")
    conductivity = (distance_left + distance_right) / (distance_left / left + distance_right / right)
    if np.isscalar(k_left) and np.isscalar(k_right):
        return float(conductivity)
    return conductivity


def face_flux_temperature_dependent(*_args: object, **_kwargs: object) -> np.ndarray:
    """Точка расширения для потока на грани при ``k(T)``.

    Гармоническое среднее ``k(T_left)`` и ``k(T_right)`` не реализовано
    и не должно использоваться как замена: на полуячейках сопротивления
    сами зависят от неизвестной температуры грани.
    """
    raise NotImplementedError(
        "A nonlinear face flux for k(T) needs its own face equation. "
        "Harmonic averaging of k(T) is not implemented and is not a solver."
    )


def cell_centers(medium: TwoLayerMedium) -> np.ndarray:
    dx = (medium.x_right - medium.x_left) / medium.n_cells
    return medium.x_left + (np.arange(medium.n_cells, dtype=np.float64) + 0.5) * dx


def solve_two_layer_steady(medium: TwoLayerMedium, temperature_left: float, temperature_right: float) -> np.ndarray:
    """Стационарное поле той же пространственной схемы, что и неявный Эйлер."""
    prepared = _prepare_medium(medium)
    bands, left_scale, right_scale = _diffusion_bands(
        alpha=np.zeros(medium.n_cells, dtype=np.float64),
        cell_conductivity=prepared.cell_conductivity,
        face_conductivity=prepared.face_conductivity,
        dx=prepared.dx,
    )
    rhs = np.zeros(medium.n_cells, dtype=np.float64)
    rhs[0] = left_scale * temperature_left
    rhs[-1] = right_scale * temperature_right
    return solve_banded((1, 1), bands, rhs)


def solve_two_layer_backward_euler(
    medium: TwoLayerMedium,
    t: np.ndarray,
    initial_values: np.ndarray,
    left_values: np.ndarray,
    right_values: np.ndarray,
) -> TwoLayerFiniteDifferenceResult:
    """Неявный Эйлер для ``ρ c T_t = ∂_x(k T_x)`` с Дирихле на торцах.

    Ячейка ``j`` занимает отрезок длины ``dx``. Поток через внутреннюю грань
    ``q = k_face (T_{j+1} - T_j) / dx``. На торце расстояние до центра равно
    ``dx/2``, поэтому ``q_left = 2 k_1 (T_0 - T_L) / dx``. Матрица не зависит
    от времени, потому что ``k``, ``ρ`` и ``c`` постоянны. Схема консервативна:
    сумма по ячейкам даёт только торцевые потоки, стыковый поток сокращается.
    """
    times = np.asarray(t, dtype=np.float64)
    initial = np.asarray(initial_values, dtype=np.float64)
    left = np.asarray(left_values, dtype=np.float64)
    right = np.asarray(right_values, dtype=np.float64)
    dt = _uniform_step(times, minimum=2, label="time grid")
    prepared = _prepare_medium(medium)
    if initial.shape != (medium.n_cells,):
        raise ValueError(f"initial_values must have shape {(medium.n_cells,)}, got {initial.shape}")
    if left.shape != times.shape or right.shape != times.shape:
        raise ValueError("left_values and right_values must match the time grid")
    if not np.all(np.isfinite(initial)) or not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("initial and boundary values must be finite")

    alpha = prepared.capacity / dt
    bands, left_scale, right_scale = _diffusion_bands(
        alpha=alpha,
        cell_conductivity=prepared.cell_conductivity,
        face_conductivity=prepared.face_conductivity,
        dx=prepared.dx,
    )
    temperature = np.zeros((times.size, medium.n_cells), dtype=np.float64)
    temperature[0] = initial
    interface_flux = np.zeros(times.size, dtype=np.float64)
    interface_temperature = np.zeros(times.size, dtype=np.float64)
    interface_gap = np.zeros(times.size, dtype=np.float64)
    left_flux = np.zeros(times.size, dtype=np.float64)
    right_flux = np.zeros(times.size, dtype=np.float64)
    _store_fluxes(
        temperature[0],
        float(left[0]),
        float(right[0]),
        prepared,
        left_flux,
        right_flux,
        interface_flux,
        interface_temperature,
        interface_gap,
        0,
    )

    current = initial.copy()
    for step in range(times.size - 1):
        rhs = alpha * current
        rhs[0] += left_scale * left[step + 1]
        rhs[-1] += right_scale * right[step + 1]
        current = solve_banded((1, 1), bands, rhs)
        temperature[step + 1] = current
        _store_fluxes(
            current,
            float(left[step + 1]),
            float(right[step + 1]),
            prepared,
            left_flux,
            right_flux,
            interface_flux,
            interface_temperature,
            interface_gap,
            step + 1,
        )

    energy = temperature @ prepared.capacity * prepared.dx
    boundary_input = dt * (right_flux[1:] - left_flux[1:])
    energy_from_flux = np.empty_like(energy)
    energy_from_flux[0] = energy[0]
    energy_from_flux[1:] = energy[0] + np.cumsum(boundary_input)
    return TwoLayerFiniteDifferenceResult(
        x=prepared.x,
        t=times,
        temperature=temperature,
        interface_flux=interface_flux,
        interface_temperature=interface_temperature,
        interface_temperature_gap=interface_gap,
        left_boundary_flux=left_flux,
        right_boundary_flux=right_flux,
        energy=energy,
        energy_from_flux=energy_from_flux,
        energy_balance_error=energy[1:] - energy_from_flux[1:],
        dx=prepared.dx,
        dt=dt,
        n_left=prepared.n_left,
        interface_conductivity=prepared.interface_conductivity,
        left_values=left,
        right_values=right,
    )


@dataclass(frozen=True)
class _PreparedMedium:
    x: np.ndarray
    dx: float
    n_left: int
    cell_conductivity: np.ndarray
    capacity: np.ndarray
    face_conductivity: np.ndarray
    interface_conductivity: float


def _prepare_medium(medium: TwoLayerMedium) -> _PreparedMedium:
    dx = (medium.x_right - medium.x_left) / medium.n_cells
    n_left = int(round((medium.interface - medium.x_left) / dx))
    if abs(medium.x_left + n_left * dx - medium.interface) > 1e-8 * max(1.0, dx):
        raise ValueError(
            "interface is not on a cell face; choose n_cells so that "
            "(interface - x_left) is an integer multiple of dx"
        )
    if n_left < 1 or n_left >= medium.n_cells:
        raise ValueError("each layer needs at least one cell")
    conductivity = np.empty(medium.n_cells, dtype=np.float64)
    capacity = np.empty(medium.n_cells, dtype=np.float64)
    conductivity[:n_left] = medium.conductivity_1
    conductivity[n_left:] = medium.conductivity_2
    capacity[:n_left] = medium.density_1 * medium.specific_heat_1
    capacity[n_left:] = medium.density_2 * medium.specific_heat_2
    half = dx / 2.0
    face_conductivity = np.asarray(
        harmonic_face_conductivity(conductivity[:-1], conductivity[1:], half, half),
        dtype=np.float64,
    )
    return _PreparedMedium(
        x=cell_centers(medium),
        dx=dx,
        n_left=n_left,
        cell_conductivity=conductivity,
        capacity=capacity,
        face_conductivity=face_conductivity,
        interface_conductivity=float(face_conductivity[n_left - 1]),
    )


def _diffusion_bands(
    alpha: np.ndarray,
    cell_conductivity: np.ndarray,
    face_conductivity: np.ndarray,
    dx: float,
) -> tuple[np.ndarray, float, float]:
    inv_dx2 = 1.0 / dx**2
    diagonal = alpha.copy()
    diagonal[0] = alpha[0] + (face_conductivity[0] + 2.0 * cell_conductivity[0]) * inv_dx2
    diagonal[-1] = alpha[-1] + (face_conductivity[-1] + 2.0 * cell_conductivity[-1]) * inv_dx2
    if diagonal.size > 2:
        diagonal[1:-1] = alpha[1:-1] + (face_conductivity[:-1] + face_conductivity[1:]) * inv_dx2
    off = -face_conductivity * inv_dx2
    bands = np.zeros((3, diagonal.size), dtype=np.float64)
    bands[0, 1:] = off
    bands[1, :] = diagonal
    bands[2, :-1] = off
    left_scale = 2.0 * cell_conductivity[0] * inv_dx2
    right_scale = 2.0 * cell_conductivity[-1] * inv_dx2
    return bands, float(left_scale), float(right_scale)


def _store_fluxes(
    temperature: np.ndarray,
    temperature_left: float,
    temperature_right: float,
    prepared: _PreparedMedium,
    left_flux: np.ndarray,
    right_flux: np.ndarray,
    interface_flux: np.ndarray,
    interface_temperature: np.ndarray,
    interface_gap: np.ndarray,
    index: int,
) -> None:
    half = prepared.dx / 2.0
    left_index = prepared.n_left - 1
    right_index = prepared.n_left
    flux = prepared.interface_conductivity * (temperature[right_index] - temperature[left_index]) / prepared.dx
    from_left = temperature[left_index] + flux * half / prepared.cell_conductivity[left_index]
    from_right = temperature[right_index] - flux * half / prepared.cell_conductivity[right_index]
    left_flux[index] = 2.0 * prepared.cell_conductivity[0] * (temperature[0] - temperature_left) / prepared.dx
    right_flux[index] = 2.0 * prepared.cell_conductivity[-1] * (temperature_right - temperature[-1]) / prepared.dx
    interface_flux[index] = flux
    interface_temperature[index] = 0.5 * (from_left + from_right)
    interface_gap[index] = from_left - from_right


def _uniform_step(values: np.ndarray, minimum: int, label: str) -> float:
    if values.ndim != 1 or values.size < minimum:
        raise ValueError(f"{label} must be one-dimensional with at least {minimum} points")
    steps = np.diff(values)
    if np.any(steps <= 0.0):
        raise ValueError(f"{label} must be strictly increasing")
    if np.max(np.abs(steps - steps[0])) > 1e-10 * max(1.0, abs(float(steps[0]))):
        raise ValueError(f"{label} must be uniform")
    return float(steps[0])


def _require_uniform_grid(x: np.ndarray, t: np.ndarray) -> None:
    if x.ndim != 1 or t.ndim != 1 or x.size < 3 or t.size < 2:
        raise ValueError("x and t must be one-dimensional, with at least three spatial nodes and two times")
    dx = np.diff(x)
    dt = np.diff(t)
    if np.max(np.abs(dx - dx[0])) > 1e-10 * max(1.0, abs(float(dx[0]))):
        raise ValueError("spatial grid must be uniform")
    if np.max(np.abs(dt - dt[0])) > 1e-10 * max(1.0, abs(float(dt[0]))):
        raise ValueError("time grid must be uniform")
