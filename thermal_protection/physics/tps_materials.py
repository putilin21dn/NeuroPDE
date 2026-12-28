"""Материалы серии 5: полиномиальные законы и измеренные свойства теплозащиты.

Законы ``k(θ)`` и ``C(θ) = ρ c_p(θ)`` заданы полиномами безразмерной
температуры. Полином выбран намеренно: кусочно-линейная таблица имеет
разрывную ``k'(T)``, и в невязке PINN она дала бы ложные скачки.

Таблицы LI-900 и SIP перепечатаны из NASA Ames TPSX Materials Database
(https://tpsx.arc.nasa.gov, материалы id=1 и id=11), давление 1 атм.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

INCH = 0.0254

# (T, K; k, Вт/(м·К)), через толщину, 101330 Па, погрешность ±18 %
LI900_CONDUCTIVITY = np.array(
    [
        (116.667, 4.03e-2), (255.556, 4.76e-2), (394.444, 5.90e-2), (533.333, 7.50e-2),
        (672.222, 9.24e-2), (811.111, 1.14e-1), (950.0, 1.35e-1), (1088.89, 1.63e-1),
        (1227.78, 1.96e-1), (1366.67, 2.35e-1), (1533.33, 2.89e-1), (1644.44, 3.36e-1),
        (1811.11, 4.19e-1), (1922.22, 5.02e-1),
    ]
)
# (T, K; c_p, Дж/(кг·К)), погрешность ±10 %
LI900_SPECIFIC_HEAT = np.array(
    [
        (116.483, 293.0), (172.039, 440.0), (255.372, 628.0), (394.261, 879.0), (533.15, 1060.0),
        (672.039, 1150.0), (810.928, 1210.0), (949.817, 1240.0), (1088.71, 1260.0), (1199.82, 1260.0),
        (1227.59, 1270.0), (1366.48, 1270.0), (1533.15, 1270.0), (1922.04, 1270.0),
    ]
)
LI900_DENSITY = 144.0

# Через толщину, 101315 Па
SIP_CONDUCTIVITY = np.array(
    [
        (116.667, 1.85e-2), (255.556, 3.55e-2), (311.111, 4.22e-2), (366.667, 4.93e-2),
        (422.222, 5.71e-2), (477.778, 6.61e-2), (588.889, 8.53e-2), (700.0, 1.07e-1),
    ]
)
SIP_SPECIFIC_HEAT = np.array(
    [(116.667, 1260.0), (255.556, 1310.0), (366.667, 1340.0), (477.778, 1400.0), (588.889, 1440.0)]
)
SIP_DENSITY = 86.5
SIP_MULTIPLE_USE_LIMIT = 506.0


@dataclass(frozen=True)
class PolynomialMaterial:
    """``k(θ)`` и ``C(θ)`` с коэффициентами по возрастанию степени."""

    conductivity: tuple[float, ...]
    capacity: tuple[float, ...] = (1.0,)
    name: str = "polynomial"

    def thermal_conductivity(self, temperature: Tensor) -> Tensor:
        return _horner(self.conductivity, temperature)

    def volumetric_heat_capacity(self, temperature: Tensor) -> Tensor:
        return _horner(self.capacity, temperature)

    def conductivity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        return np.polynomial.polynomial.polyval(np.asarray(temperature, dtype=np.float64), self.conductivity)

    def capacity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        return np.polynomial.polynomial.polyval(np.asarray(temperature, dtype=np.float64), self.capacity)

    def require_positive(self, low: float, high: float) -> None:
        grid = np.linspace(low, high, 2001)
        if np.min(self.conductivity_numpy(grid)) <= 0.0 or np.min(self.capacity_numpy(grid)) <= 0.0:
            raise ValueError(f"{self.name}: k and C must stay positive on [{low}, {high}]")


@dataclass(frozen=True)
class TableFit:
    coefficients: tuple[float, ...]
    max_relative_error: float
    t_min: float
    t_max: float


def fit_table(
    table: np.ndarray,
    degree: int,
    t_low: float,
    t_high: float,
    t_offset: float,
    t_scale: float,
) -> TableFit:
    """Полином по ``θ = (T - t_offset) / t_scale`` с минимизацией относительной ошибки."""
    selected = table[(table[:, 0] >= t_low) & (table[:, 0] <= t_high)]
    if selected.shape[0] <= degree:
        raise ValueError("not enough table rows for the requested degree")
    theta = (selected[:, 0] - t_offset) / t_scale
    values = selected[:, 1]
    coefficients = np.polynomial.polynomial.polyfit(theta, values, degree, w=1.0 / values)
    fitted = np.polynomial.polynomial.polyval(theta, coefficients)
    return TableFit(
        coefficients=tuple(float(value) for value in coefficients),
        max_relative_error=float(np.max(np.abs(fitted / values - 1.0))),
        t_min=float(selected[0, 0]),
        t_max=float(selected[-1, 0]),
    )


def _horner(coefficients: tuple[float, ...], temperature: Tensor) -> Tensor:
    result = torch.full_like(temperature, coefficients[-1])
    for value in reversed(coefficients[:-1]):
        result = result * temperature + value
    return result
