"""Материалы слоя для прямой задачи теплопроводности.

``k(T)`` здесь — известная функция, а не обучаемое поле. Линейная и
экспоненциальная формы нужны только для проверки интерфейса. Это не
измеренные характеристики теплозащиты.

Объёмная теплоёмкость ``ρ c`` в этой постановке постоянна. Если позже
она станет функцией температуры, уравнение нужно будет записывать заново:
сейчас невязка равна ``ρ c T_t - ∂_x(k T_x)``, а не производной энтальпии.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class ConstantMaterial:
    """Постоянные ``k``, ``ρ`` и ``c``."""

    conductivity: float
    density: float = 1.0
    specific_heat: float = 1.0
    name: str = "constant"

    def __post_init__(self) -> None:
        if self.conductivity <= 0.0 or self.density <= 0.0 or self.specific_heat <= 0.0:
            raise ValueError("conductivity, density and specific heat must be positive")

    def thermal_conductivity(self, temperature: Tensor) -> Tensor:
        _require_temperature(temperature)
        return torch.full_like(temperature, self.conductivity)

    def volumetric_heat_capacity(self, temperature: Tensor | None = None) -> Tensor:
        value = self.density * self.specific_heat
        if temperature is None:
            return torch.tensor(value)
        _require_temperature(temperature)
        return torch.full_like(temperature, value)

    def thermal_conductivity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        values = np.asarray(temperature, dtype=np.float64)
        return np.full(values.shape, self.conductivity, dtype=np.float64)


@dataclass(frozen=True)
class LinearConductivityMaterial:
    """Демонстрационный закон ``k(T) = k0 (1 + α T)``.

    На области эксперимента его нельзя подставлять вместо измерения:
    при большом ``α T`` проводимость может стать отрицательной.
    """

    k0: float
    alpha: float
    density: float = 1.0
    specific_heat: float = 1.0
    name: str = "linear"

    def __post_init__(self) -> None:
        if self.k0 <= 0.0 or self.density <= 0.0 or self.specific_heat <= 0.0:
            raise ValueError("k0, density and specific heat must be positive")

    def thermal_conductivity(self, temperature: Tensor) -> Tensor:
        _require_temperature(temperature)
        return self.k0 * (1.0 + self.alpha * temperature)

    def volumetric_heat_capacity(self, temperature: Tensor | None = None) -> Tensor:
        value = self.density * self.specific_heat
        if temperature is None:
            return torch.tensor(value)
        _require_temperature(temperature)
        return torch.full_like(temperature, value)

    def thermal_conductivity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        values = np.asarray(temperature, dtype=np.float64)
        return self.k0 * (1.0 + self.alpha * values)


@dataclass(frozen=True)
class ExponentialConductivityMaterial:
    """Демонстрационный закон ``k(T) = k0 exp(α T)``.

    Форма проверяет, что у двух слоёв могут быть разные функции.
    К теплозащитным материалам она не привязана.
    """

    k0: float
    alpha: float
    density: float = 1.0
    specific_heat: float = 1.0
    name: str = "exponential"

    def __post_init__(self) -> None:
        if self.k0 <= 0.0 or self.density <= 0.0 or self.specific_heat <= 0.0:
            raise ValueError("k0, density and specific heat must be positive")

    def thermal_conductivity(self, temperature: Tensor) -> Tensor:
        _require_temperature(temperature)
        return self.k0 * torch.exp(self.alpha * temperature)

    def volumetric_heat_capacity(self, temperature: Tensor | None = None) -> Tensor:
        value = self.density * self.specific_heat
        if temperature is None:
            return torch.tensor(value)
        _require_temperature(temperature)
        return torch.full_like(temperature, value)

    def thermal_conductivity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        values = np.asarray(temperature, dtype=np.float64)
        return self.k0 * np.exp(self.alpha * values)


def _require_temperature(temperature: Tensor) -> None:
    if temperature.ndim < 1:
        raise ValueError("temperature must have a batch dimension")
