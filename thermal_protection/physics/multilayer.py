"""Двухслойная теплопроводность.

Поток в постановке проекта — величина ``k dT/dx``, без смены знака на стыке.
При идеальном контакте она непрерывна. Контактного сопротивления нет.
Стационарная задача эксперимента 3 и нестационарная задача эксперимента 4
живут рядом: параметры стационарного класса не менялись.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class TwoLayerSteady:
    """Кусочно-линейное стационарное поле при ``q = 0`` и разных ``k``.

    Параметры не зашиты в формулу температуры: длины слоёв выводятся из
    координат ``x_left``, ``interface`` и ``x_right``.
    """

    x_left: float = 0.0
    x_right: float = 1.0
    interface: float = 0.5
    conductivity_1: float = 1.0
    conductivity_2: float = 5.0
    temperature_left: float = 0.0
    temperature_right: float = 1.0

    def __post_init__(self) -> None:
        if not self.x_left < self.interface < self.x_right:
            raise ValueError("interface must lie strictly inside the domain")
        if self.conductivity_1 <= 0.0 or self.conductivity_2 <= 0.0:
            raise ValueError("conductivities must be positive")

    @property
    def length_1(self) -> float:
        return self.interface - self.x_left

    @property
    def length_2(self) -> float:
        return self.x_right - self.interface

    @property
    def flux(self) -> float:
        """Постоянный поток ``A = (T_R - T_L) / (L1/k1 + L2/k2)``."""
        resistance = self.length_1 / self.conductivity_1 + self.length_2 / self.conductivity_2
        return (self.temperature_right - self.temperature_left) / resistance

    @property
    def slope_1(self) -> float:
        return self.flux / self.conductivity_1

    @property
    def slope_2(self) -> float:
        return self.flux / self.conductivity_2

    @property
    def interface_temperature(self) -> float:
        return self.temperature_left + self.slope_1 * self.length_1

    def temperature_1(self, x: Tensor) -> Tensor:
        return self.temperature_left + self.slope_1 * (x - self.x_left)

    def temperature_2(self, x: Tensor) -> Tensor:
        return self.interface_temperature + self.slope_2 * (x - self.interface)

    def temperature_numpy(self, x: np.ndarray) -> np.ndarray:
        """Температура на произвольной сетке. На стыке оба куска совпадают."""
        coordinates = np.asarray(x, dtype=np.float64)
        left = self.temperature_left + self.slope_1 * (coordinates - self.x_left)
        right = self.interface_temperature + self.slope_2 * (coordinates - self.interface)
        return np.where(coordinates <= self.interface, left, right)


@dataclass(frozen=True)
class TwoLayerTransient:
    """Нестационарные два слоя с постоянными, но разными свойствами.

    Базовый профиль ``sin(π(x-x_L)/(x_R-x_L))`` равен нулю на обоих торцах,
    поэтому углы ``(x, t) = (0, 0)`` и ``(1, 0)`` не сталкивают начальное
    условие с Дирихле. ``initial_amplitude`` — множитель этого синуса.
    Постоянный профиль допускается только если он совпадает с обоими торцами.
    """

    x_left: float = 0.0
    x_right: float = 1.0
    interface: float = 0.5
    t_min: float = 0.0
    t_final: float = 0.1
    conductivity_1: float = 1.0
    conductivity_2: float = 5.0
    density_1: float = 1.0
    density_2: float = 1.0
    specific_heat_1: float = 1.0
    specific_heat_2: float = 1.0
    temperature_left: float = 0.0
    temperature_right: float = 0.0
    initial_amplitude: float = 1.0
    initial_profile: str = "sine"

    def __post_init__(self) -> None:
        if not self.x_left < self.interface < self.x_right:
            raise ValueError("interface must lie strictly inside the domain")
        if self.t_final <= self.t_min:
            raise ValueError("t_final must be greater than t_min")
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
        if self.initial_profile not in {"sine", "constant"}:
            raise ValueError("initial_profile must be 'sine' or 'constant'")
        if not math.isfinite(self.initial_amplitude):
            raise ValueError("initial_amplitude must be finite")
        left_gap = abs(self.initial_numpy(self.x_left) - self.temperature_left)
        right_gap = abs(self.initial_numpy(self.x_right) - self.temperature_right)
        if left_gap > 1e-12 or right_gap > 1e-12:
            raise ValueError(
                "initial profile and Dirichlet values disagree at a space-time corner; "
                "the sine profile needs zero boundary values"
            )

    @property
    def length_1(self) -> float:
        return self.interface - self.x_left

    @property
    def length_2(self) -> float:
        return self.x_right - self.interface

    @property
    def volumetric_heat_capacity_1(self) -> float:
        return self.density_1 * self.specific_heat_1

    @property
    def volumetric_heat_capacity_2(self) -> float:
        return self.density_2 * self.specific_heat_2

    @property
    def layers_are_identical(self) -> bool:
        return (
            self.conductivity_1 == self.conductivity_2
            and self.density_1 == self.density_2
            and self.specific_heat_1 == self.specific_heat_2
        )

    def initial_temperature(self, x: Tensor) -> Tensor:
        if self.initial_profile == "sine":
            span = self.x_right - self.x_left
            return self.initial_amplitude * torch.sin(math.pi * (x - self.x_left) / span)
        return torch.full_like(x, self.initial_amplitude)

    def initial_numpy(self, x: np.ndarray | float) -> np.ndarray:
        coordinates = np.asarray(x, dtype=np.float64)
        if self.initial_profile == "sine":
            span = self.x_right - self.x_left
            return self.initial_amplitude * np.sin(np.pi * (coordinates - self.x_left) / span)
        return np.full(coordinates.shape, self.initial_amplitude, dtype=np.float64)

    def homogeneous_exact(self, x: Tensor, t: Tensor) -> Tensor:
        """Точная мода, когда оба слоя совпадают и профиль синусоидальный."""
        self._require_homogeneous_exact()
        diffusivity = self.conductivity_1 / self.volumetric_heat_capacity_1
        return self.initial_temperature(x) * torch.exp(-diffusivity * math.pi**2 * (t - self.t_min))

    def homogeneous_exact_numpy(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """То же поле для сеток NumPy. ``x`` и ``t`` складываются по правилам трансляции."""
        self._require_homogeneous_exact()
        diffusivity = self.conductivity_1 / self.volumetric_heat_capacity_1
        coordinates = np.asarray(x, dtype=np.float64)
        times = np.asarray(t, dtype=np.float64)
        profile = self.initial_numpy(coordinates)
        return profile * np.exp(-diffusivity * np.pi**2 * (times - self.t_min))

    def _require_homogeneous_exact(self) -> None:
        if not self.layers_are_identical or self.initial_profile != "sine":
            raise ValueError("the sine decay is exact only for identical layers and the sine profile")
        if self.temperature_left != 0.0 or self.temperature_right != 0.0:
            raise ValueError("the sine decay needs homogeneous Dirichlet values")
