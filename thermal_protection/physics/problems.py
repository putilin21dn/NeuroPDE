"""Эталонные прямые задачи с известным точным решением.

Коэффициент теплопроводности в обеих задачах задан заранее.
Сеть не оценивает ``k(T)``: она только восстанавливает температуру.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.heat import flux_divergence, nonlinear_heat_residual


@dataclass(frozen=True)
class Domain:
    x_min: float = 0.0
    x_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0


class ConstantDiffusivityHeat:
    """Линейная задача ``T_t = a T_xx`` с модой ``sin(2πx)``.

    При ``a = 1`` и ``t ∈ [0, 1]`` решение ``exp(-4π² t) sin(2πx)``
    затухает за время порядка ``0.03`` и почти на всей области равно нулю.
    Поэтому здесь ``a = 1/(4π²)``: точное поле равно ``exp(-t) sin(2πx)``
    и на единичном интервале времени имеет порядок единицы.
    """

    name = "exp1_constant_k"
    summary = (
        "Прямая задача T_t = a T_xx, a = 1/(4π²), "
        "точное решение exp(-t) sin(2πx). Коэффициент не обучается."
    )

    def __init__(self, domain: Domain | None = None) -> None:
        self.domain = domain or Domain()
        self.diffusivity = 1.0 / (4.0 * math.pi**2)
        self.volumetric_heat_capacity = 1.0

    def exact(self, x: Tensor, t: Tensor) -> Tensor:
        return torch.exp(-t) * torch.sin(2.0 * math.pi * x)

    def initial(self, x: Tensor) -> Tensor:
        return torch.sin(2.0 * math.pi * x)

    def left(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def right(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def exact_numpy(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.exp(-t) * np.sin(2.0 * np.pi * x)

    def initial_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.sin(2.0 * np.pi * x)

    def left_numpy(self, t: np.ndarray) -> np.ndarray:
        return np.zeros_like(t, dtype=np.float64)

    def right_numpy(self, t: np.ndarray) -> np.ndarray:
        return np.zeros_like(t, dtype=np.float64)

    def residual(self, model: nn.Module, x: Tensor, t: Tensor) -> Tensor:
        temperature = model(x, t)
        temperature_t = partial(temperature, t)
        temperature_x = partial(temperature, x)
        temperature_xx = partial(temperature_x, x)
        return temperature_t - self.diffusivity * temperature_xx


class LinearConductivityHeat:
    """Manufactured solution с известным линейным законом ``k(T)``.

    Поле ``T = sin(πx) exp(-t)`` и закон ``k = k0 + β T`` фиксированы.
    Источник ``q`` выведен из уравнения так, чтобы это поле было точным.
    Обучаемых параметров у ``k`` нет.
    """

    name = "exp2_k_of_t"
    summary = (
        "Прямая задача с известным k(T) = 1 + 0.2 T. "
        "Точное поле sin(πx) exp(-t), источник выведен из уравнения. k не обучается."
    )

    def __init__(self, k0: float = 1.0, beta: float = 0.2, domain: Domain | None = None) -> None:
        if k0 <= 0.0:
            raise ValueError("k0 must be positive")
        if k0 - abs(beta) <= 0.0:
            raise ValueError("k(T) = k0 + β T must stay positive for |T| <= 1")
        self.domain = domain or Domain()
        self.k0 = float(k0)
        self.beta = float(beta)
        self.volumetric_heat_capacity = 1.0

    def exact(self, x: Tensor, t: Tensor) -> Tensor:
        return torch.sin(math.pi * x) * torch.exp(-t)

    def initial(self, x: Tensor) -> Tensor:
        return torch.sin(math.pi * x)

    def left(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def right(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def conductivity(self, temperature: Tensor) -> Tensor:
        return self.k0 + self.beta * temperature

    def source(self, x: Tensor, t: Tensor) -> Tensor:
        pi = math.pi
        sine_mode = torch.sin(pi * x) * torch.exp(-t)
        double_angle = torch.cos(2.0 * pi * x) * torch.exp(-2.0 * t)
        return (pi**2 * self.k0 - 1.0) * sine_mode - self.beta * pi**2 * double_angle

    def exact_numpy(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) * np.exp(-t)

    def initial_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x)

    def left_numpy(self, t: np.ndarray) -> np.ndarray:
        return np.zeros_like(t, dtype=np.float64)

    def right_numpy(self, t: np.ndarray) -> np.ndarray:
        return np.zeros_like(t, dtype=np.float64)

    def source_numpy(self, x: np.ndarray, t: np.ndarray | float) -> np.ndarray:
        sine_mode = np.sin(np.pi * x) * np.exp(-t)
        double_angle = np.cos(2.0 * np.pi * x) * np.exp(-2.0 * t)
        return (np.pi**2 * self.k0 - 1.0) * sine_mode - self.beta * np.pi**2 * double_angle

    def conductivity_numpy(self, temperature: np.ndarray) -> np.ndarray:
        return self.k0 + self.beta * temperature

    def residual(self, model: nn.Module, x: Tensor, t: Tensor) -> Tensor:
        temperature = model(x, t)
        temperature_t = partial(temperature, t)
        temperature_x = partial(temperature, x)
        conductivity = self.conductivity(temperature)
        divergence = flux_divergence(temperature, temperature_x, x, conductivity)
        return nonlinear_heat_residual(
            temperature_t,
            divergence,
            self.volumetric_heat_capacity,
            self.source(x, t),
        )
