"""Распределения времени для коллокации эксперимента 4.1.

Равномерный закон — тот же, что в эксперименте 4. Геометрический закон
``t = t_min + (t_final - t_min) u^p`` при ``p > 1`` сгущает точки около
``t_min``: функция распределения равна ``((t - t_min) / T)^{1/p}``.
Смешанный закон берёт фиксированные доли равномерных и геометрических точек,
а не случайное назначение каждой точки. Адаптивной выборки здесь нет:
набор точек не должен зависеть от уже обученной невязки.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


WINDOWS = (0.001, 0.005, 0.01, 0.02)


@dataclass(frozen=True)
class TimeSampling:
    """Закон для внутренних времён и для сеток торцов и стыка."""

    kind: str = "uniform"
    power: float = 1.0
    uniform_fraction: float = 0.5
    early_time_fraction: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in {"uniform", "geometric", "mixed"}:
            raise ValueError("time sampling kind must be uniform, geometric or mixed")
        if not math.isfinite(self.power) or self.power <= 0.0:
            raise ValueError("time sampling power must be positive and finite")
        if self.kind != "mixed":
            return
        if self.uniform_fraction < 0.0 or self.early_time_fraction < 0.0:
            raise ValueError("sampling fractions must be non-negative")
        if abs(self.uniform_fraction + self.early_time_fraction - 1.0) > 1e-8:
            raise ValueError("uniform_fraction and early_time_fraction must sum to 1")

    def as_dict(self) -> dict[str, float | str]:
        return {
            "kind": self.kind,
            "power": self.power,
            "uniform_fraction": self.uniform_fraction,
            "early_time_fraction": self.early_time_fraction,
        }


def sample_random_times(
    count: int,
    t_min: float,
    t_final: float,
    sampling: TimeSampling,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Случайные времена в ``[t_min, t_final)``.

    При ``power == 1`` геометрический закон совпадает с равномерным побитово:
    степень не применяется. Смешанный закон потребляет ровно ``count`` чисел
    генератора, как и равномерный, поэтому пространственная выборка при том
    же seed не сдвигается.
    """
    if count < 1:
        raise ValueError("time sample count must be positive")
    if sampling.kind == "uniform" or (sampling.kind == "geometric" and sampling.power == 1.0):
        return _uniform_time(count, t_min, t_final, generator, device, dtype)
    if sampling.kind == "geometric":
        return _power_time(count, t_min, t_final, sampling.power, generator, device, dtype)
    n_uniform = int(round(count * sampling.uniform_fraction))
    n_uniform = min(max(n_uniform, 0), count)
    n_early = count - n_uniform
    parts: list[Tensor] = []
    if n_uniform:
        parts.append(_uniform_time(n_uniform, t_min, t_final, generator, device, dtype))
    if n_early:
        parts.append(_power_time(n_early, t_min, t_final, sampling.power, generator, device, dtype))
    return torch.cat(parts, dim=0)


def time_grid(
    count: int,
    t_min: float,
    t_final: float,
    sampling: TimeSampling,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Монотонная сетка из ``count`` времён, включая оба конца.

    Квантили смешанного закона решают
    ``α τ + (1 - α) τ^{1/p} = q``. Концы принудительно равны границам
    отрезка, чтобы ``t = 0`` и ``t = t_final`` не уехали из-за округления.
    """
    if count < 2:
        raise ValueError("time grid needs at least two points")
    if sampling.kind == "uniform" or (sampling.kind == "geometric" and sampling.power == 1.0):
        return torch.linspace(t_min, t_final, count, device=device, dtype=dtype).view(-1, 1)
    probability = torch.linspace(0.0, 1.0, count, device=device, dtype=dtype)
    if sampling.kind == "geometric":
        tau = probability.pow(sampling.power)
    else:
        tau = mixture_quantile(probability, sampling.power, sampling.uniform_fraction)
    values = t_min + (t_final - t_min) * tau
    values = values.clone()
    values[0] = t_min
    values[-1] = t_final
    if int(torch.unique(values).numel()) != count:
        raise RuntimeError("time grid is not strictly unique")
    return values.view(-1, 1)


def mixture_quantile(probability: Tensor, power: float, uniform_fraction: float) -> Tensor:
    """Обратная функция распределения смеси равномерного и геометрического законов."""
    if not 0.0 <= uniform_fraction <= 1.0:
        raise ValueError("uniform_fraction must lie in [0, 1]")
    early_fraction = 1.0 - uniform_fraction
    shape = probability.shape
    flat = probability.reshape(-1).to(dtype=torch.float64)
    low = torch.zeros_like(flat)
    high = torch.ones_like(flat)
    for _ in range(60):
        mid = 0.5 * (low + high)
        cdf = uniform_fraction * mid + early_fraction * mid.pow(1.0 / power)
        move_upper = cdf > flat
        high = torch.where(move_upper, mid, high)
        low = torch.where(move_upper, low, mid)
    tau = 0.5 * (low + high)
    tau = torch.where(flat <= 0.0, torch.zeros_like(tau), tau)
    tau = torch.where(flat >= 1.0, torch.ones_like(tau), tau)
    return tau.reshape(shape).to(dtype=probability.dtype, device=probability.device)


def early_fractions(times: Tensor, t_min: float = 0.0, windows: tuple[float, ...] = WINDOWS) -> dict[str, float]:
    """Доля точек в ``[t_min, t_min + window]``."""
    values = times.detach().reshape(-1)
    if values.numel() == 0:
        raise ValueError("time sample is empty")
    total = float(values.numel())
    return {
        f"[0, {window:g}]": float(torch.sum(values <= (t_min + window)).item()) / total for window in windows
    }


def _uniform_time(
    count: int,
    t_min: float,
    t_final: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    values = t_min + (t_final - t_min) * draw
    return values.to(device=device, dtype=dtype)


def _power_time(
    count: int,
    t_min: float,
    t_final: float,
    power: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    draw = torch.rand(count, 1, generator=generator, dtype=torch.float32)
    values = t_min + (t_final - t_min) * draw.pow(power)
    return values.to(device=device, dtype=dtype)
