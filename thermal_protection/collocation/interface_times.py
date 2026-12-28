"""Времена дополнительного интерфейсного члена эксперимента 4.11.

Обе сети получают один и тот же тензор ``x = ξ``. Время строго положительное:
ранний логарифмический блок и поздний равномерный блок. Точка ``t = 0``
сюда не входит. Базовая коллокация E4.8 этим модулем не заменяется.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from thermal_protection.physics.multilayer import TwoLayerTransient

EARLY_T_MIN = 1e-5
EARLY_T_MAX = 1e-2
N_EARLY = 256
N_LATE = 256


@dataclass
class InterfaceSample:
    """Одна общая выборка ``(ξ, t)`` для обеих сетей."""

    x: Tensor
    t: Tensor
    n_early: int
    n_late: int
    t_early_min: float
    t_split: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "count": int(self.t.shape[0]),
            "n_early": int(self.n_early),
            "n_late": int(self.n_late),
            "t_early_min": float(self.t_early_min),
            "t_split": float(self.t_split),
        }


def sample_interface_times(
    problem: TwoLayerTransient,
    n_early: int = N_EARLY,
    n_late: int = N_LATE,
    t_early_min: float = EARLY_T_MIN,
    t_split: float = EARLY_T_MAX,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> InterfaceSample:
    """Детерминированная сетка. Повторный вызов даёт те же узлы.

    Ранний блок — ``logspace`` от ``t_early_min`` до ``t_split``, включая концы.
    Поздний — ``linspace`` от ``t_split`` до ``t_final`` без левого конца, чтобы
    точка разреза не дублировалась. ``t = 0`` не достигается: при жёстком
    условии ``T = sin(πx) + t N`` и нулевом начальном наклоне в ``ξ = 0.5``
    оба скачка на ``t = 0`` тождественно нулевые и не зависят от весов.
    """
    if n_early < 2 or n_late < 2:
        raise ValueError("early and late blocks need at least 2 points each")
    if not math.isfinite(t_early_min) or t_early_min <= 0.0:
        raise ValueError("t_early_min must be finite and positive")
    if not math.isfinite(t_split) or t_split <= t_early_min or t_split >= problem.t_final:
        raise ValueError("t_split must lie strictly between t_early_min and t_final")
    target = torch.device("cpu") if device is None else device
    early = np.logspace(math.log10(t_early_min), math.log10(t_split), n_early, dtype=np.float64)
    late = np.linspace(t_split, float(problem.t_final), n_late + 1, dtype=np.float64)[1:]
    if early[0] <= 0.0 or late[0] <= early[-1]:
        raise RuntimeError("interface time grid collapsed or overlapped")
    times = np.concatenate((early, late))
    if times.size != n_early + n_late or not np.all(np.diff(times) > 0.0):
        raise RuntimeError("interface times are not strictly increasing")
    t = torch.tensor(times, device=target, dtype=dtype).view(-1, 1)
    x = torch.full((times.size, 1), float(problem.interface), device=target, dtype=dtype, requires_grad=True)
    sample = InterfaceSample(
        x=x,
        t=t,
        n_early=n_early,
        n_late=n_late,
        t_early_min=float(t_early_min),
        t_split=float(t_split),
    )
    validate_interface_sample(sample, problem)
    return sample


def validate_interface_sample(sample: InterfaceSample, problem: TwoLayerTransient) -> None:
    """Стык ровно ``ξ``, время без нуля, оба блока на месте."""
    if sample.n_early < 2 or sample.n_late < 2:
        raise RuntimeError("interface sample blocks are too short")
    if sample.x.ndim != 2 or sample.t.ndim != 2 or sample.x.shape != sample.t.shape or sample.x.shape[1] != 1:
        raise RuntimeError("interface x and t must both have shape (N, 1)")
    if sample.x.shape[0] != sample.n_early + sample.n_late:
        raise RuntimeError("interface sample length does not match the two blocks")
    if sample.x.device != sample.t.device or sample.x.dtype != sample.t.dtype:
        raise RuntimeError("interface x and t disagree on device or dtype")
    if not sample.x.requires_grad:
        raise RuntimeError("interface x must require grad so the flux uses autograd")
    if not bool(torch.isfinite(sample.x.detach()).all()) or not bool(torch.isfinite(sample.t.detach()).all()):
        raise RuntimeError("interface sample is not finite")
    gap = float((sample.x.detach() - float(problem.interface)).abs().max())
    if gap != 0.0:
        raise RuntimeError(f"interface x is not exactly ξ, max gap {gap}")
    times = sample.t.detach().reshape(-1)
    if float(times.min()) <= 0.0:
        raise RuntimeError("interface sample includes t <= 0")
    if float(times.max()) > float(problem.t_final) + 1e-6:
        raise RuntimeError("interface sample extends past t_final")
    early = times[: sample.n_early]
    late = times[sample.n_early :]
    if float(early.min()) > sample.t_split or float(early.max()) > sample.t_split * (1.0 + 1e-5):
        raise RuntimeError("early interface block left its window")
    if float(late.min()) <= sample.t_split:
        raise RuntimeError("late interface block includes the split or earlier times")
    if float(late.max()) < float(problem.t_final) * (1.0 - 1e-5):
        raise RuntimeError("late interface block does not reach t_final")
    if not bool(torch.all(early <= sample.t_split * (1.0 + 1e-5))):
        raise RuntimeError("an early point sits past the split")


def interface_audit(sample: InterfaceSample, problem: TwoLayerTransient) -> dict[str, object]:
    """Числа для отчёта. Обучающий шаг здесь не делается."""
    validate_interface_sample(sample, problem)
    times = sample.t.detach().reshape(-1)
    early = times[: sample.n_early]
    late = times[sample.n_early :]
    return {
        "count": int(times.numel()),
        "n_early": int(sample.n_early),
        "n_late": int(sample.n_late),
        "x_equals_interface": True,
        "x_max_abs_gap": 0.0,
        "same_coordinate_for_both_networks": True,
        "x_requires_grad": True,
        "includes_t0": False,
        "min_t": float(times.min()),
        "max_t": float(times.max()),
        "early_min": float(early.min()),
        "early_max": float(early.max()),
        "late_min": float(late.min()),
        "late_max": float(late.max()),
        "strictly_increasing": bool(torch.all(times[1:] > times[:-1])),
        "t_early_min": float(sample.t_early_min),
        "t_split": float(sample.t_split),
    }


def save_interface_sample(sample: InterfaceSample, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "x": sample.x.detach().cpu(),
            "t": sample.t.detach().cpu(),
            "n_early": int(sample.n_early),
            "n_late": int(sample.n_late),
            "t_early_min": float(sample.t_early_min),
            "t_split": float(sample.t_split),
        },
        path,
    )


def load_interface_sample(path: Path, device: torch.device, problem: TwoLayerTransient) -> InterfaceSample:
    data = torch.load(path, map_location="cpu", weights_only=False)
    sample = InterfaceSample(
        x=data["x"].to(device=device).requires_grad_(True),
        t=data["t"].to(device=device),
        n_early=int(data["n_early"]),
        n_late=int(data["n_late"]),
        t_early_min=float(data["t_early_min"]),
        t_split=float(data["t_split"]),
    )
    validate_interface_sample(sample, problem)
    return sample
