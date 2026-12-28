"""Сводка парных seed эксперимента 4.13.

Модуль не обучает сети и не читает поле конечных разностей. Правило
разброса средних — то же соглашение, что в E4.12: оно сравнивает модуль
разности средних с большим из двух выборочных стандартных отклонений и
не является формальным статистическим тестом.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import nn

from thermal_protection.losses.conservative import _evaluate_flux, material_for_layer
from thermal_protection.losses.interface_recovery import interface_mse
from thermal_protection.physics.multilayer import TwoLayerTransient

SPREAD_RULE = (
    "Преимущество среднего признаётся показанным, если модуль разности средних "
    "больше большего из двух выборочных стандартных отклонений. "
    "Это правило сравнения E4.12, а не формальный статистический тест."
)
PAIRED_INTERVAL_METHOD = (
    "Двусторонний интервал Стьюдента для среднего парных разностей "
    "d_s = metric_A − metric_D: mean ± t_{n−1, 1−α/2} · s / sqrt(n). "
    "s — выборочное стандартное отклонение с делителем n−1, α = 0.05. "
    "Критическое значение — scipy.stats.t.ppf(1 − α/2, n−1)."
)
OPTIMIZER_STATE_KEYS = frozenset({"optimizer", "optimizer_state_dict", "exp_avg", "exp_avg_sq"})


def student_t_mean_interval(values: Sequence[float], alpha: float = 0.05) -> dict[str, object]:
    """Интервал для среднего одной выборки парных разностей.

    При нулевом разбросе границы совпадают со средним: критическое значение
    всё равно считается, но стандартная ошибка равна нулю.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    numbers = [float(value) for value in values]
    if len(numbers) < 2:
        raise ValueError("a mean interval needs at least two paired differences")
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("paired differences must be finite")
    from scipy.stats import t

    count = len(numbers)
    mean = sum(numbers) / count
    variance = sum((value - mean) ** 2 for value in numbers) / (count - 1)
    std = math.sqrt(variance)
    standard_error = std / math.sqrt(count)
    degrees = count - 1
    critical = float(t.ppf(1.0 - alpha / 2.0, degrees))
    if not math.isfinite(critical) or critical <= 0.0:
        raise RuntimeError("Student t critical value is not finite and positive")
    half_width = critical * standard_error
    return {
        "method": PAIRED_INTERVAL_METHOD,
        "alpha": alpha,
        "n": count,
        "df": degrees,
        "t_critical": critical,
        "mean": mean,
        "std": std,
        "se": standard_error,
        "low": mean - half_width,
        "high": mean + half_width,
    }


def paired_summary(
    left: Sequence[float],
    right: Sequence[float],
    seeds: Sequence[int],
    *,
    better: str,
    alpha: float = 0.05,
) -> dict[str, object]:
    """d_s = metric_A − metric_D и сводка этих восьми разностей.

    ``lower`` — меньше ошибка лучше. ``closer_to_zero`` — для знакового
    residual ближе к нулю лучше, сама разность при этом остаётся знаковой.
    ``none`` не назначает победителя: величина не является ошибкой.
    """
    if better not in {"lower", "closer_to_zero", "none"}:
        raise ValueError("better rule must be lower, closer_to_zero, or none")
    if not (len(left) == len(right) == len(seeds)):
        raise ValueError("paired values and seeds must have the same length")
    labels = [int(seed) for seed in seeds]
    if len(set(labels)) != len(labels):
        raise ValueError("seed identifiers must be unique")
    metric_a = [float(value) for value in left]
    metric_d = [float(value) for value in right]
    if not all(math.isfinite(value) for value in (*metric_a, *metric_d)):
        raise ValueError("paired metrics must be finite")
    differences = [value_a - value_d for value_a, value_d in zip(metric_a, metric_d, strict=True)]
    interval = student_t_mean_interval(differences, alpha)
    if better == "lower":
        a_better = sum(value_a < value_d for value_a, value_d in zip(metric_a, metric_d, strict=True))
        d_better = sum(value_d < value_a for value_a, value_d in zip(metric_a, metric_d, strict=True))
        ties: int | None = len(metric_a) - a_better - d_better
    elif better == "closer_to_zero":
        a_better = sum(abs(value_a) < abs(value_d) for value_a, value_d in zip(metric_a, metric_d, strict=True))
        d_better = sum(abs(value_d) < abs(value_a) for value_a, value_d in zip(metric_a, metric_d, strict=True))
        ties = len(metric_a) - a_better - d_better
    else:
        a_better = None
        d_better = None
        ties = None
    return {
        "seeds": labels,
        "differences": differences,
        "mean": float(interval["mean"]),
        "std": float(interval["std"]),
        "median": float(statistics.median(differences)),
        "a_better": a_better,
        "d_better": d_better,
        "ties": ties,
        "better_rule": better,
        "interval": interval,
    }


def absolute_values(values: Sequence[float], seeds: Sequence[int]) -> dict[str, object]:
    """|residual| по seed, их среднее и выборочное стандартное отклонение.

    Среднее абсолютных значений не заменяется модулем знакового среднего.
    """
    from thermal_protection.evaluation.interface_robustness import summarize_values

    signed = [float(value) for value in values]
    labels = [int(seed) for seed in seeds]
    if len(signed) != len(labels):
        raise ValueError("absolute residual values and seeds must have the same length")
    if not all(math.isfinite(value) for value in signed):
        raise ValueError("residuals must be finite")
    magnitudes = [abs(value) for value in signed]
    summary = summarize_values(magnitudes, labels)
    return {
        "seeds": labels,
        "signed_values": signed,
        "absolute_values": magnitudes,
        "mean_absolute": float(summary["mean"]),
        "std_absolute": float(summary["std"]),
        "min_absolute": float(summary["min"]),
        "max_absolute": float(summary["max"]),
        "signed_mean": sum(signed) / len(signed),
    }


def choose_extended_baseline(
    temperature_coupling_shown: bool,
    flux_coupling_shown: bool,
    field_shown_for_d: bool,
    temperature_strong_ok: bool,
    flux_strong_ok: bool,
    energy_abs_winner: str | None,
) -> dict[str, object]:
    """Рабочая точка следующего этапа. Относительная L2 сама по себе её не выбирает.

    Температурное сопряжение и потоковое сопряжение — разные группы метрик.
    Если обе группы отделяются от разброса, выбор остаётся за контролем:
    преимущества смотрят в разные стороны. Ухудшение strong-form или
    отделённый от разброса рост |глобального residual| тоже возвращает контроль.
    """
    if energy_abs_winner not in {None, "A", "D"}:
        raise ValueError("energy winner must be A, D, or None")
    if temperature_coupling_shown and flux_coupling_shown:
        return {"variant": "control", "reason": "mixed_advantages"}
    if temperature_coupling_shown:
        if field_shown_for_d or not temperature_strong_ok or energy_abs_winner == "D":
            return {"variant": "control", "reason": "temperature_blocked"}
        return {"variant": "temperature", "reason": "temperature_coupling_separated"}
    if flux_coupling_shown:
        if not flux_strong_ok or energy_abs_winner == "A":
            return {"variant": "control", "reason": "flux_blocked"}
        return {"variant": "both", "reason": "flux_coupling_separated"}
    return {"variant": "control", "reason": "no_shown_advantage"}


def expected_best_checkpoint(totals: Sequence[float], opening: float, adam_epochs: int) -> dict[str, object]:
    """Первый строгий минимум истории. Ничья не сдвигает уже выбранный шаг.

    Индекс ``-1`` означает, что ни один шаг не стал строго меньше стартовой потери.
    Шаги с номером меньше ``adam_epochs`` относятся к Adam, остальные — к LBFGS.
    """
    numbers = [float(value) for value in totals]
    start = float(opening)
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    if not numbers:
        raise ValueError("training history is empty")
    if not all(math.isfinite(value) for value in numbers) or not math.isfinite(start):
        raise ValueError("checkpoint selection inputs must be finite")
    minimum = min(numbers)
    if minimum < start:
        index = numbers.index(minimum)
        stage = "adam" if index < adam_epochs else "lbfgs"
        best_total = minimum
    else:
        index = -1
        stage = "checkpoint"
        best_total = start
    return {"best_index": index, "best_stage": stage, "best_total": best_total}


def find_optimizer_state(payload: object, path: str = "") -> list[str]:
    """Пути ключей ``optimizer`` и буферов моментов. Имя флага ``adam_moments_loaded`` сюда не входит."""
    found: list[str] = []
    if isinstance(payload, dict):
        for key, item in payload.items():
            name = str(key)
            child = f"{path}.{name}" if path else name
            if name in OPTIMIZER_STATE_KEYS:
                found.append(child)
            found.extend(find_optimizer_state(item, child))
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            found.extend(find_optimizer_state(item, f"{path}[{index}]"))
    return found


def snapshot_adam(optimizer: torch.optim.Optimizer) -> dict[str, object]:
    """Состояние сразу после конструктора, до первого ``step``."""
    moment_keys = sorted({str(key) for slot in optimizer.state.values() for key in slot})
    return {
        "class_name": type(optimizer).__name__,
        "n_groups": len(optimizer.param_groups),
        "n_parameters": sum(len(group["params"]) for group in optimizer.param_groups),
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "betas": [float(value) for value in optimizer.defaults["betas"]],
        "state_slots": len(optimizer.state),
        "moment_keys": moment_keys,
    }


def interpret_historical_adam_flag(summary_all_false: bool, source_writes_constant_false: bool) -> dict[str, object]:
    """Разобрать двусмысленную строку README E4.12.

    В отчёте напечатан флаг ``adam_moments_loaded_all_false``. Значение True
    означает, что у каждого прогона поле ``adam_moments_loaded`` равно False.
    Если исходник записывает эту константу, поле не является чтением ``optimizer.state``.
    """
    return {
        "readme_value_means_every_stored_flag_is_false": bool(summary_all_false),
        "stored_flag_was_measured_from_optimizer_state": not source_writes_constant_false,
        "stored_flags_say_moments_were_not_loaded": bool(summary_all_false),
    }


def moments_were_loaded(snapshot: dict[str, object], load_calls: Sequence[str]) -> bool:
    """Моменты перенесены, если до шага state уже заполнен или вызван ``load_state_dict``."""
    return bool(load_calls) or int(snapshot["state_slots"]) != 0 or bool(snapshot["moment_keys"])


@contextmanager
def capture_new_adam() -> Iterator[dict[str, list]]:
    """Поймать каждый ``torch.optim.Adam``, который создаёт текущий вызов обучения.

    Снимок пишется в конструкторе. Поздний ``load_state_dict`` считается отдельно,
    поэтому моменты, накопленные собственными шагами, не выглядят как загруженные.
    """
    created: list[dict[str, object]] = []
    load_calls: list[str] = []
    original_adam = torch.optim.Adam
    original_load = torch.optim.Optimizer.load_state_dict

    def factory(*args, **kwargs):
        optimizer = original_adam(*args, **kwargs)
        created.append(snapshot_adam(optimizer))
        return optimizer

    def load_state_dict(self, state_dict, *args, **kwargs):
        load_calls.append(type(self).__name__)
        return original_load(self, state_dict, *args, **kwargs)

    torch.optim.Adam = factory
    torch.optim.Optimizer.load_state_dict = load_state_dict
    try:
        yield {"created": created, "load_state_dict_calls": load_calls}
    finally:
        torch.optim.Adam = original_adam
        torch.optim.Optimizer.load_state_dict = original_load


class _RisingTemperature(nn.Module):
    """T = x в общей координате. Наклон по x равен единице и не зависит от слоя."""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x + 0.0 * t


def shared_coordinate_flux_sign(problem: TwoLayerTransient) -> dict[str, object]:
    """q = k ∂T/∂x на одном и том же x. Положительный наклон даёт положительный поток в обоих слоях."""
    if problem.conductivity_1 <= 0.0 or problem.conductivity_2 <= 0.0:
        raise RuntimeError("теплопроводность должна быть положительной")
    layer = _RisingTemperature()
    x = torch.full((4, 1), float(problem.interface), requires_grad=True)
    t = torch.linspace(0.01, 0.04, 4).view(-1, 1)
    temperature, flux = interface_mse(layer, layer, x, t, problem)
    expected_gap = (float(problem.conductivity_1) - float(problem.conductivity_2)) ** 2
    if float(temperature.detach()) != 0.0:
        raise RuntimeError("одинаковая температура на общем x дала ненулевой скачок")
    if not math.isclose(float(flux.detach()), expected_gap, rel_tol=1e-5, abs_tol=1e-6):
        raise RuntimeError("скачок потока не равен (k1 − k2) ∂T/∂x при общем наклоне 1")
    t_quad = torch.tensor([[0.02, 0.08]], dtype=torch.float32)
    x_end = torch.full((1, 1), float(problem.interface))
    flux_1 = _evaluate_flux(layer, x_end, t_quad, material_for_layer(problem, 0))
    flux_2 = _evaluate_flux(layer, x_end, t_quad, material_for_layer(problem, 1))
    if float(flux_1.detach().min()) <= 0.0 or float(flux_2.detach().min()) <= 0.0:
        raise RuntimeError("положительный наклон общей координаты x дал неположительный поток")
    if not torch.allclose(flux_1.detach(), torch.full_like(flux_1, float(problem.conductivity_1))):
        raise RuntimeError("поток слоя 1 не равен k1 ∂T/∂x")
    if not torch.allclose(flux_2.detach(), torch.full_like(flux_2, float(problem.conductivity_2))):
        raise RuntimeError("поток слоя 2 не равен k2 ∂T/∂x")
    return {
        "convention": "q = k * dT/dx",
        "coordinate": "global x",
        "positive_slope_gives_positive_flux": True,
        "same_x_for_both_layers": True,
        "conductivity_1": float(problem.conductivity_1),
        "conductivity_2": float(problem.conductivity_2),
    }
