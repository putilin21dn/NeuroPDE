"""Сводка нескольких seed эксперимента 4.12.

Числа сюда уже посчитаны одинаковыми функциями. Модуль не обучает сети,
не читает поле конечных разностей и не усредняет метрики с разных сеток.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

STRONG_TOLERANCE = 1.05
STABILITY_RATIO = 1.25


def summarize_values(values: Sequence[float], seeds: Sequence[int]) -> dict[str, object]:
    """Среднее, выборочное стандартное отклонение, минимум и максимум.

    Отклонение считается с делителем ``n - 1``. Одно число seed не
    заменяется фиктивным нулевым разбросом: для контроля вызывающий код
    хранит скаляр отдельно.
    """
    if len(values) != len(seeds):
        raise ValueError("values and seeds must have the same length")
    if len(values) < 2:
        raise ValueError("a seed summary needs at least two values")
    if len(set(int(seed) for seed in seeds)) != len(seeds):
        raise ValueError("seed identifiers must be unique")
    numbers = [float(value) for value in values]
    labels = [int(seed) for seed in seeds]
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("seed values must be finite")
    mean = sum(numbers) / len(numbers)
    variance = sum((value - mean) ** 2 for value in numbers) / (len(numbers) - 1)
    return {
        "n": len(numbers),
        "seeds": labels,
        "values": numbers,
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(numbers),
        "max": max(numbers),
    }


def compare_means(left: dict[str, object], right: dict[str, object]) -> dict[str, object]:
    """Преимущество по среднему засчитывается, только если разрыв больше разброса.

    Разброс — большее из двух выборочных стандартных отклонений. Функция
    называет сторону с меньшим средним. Для метрик-ошибок эта сторона лучше.
    Для знакового residual меньшее среднее не означает лучшую консервативность:
    такой вывод делает вызывающий код. Совпадение знака на каждом seed
    записывается отдельно и само по себе разрыв не доказывает.
    """
    _require_aligned(left, right)
    left_values = [float(value) for value in left["values"]]
    right_values = [float(value) for value in right["values"]]
    gap = abs(float(left["mean"]) - float(right["mean"]))
    spread = max(float(left["std"]), float(right["std"]))
    if float(left["mean"]) < float(right["mean"]):
        lower = "left"
    elif float(right["mean"]) < float(left["mean"]):
        lower = "right"
    else:
        lower = "tie"
    return {
        "gap": gap,
        "spread": spread,
        "lower": lower,
        "shown": lower != "tie" and gap > spread,
        "left_lower_count": sum(left_value < right_value for left_value, right_value in zip(left_values, right_values, strict=True)),
        "right_lower_count": sum(right_value < left_value for left_value, right_value in zip(left_values, right_values, strict=True)),
        "n": len(left_values),
    }


def shift_from_control(summary: dict[str, object], control: float) -> dict[str, object]:
    """Сдвиг среднего относительно одного контрольного checkpoint.

    Контроль не имеет seed-разброса. Сдвиг показан, если он больше
    стандартного отклонения этого варианта. ``max_ratio`` — худший seed,
    делённый на контроль; для ошибки больше единицы значит хуже контроля.
    """
    if not math.isfinite(control):
        raise ValueError("control value must be finite")
    if control == 0.0:
        raise ValueError("control scale must be non-zero")
    gap = abs(float(summary["mean"]) - control)
    return {
        "gap": gap,
        "shown": gap > float(summary["std"]),
        "mean_ratio": float(summary["mean"]) / control,
        "max_ratio": float(summary["max"]) / control,
        "min_ratio": float(summary["min"]) / control,
        "all_above": float(summary["min"]) > control,
        "all_below": float(summary["max"]) < control,
    }


def require_single_grid(grid_names: Sequence[str]) -> str:
    """Запрещает сводить в одно число метрики с разных диагностических сеток."""
    if not grid_names:
        raise ValueError("grid list is empty")
    names = {str(name) for name in grid_names}
    if len(names) != 1:
        raise ValueError("metrics from different diagnostic grids cannot be pooled")
    return next(iter(names))


def tighter_variant(comparisons: Sequence[dict[str, object]]) -> dict[str, object]:
    """Кто уже по разбросу. Разница std меньше чем в ``STABILITY_RATIO`` раз не засчитывается."""
    if not comparisons:
        raise ValueError("stability comparison needs at least one metric")
    counts = {"left": 0, "right": 0, "comparable": 0}
    for row in comparisons:
        left_std = float(row["left_std"])
        right_std = float(row["right_std"])
        if not math.isfinite(left_std) or not math.isfinite(right_std) or left_std < 0.0 or right_std < 0.0:
            raise ValueError("standard deviations must be finite and non-negative")
        if left_std == right_std:
            counts["comparable"] += 1
            continue
        smaller = min(left_std, right_std)
        larger = max(left_std, right_std)
        if smaller == 0.0 or larger / smaller >= STABILITY_RATIO:
            counts["left" if left_std < right_std else "right"] += 1
        else:
            counts["comparable"] += 1
    if counts["left"] > counts["right"]:
        winner = "left"
    elif counts["right"] > counts["left"]:
        winner = "right"
    else:
        winner = "comparable"
    return {"winner": winner, "counts": counts, "n_metrics": len(comparisons)}


def representative_seed(summary: dict[str, object]) -> int:
    """Seed, ближайший к среднему. При равенстве расстояний берётся меньший seed.

    Это представительная точка выборки, а не seed с лучшей ошибкой.
    """
    values = [float(value) for value in summary["values"]]
    seeds = [int(seed) for seed in summary["seeds"]]
    mean = float(summary["mean"])
    index = min(range(len(values)), key=lambda item: (abs(values[item] - mean), seeds[item]))
    return seeds[index]


def strong_form_status(summary: dict[str, object], control: float) -> dict[str, object]:
    """Отдельный вердикт одной сетки. Допуск 5% — тот же, что в E4.11, и он не смешивает сетки."""
    shift = shift_from_control(summary, control)
    worsened = bool(float(summary["mean"]) > control and shift["shown"])
    return {
        **shift,
        "within_tolerance": float(summary["max"]) <= control * STRONG_TOLERANCE,
        "worsened": worsened,
    }


def choose_checkpoint(
    temperature_advantages_shown: bool,
    both_flux_advantages_shown: bool,
    temperature_l2: dict[str, object],
    both_flux: dict[str, object],
    temperature_strong_800: dict[str, object],
) -> dict[str, object]:
    """Рабочая точка следующего этапа.

    Температурный вариант выбирается, если его преимущества по полю и
    температурному скачку показаны и ни один seed не выходит за допуск 5%
    strong-form на сетке 800×4001. Иначе при показанном потоковом
    преимуществе берётся совместный вариант. Иначе остаётся контроль.
    """
    if temperature_advantages_shown and bool(temperature_strong_800["within_tolerance"]):
        return {
            "variant": "temperature",
            "seed": representative_seed(temperature_l2),
            "reason": "temperature_advantage_within_strong_form_tolerance",
        }
    if temperature_advantages_shown:
        return {
            "variant": "temperature",
            "seed": representative_seed(temperature_l2),
            "reason": "temperature_advantage_with_strong_form_conflict",
        }
    if both_flux_advantages_shown:
        return {
            "variant": "both",
            "seed": representative_seed(both_flux),
            "reason": "flux_advantage",
        }
    return {"variant": "control", "seed": None, "reason": "no_shown_advantage"}


def nonlinear_conductivity_ready(
    temperature_advantages_shown: bool,
    strong_form_ok: bool,
    diagnostic_jump_mean: float,
    e48_diagnostic_jump: float,
) -> dict[str, object]:
    """Линейный стык закрыт относительно E4.8 и устойчив — только тогда есть повод менять k(T).

    Сам по себе устойчивый прогон с постоянными k не измеряет k(T). Флаг
    становится истинным лишь если температурное преимущество показано,
    strong-form не вышел за допуск и средний максимум скачка уже не хуже E4.8
    на той же диагностической сетке.
    """
    if not math.isfinite(diagnostic_jump_mean) or not math.isfinite(e48_diagnostic_jump) or e48_diagnostic_jump <= 0.0:
        raise ValueError("jump scales must be finite and positive")
    closed = diagnostic_jump_mean <= e48_diagnostic_jump
    ready = bool(temperature_advantages_shown and strong_form_ok and closed)
    return {
        "ready": ready,
        "temperature_advantage_shown": temperature_advantages_shown,
        "strong_form_ok": strong_form_ok,
        "jump_closed_versus_e48": closed,
        "diagnostic_jump_mean": diagnostic_jump_mean,
        "e48_diagnostic_jump": e48_diagnostic_jump,
    }


def verdict_counts(rows: Sequence[dict[str, object]]) -> dict[str, int]:
    """Счёт окон E4.9. RMSE разных окон здесь не усредняется."""
    counts = {"хуже": 0, "лучше": 0, "сопоставимо": 0}
    for row in rows:
        verdict = str(row["verdict"])
        if verdict not in counts:
            raise ValueError(f"unknown window verdict {verdict}")
        counts[verdict] += 1
    if sum(counts.values()) != len(rows):
        raise RuntimeError("window verdict counts do not match the table")
    return counts


def _require_aligned(left: dict[str, object], right: dict[str, object]) -> None:
    if list(left["seeds"]) != list(right["seeds"]):
        raise ValueError("seed summaries are not aligned")
    if int(left["n"]) != int(right["n"]):
        raise ValueError("seed summaries have different lengths")
