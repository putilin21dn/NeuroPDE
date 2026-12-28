"""Текст отчёта 4.12. Все числа читаются из summary.json этого прогона."""

from __future__ import annotations

import json
from pathlib import Path

FIELD_LABELS = (
    ("relative_l2", "относительная L2"),
    ("rmse", "RMSE поля"),
    ("mae", "MAE поля"),
    ("max_abs", "максимум ошибки"),
    ("late_relative_l2", "поздняя L2"),
)
FLUX_LABELS = (
    ("flux_rmse_0_001", "поток [0, 0.001]"),
    ("flux_rmse_0_01", "поток [0, 0.01]"),
    ("flux_rmse_0_01_to_0_1", "поток [0.01, 0.1]"),
)
DIAGNOSTIC_JUMP_LABELS = (
    ("temperature_jump_max", "max |ΔT|"),
    ("temperature_jump_rmse", "RMSE ΔT"),
    ("flux_mismatch_max", "max |Δq|"),
    ("flux_mismatch_rmse", "RMSE Δq"),
)
UNIFORM_LABELS = (
    ("temperature_jump_max", "max |ΔT|"),
    ("temperature_jump_rmse", "RMSE ΔT"),
    ("flux_mismatch_max", "max |Δq|"),
    ("flux_mismatch_rmse", "RMSE Δq"),
    ("flux_mismatch_mean_abs", "среднее |Δq|"),
    ("flux_scale", "масштаб потока"),
)
WINDOW_LABELS = (
    ("very_early", "[0, 0.001]"),
    ("early", "[0, 0.01)"),
    ("late", "[0.02, 0.1]"),
)
WINDOW_METRIC_LABELS = (
    ("temperature_jump_max", "max |ΔT|"),
    ("temperature_jump_rmse", "RMSE ΔT"),
    ("flux_mismatch_max", "max |Δq|"),
    ("flux_mismatch_rmse", "RMSE Δq"),
    ("flux_mismatch_mean_abs", "среднее |Δq|"),
)
GRID_LABELS = (
    ("strong_form_rmse", "strong-form"),
    ("layer_1_rmse", "слой 1"),
    ("layer_2_rmse", "слой 2"),
    ("mae", "MAE"),
    ("max_abs", "максимум"),
)
ENERGY_LABELS = (
    ("global_raw", "глобальный raw"),
    ("layer_1_raw", "слой 1 raw"),
    ("layer_2_raw", "слой 2 raw"),
    ("interface_flux_integral", "∫(q1−q2)"),
    ("identity_gap", "identity gap"),
)
REGION_LABELS = (
    ("target", "цель [0.0001, 0.001) × |x−ξ| < 0.005"),
    ("control", "контроль [0.01, 0.02) × |x−ξ| < 0.005"),
)


def write_report(output_dir: Path) -> None:
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    samples = json.loads((output_dir / "samples.json").read_text(encoding="utf-8"))
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    text = _document(summary, samples, config)
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def _document(summary: dict, samples: dict, config: dict) -> str:
    lines = [
        "# Эксперимент 4.12. Устойчивость интерфейсного сопряжения",
        "",
        "Проверялось, сохраняются ли выводы E4.11 B и E4.11 D, если заново собрать базовую коллокацию. Архитектура, материалы, базовая функция потерь и коэффициенты дополнительных членов не менялись. FD-эталон в обучение не входил.",
        "",
        "## Постановка",
        "",
        "A — температурный член E4.11 B, λ_T при доле 0.5 и λ_q = 0. B — оба члена E4.11 D, доля 0.1. C — checkpoint E4.10 B без дообучения. A и B каждого seed стартуют с этих весов и не продолжают друг друга.",
        "",
        f"Seed 0 — уже выполненный прогон E4.11, его метрики перенесены из того отчёта. Новые прогоны — seed {samples['new_seeds'][0]} и seed {samples['new_seeds'][1]}. "
        "Внутренние точки базовой коллокации заново даёт `sample_transient_two_layer` с теми же размерами 4096/512/512/512 и равномерным временем. "
        f"Повтор seed 0 совпал с файлом E4.8: {samples['seed0_matches_e48']}.",
        "",
        "От seed зависят значения и порядок внутренних точек обоих слоёв. Сетки торцов, начального слоя и базового стыка — `linspace`, они у всех seed одинаковые. "
        "Локальные точки E4.10 и дополнительная интерфейсная сетка E4.11 заморожены: это тот же локальный член и та же дополнительная выборка, а не новая случайная схема. "
        f"Локальный файл совпал с `sample_local_band` seed 0: {samples['local_matches_seed0']}. Дополнительная сетка совпала с `sample_interface_times`: {samples['interface_matches_e411']}.",
        "",
        f"λ_T варианта A = {_sci(config['temperature']['lambda_temperature'])}, λ_q = {_sci(config['temperature']['lambda_flux'])}. "
        f"λ_T варианта B = {_sci(config['both']['lambda_temperature'])}, λ_q = {_sci(config['both']['lambda_flux'])}. "
        f"λ_local = {_sci(config['lambda_local'])}. Adam {config['adam_steps']} шагов с начальной скоростью {_sci(config['adam_lr'])}, LBFGS {config['lbfgs_steps']}, обрезка градиента {_sci(config['clip_norm'])}. "
        "Коэффициенты внутри seed не перенастраивались.",
        "",
        "Оптимизатор каждого прогона новый. Моменты Adam из E4.10 не загружаются: в checkpoint их нет, и обучающий шаг их не читает. "
        f"Проверка `adam_moments_loaded` для всех дообученных прогонов: {summary['adam_moments_loaded_all_false']}.",
        "",
        f"Стартовый fingerprint один и тот же у A, B и C: {summary['single_start_fingerprint']}. "
        f"Внутри seed точки A и B совпали: {summary['shared_points_within_seed']}. "
        f"Внутренние точки разных seed различаются: {summary['interior_differs_across_seeds']}. "
        f"Конечные веса A и B одного seed различаются: {summary['final_weights_differ_within_seed']}.",
        "",
        "Преимущество по среднему засчитывается, только если модуль разности средних больше большего из двух выборочных стандартных отклонений. Совпадение знака на всех seed само по себе этого порога не заменяет. Метрики разных сеток в одно число не складываются.",
        "",
        f"Среда прогона seed 1 и 2: {config['gpu']}, torch {config['torch']}, CUDA {config['cuda']}, TF32 выключен. Интерпретатор `{config['executable']}`.",
        "",
    ]
    lines.extend(_answer_section(summary))
    lines.extend(_pair_table("Поле, диагностическая сетка E4.8", summary, "field", FIELD_LABELS))
    lines.extend(_pair_table("Поток на той же полевой сетке", summary, "field", FLUX_LABELS))
    lines.extend(
        _pair_table(
            "Скачки на диагностической сетке поля",
            summary,
            "field",
            DIAGNOSTIC_JUMP_LABELS,
        )
    )
    lines.extend(_pair_table("Стык, равномерные 8001 узлов", summary, "uniform_interface", UNIFORM_LABELS))
    for key, label in WINDOW_LABELS:
        lines.extend(_pair_table(f"Стык 8001, окно {label}", summary, f"window:{key}", WINDOW_METRIC_LABELS))
    for grid in summary["grid_order"]:
        lines.extend(_pair_table(f"Strong-form, сетка {grid}", summary, f"grid:{grid}", GRID_LABELS))
    lines.extend(_region_section(summary))
    lines.extend(_window_count_section(summary))
    for interval in summary["energy_order"]:
        lines.extend(_pair_table(f"Энергия {interval}", summary, f"energy:{interval}", ENERGY_LABELS))
    lines.extend(_run_table(summary))
    lines.extend(
        [
            "",
            "## Ограничения",
            "",
            "Три seed, один checkpoint E4.10 B. Seed 0 не переобучался: это опубликованный E4.11. "
            "Дополнительная интерфейсная сетка от seed не зависит, поэтому проверка смотрит устойчивость дообучения к базовой коллокации, а не к новому рисунку интерфейсных точек. "
            "Локальный член остаётся выборкой E4.10. Официальная точка каждого прогона — минимум полной потери. Коэффициенты теплопроводности постоянные.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _answer_section(summary: dict) -> list[str]:
    answers = summary["answers"]
    lines = ["## Ответы", ""]
    for index, text in enumerate(answers, start=1):
        lines.append(f"{index}. {text}")
        lines.append("")
    return lines


def _pair_table(title: str, summary: dict, group: str, labels: tuple[tuple[str, str], ...]) -> list[str]:
    rows = summary["tables"][group]
    lines = [
        f"## {title}",
        "",
        "| Метрика | A по seed | среднее A | std A | min A | max A | B по seed | среднее B | std B | min B | max B | C | разрыв | показано |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for key, label in labels:
        row = rows[key]
        lines.append(
            "| "
            + " | ".join(
                (
                    label,
                    _seed_list(row["A"]),
                    _sci(row["A"]["mean"]),
                    _sci(row["A"]["std"]),
                    _sci(row["A"]["min"]),
                    _sci(row["A"]["max"]),
                    _seed_list(row["B"]),
                    _sci(row["B"]["mean"]),
                    _sci(row["B"]["std"]),
                    _sci(row["B"]["min"]),
                    _sci(row["B"]["max"]),
                    _sci(row["C"]),
                    _sci(row["comparison"]["gap"]),
                    _shown(row["comparison"]),
                )
            )
            + " |"
        )
    lines.append("")
    return lines


def _region_section(summary: dict) -> list[str]:
    lines = [
        "## Окна E4.9 на interface_refined",
        "",
        "Это отдельные ячейки той же сетки. Их RMSE не усредняется с глобальным strong-form.",
        "",
        "| Окно | величина | A по seed | среднее A | std A | B по seed | среднее B | std B | C |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for region, region_label in REGION_LABELS:
        for key, key_label in (("strong_form_rmse", "strong-form"), ("pooled_rmse", "pooled RMSE")):
            row = summary["tables"][f"region:{region}"][key]
            lines.append(
                f"| {region_label} | {key_label} | {_seed_list(row['A'])} | {_sci(row['A']['mean'])} | {_sci(row['A']['std'])} | "
                f"{_seed_list(row['B'])} | {_sci(row['B']['mean'])} | {_sci(row['B']['std'])} | {_sci(row['C'])} |"
            )
    lines.append("")
    return lines


def _window_count_section(summary: dict) -> list[str]:
    lines = [
        "### Счёт окон против C",
        "",
        "| Вариант | seed | хуже | лучше | сопоставимо |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant, letter in (("temperature", "A"), ("both", "B")):
        for row in summary["window_counts"][variant]:
            lines.append(
                f"| {letter} | {row['seed']} | {row['хуже']} | {row['лучше']} | {row['сопоставимо']} |"
            )
    lines.append("")
    return lines


def _run_table(summary: dict) -> list[str]:
    lines = [
        "## Прогоны",
        "",
        "| Вариант | seed | источник | лучший шаг | стадия | секунды | конечная потеря конечна |",
        "| --- | ---: | --- | ---: | --- | ---: | --- |",
    ]
    for row in summary["runs"]:
        seconds = "—" if row["train_seconds"] is None else f"{row['train_seconds']:.1f}"
        best = "—" if row["best_index"] is None else str(row["best_index"])
        stage = "—" if row["best_stage"] is None else str(row["best_stage"])
        lines.append(
            f"| {row['letter']} | {row['seed']} | {row['source']} | {best} | {stage} | {seconds} | {row['finite']} |"
        )
    choice = summary["checkpoint"]
    seed_text = "без дообучения" if choice["seed"] is None else f"seed {choice['seed']}"
    lines.extend(
        [
            "",
            f"Выбранный checkpoint: вариант `{choice['variant']}`, {seed_text}. Код причины: `{choice['reason']}`.",
            "",
        ]
    )
    return lines


def _seed_list(summary: dict) -> str:
    return ", ".join(_sci(value) for value in summary["values"])


def _shown(comparison: dict) -> str:
    if not bool(comparison["shown"]):
        return "нет"
    if comparison["lower"] == "left":
        return "A"
    if comparison["lower"] == "right":
        return "B"
    return "нет"


def _sci(value: object) -> str:
    return f"{float(value):.4e}"
