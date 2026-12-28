"""Сводка эксперимента 4.1. Числа читаются из сохранённых прогонов."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.time_sampling import TimeSampling
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.experiments.exp4_1_selection import (
    GUIDE_FLUX_MISMATCH,
    GUIDE_INITIAL_FLUX_REDUCTION,
    GUIDE_LATE_MAX_FACTOR,
    GUIDE_RELATIVE_L2,
    GUIDE_RESIDUAL_MAX_FACTOR,
    GUIDE_TEMPERATURE_JUMP,
    PUBLISHED_FLUX_MISMATCH_OVER_SCALE,
    SCORE_KEYS,
    composite_score,
    success_flags,
)
from thermal_protection.experiments.exp4_two_layer_transient import N_BOUNDARY, N_INITIAL, N_INTERFACE, N_INTERIOR, SEED, _json_ready
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.visualization.exp4_1 import (
    save_early_curves,
    save_initial_flux_bars,
    save_interface_overlay,
    save_loss_component_bars,
    save_metric_bars,
    save_residual_early,
    save_sampling_histogram,
    save_temperature_profiles,
)

FULL_NAMES = (
    "uniform",
    "geometric",
    "mixed",
    "initial_flux",
    "equal_weights",
    "flux_priority",
    "physics_priority",
)
CSV_FIELDS = (
    "name",
    "experiment_id",
    "phase",
    "sampling",
    "power",
    "lambda_initial_flux",
    "weight_mode",
    "relative_l2",
    "relative_l2_uncentered",
    "rmse",
    "mae",
    "max_abs",
    "initial_mae",
    "initial_rmse",
    "initial_max",
    "initial_flux_error",
    "flux_1_at_0",
    "flux_2_at_0",
    "flux_mismatch_max",
    "flux_mismatch_rmse",
    "flux_mismatch_over_scale",
    "temperature_jump_max",
    "temperature_jump_rmse",
    "residual_1_rmse",
    "residual_2_rmse",
    "mean_residual_rmse",
    "early_flux_rmse",
    "early_relative_l2",
    "late_relative_l2",
    "train_seconds",
    "score",
)


def write_comparison(output_dir: Path, exp4_dir: Path) -> None:
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = output_dir / "baseline" / "analysis.json"
    if not baseline_path.is_file():
        print("сводка пропущена: нет baseline/analysis.json", flush=True)
        return
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    published = json.loads((exp4_dir / "metrics.json").read_text(encoding="utf-8"))
    full_runs = [_read_json(output_dir / name / "metrics.json") for name in FULL_NAMES]
    full_runs = [item for item in full_runs if item is not None]
    screen = _screen_rows(output_dir / "screen")
    selection = _read_json(output_dir / "screen" / "selection.json")
    reference = {key: float(baseline["score_inputs"][key]) for key in SCORE_KEYS}
    ranked = []
    for item in full_runs:
        metrics = {key: float(item["score_inputs"][key]) for key in SCORE_KEYS}
        ranked.append(
            {
                "metrics": item,
                "score": composite_score(metrics, reference),
                "flags": success_flags(item["score_inputs"], baseline["score_inputs"]),
            }
        )
    rows = [_baseline_csv_row(baseline, published)] + [_run_csv_row(item["metrics"], item["score"]) for item in ranked]
    _write_csv(comparison_dir / "summary.csv", rows)
    payload = {
        "baseline": baseline,
        "full": ranked,
        "screen": screen,
        "selection": selection,
        "published_flux_mismatch_over_scale": PUBLISHED_FLUX_MISMATCH_OVER_SCALE,
        "guides": {
            "relative_l2": GUIDE_RELATIVE_L2,
            "flux_mismatch_over_scale": GUIDE_FLUX_MISMATCH,
            "temperature_jump": GUIDE_TEMPERATURE_JUMP,
            "initial_flux_reduction": GUIDE_INITIAL_FLUX_REDUCTION,
            "residual_max_factor": GUIDE_RESIDUAL_MAX_FACTOR,
            "late_max_factor": GUIDE_LATE_MAX_FACTOR,
        },
    }
    (comparison_dir / "summary.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    _write_plots(comparison_dir, output_dir, baseline, ranked, selection, published)
    readme = _readme(baseline, published, ranked, screen, selection)
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"сводка: {output_dir / 'README.md'}", flush=True)


def _write_plots(
    comparison_dir: Path,
    output_dir: Path,
    baseline: dict,
    ranked: list[dict],
    selection: dict | None,
    published: dict,
) -> None:
    power = float(selection["geometric_power"]) if selection else 2.0
    problem = TwoLayerTransient()
    samples = {
        "uniform": _interior_times(problem, TimeSampling("uniform")),
        f"geometric p={power:g}": _interior_times(problem, TimeSampling("geometric", power=power)),
        f"mixed p={power:g}": _interior_times(
            problem,
            TimeSampling("mixed", power=power, uniform_fraction=0.5, early_time_fraction=0.5),
        ),
    }
    save_sampling_histogram(comparison_dir / "sampling_comparison.png", samples, problem.t_final)
    bar_rows = [_baseline_bar(baseline)] + [_run_bar(item) for item in ranked]
    save_initial_flux_bars(comparison_dir / "initial_flux_comparison.png", bar_rows)
    save_metric_bars(comparison_dir / "metrics_comparison.png", bar_rows)
    loss_rows = [_baseline_loss(published)] + [_run_loss(item) for item in ranked]
    save_loss_component_bars(comparison_dir / "loss_components.png", [row for row in loss_rows if row is not None])
    curve_rows = [_baseline_curves(output_dir)] + [_run_curves(output_dir, item) for item in ranked]
    curve_rows = [row for row in curve_rows if row is not None]
    if curve_rows:
        save_early_curves(
            comparison_dir / "early_time_error.png",
            curve_rows,
            "rmse_t",
            "RMSE по x",
            "Ошибка температуры при t ≤ 0.02",
        )
        save_residual_early(comparison_dir / "residual_early_time.png", curve_rows)
        best_names = {"E4"}
        best_names.update(str(item["metrics"]["experiment_id"]) for item in sorted(ranked, key=lambda item: float(item["score"]))[:3])
        overlay = [row for row in curve_rows if str(row["name"]) in best_names]
        save_interface_overlay(
            comparison_dir / "interface_flux_all.png",
            [_flux_series(row) for row in overlay],
            kind="flux",
        )
        save_interface_overlay(
            comparison_dir / "interface_temperature_all.png",
            [_temperature_series(row) for row in overlay],
            kind="temperature",
        )
    profiles = _profiles(output_dir, baseline, ranked)
    if profiles:
        save_temperature_profiles(comparison_dir / "temperature_profiles.png", profiles, problem.interface)


def _readme(
    baseline: dict,
    published: dict,
    ranked: list[dict],
    screen: list[dict],
    selection: dict | None,
) -> str:
    score = baseline["score_inputs"]
    rise = baseline["flux_rise"]
    lines = [
        "# Эксперимент 4.1. Начальный слой двухслойной PINN",
        "",
        "Постановка, коэффициенты, начальное поле и сетка конечных разностей те же, что в эксперименте 4. "
        "Каталог эксперимента 4 не перезаписывался. Относительная \\(L_2\\) — "
        "\\(\\|e\\| / \\|y - \\mathrm{mean}(y)\\|\\).",
        "",
        f"Проверка checkpoint на той же сетке дала относительную \\(L_2\\) {sci(score['relative_l2'])}. "
        f"Опубликованное значение {sci(published['metrics_best']['field']['relative_l2'])}, "
        f"абсолютный разрыв {sci(baseline['relative_l2_gap'])}.",
        "",
        "## Что было не так в эксперименте 4",
        "",
        "Полевая относительная \\(L_2\\) опубликованного прогона равна "
        f"{sci(published['metrics_best']['field']['relative_l2'])}. "
        f"Максимальное рассогласование потоков, отнесённое к масштабу, равно {sci(PUBLISHED_FLUX_MISMATCH_OVER_SCALE)}. "
        "Этот ориентир \\(10^{-2}\\) не был выполнен.",
        "",
        f"Повторная оценка checkpoint: \\(q_1(\\xi, 0) = {sci(score['flux_1_at_0'])}\\), "
        f"\\(q_2(\\xi, 0) = {sci(score['flux_2_at_0'])}\\), "
        f"поток FD в тот же момент {sci(score['flux_fd_at_0'])}. "
        f"Ошибка начального потока {sci(score['initial_flux_error'])}. "
        "Производная \\(\\sin(\\pi x)\\) на стыке равна нулю, поэтому цель для обоих потоков — нуль. "
        "Потеря стыка сравнивает сети между собой и не закрепляет эту цель.",
        "",
        _flux_rise_paragraph(rise),
        "",
        f"На плотной диагностической сетке RMSE потоков обеих сетей против FD при \\(t \\in [0, 0.01]\\) "
        f"равен {sci(score['early_flux_rmse'])}. "
        f"Относительная \\(L_2\\) температуры на этом же окне — {sci(score['early_relative_l2'])}, "
        f"при \\(t \\in [0.02, 0.1]\\) — {sci(score['late_relative_l2'])}. "
        "Хорошие числа после \\(t = 0.01\\) не отменяют ошибку начального слоя.",
        "",
        "## Гипотезы",
        "",
        "Проверялись три рычага, по одному и вместе. Сгущение точек около \\(t = 0\\) должно лучше увидеть быстрый рост потока. "
        "Отдельная потеря начального потока должна тянуть обе производные к производной заданного синуса, а не только друг к другу. "
        "Смена весов уравнений и стыкового потока должна показать, не был ли нижний вес \\(0.01\\) слишком мал. "
        "Адаптивная перестройка точек по текущей невязке не делалась: сравниваемые наборы должны быть фиксированы до обучения. "
        "Временная декомпозиция не вводилась до этих проверок.",
        "",
        "Короткий отбор: "
        + (
            f"{int(selection['screen_adam_epochs'])} шагов Adam и {int(selection['screen_lbfgs_steps'])} внешних шагов LBFGS."
            if selection
            else "не выполнен."
        ),
        "Полные прогоны, если они есть ниже: 6000 шагов Adam и 40 внешних шагов LBFGS, seed 0, "
        f"{N_INTERIOR} внутренних точек на слой, {N_BOUNDARY} на каждом торце, {N_INITIAL} начальных, {N_INTERFACE} на стыке. "
        "Архитектура, оптимизатор и сетка FD совпадают с экспериментом 4.",
        "",
        "Числовые веса режима baseline взяты из эксперимента 4 и не пересчитываются на новой выборке. "
        "Иначе смена точек меняла бы и веса. Правило \\(1/L_i\\) всё равно записывается в `weight_report`.",
        "",
        "Счёт отбора — сумма шести отношений к опорному прогону: ранний поток, начальный поток, поле, средняя невязка, "
        "позднее поле, рассогласование потока на всей сетке. Меньше — лучше. Пороги отсечения: поле и невязка не хуже "
        "опоры больше чем в 2 раза, позднее поле и полное рассогласование потока — не больше чем в 1.5 раза. "
        "Эти правила заданы в `exp4_1_selection.py` до просмотра полных прогонов.",
        "",
        "## Стратегии выборки",
        "",
        "Внутреннее время при геометрическом законе есть \\(t = t_{final} u^p\\), \\(u \\sim U(0, 1)\\). "
        "При \\(p = 1\\) это равномерная выборка. Смешанный закон берёт половину точек из равномерного закона и половину из геометрического; "
        "доли фиксированы, а не назначаются каждой точке заново. Сетки торцов и стыка — квантили того же закона, с концами \\(t = 0\\) и \\(t = 0.1\\). "
        "Пространственные точки при одном seed не зависят от закона времени.",
        "",
        _selection_paragraph(selection, screen),
        "",
        "## Начальный поток",
        "",
        "Компонента \\(\\mathrm{MSE}(k_1 T_{1,x}(\\xi, 0) - q_1^*) + \\mathrm{MSE}(k_2 T_{2,x}(\\xi, 0) - q_2^*)\\). "
        "\\(q^*\\) считается из \\(\\partial_x \\sin(\\pi x)\\) в точке стыка, не из ответа сети. В этой задаче обе цели равны нулю. "
        "Это не повтор потери стыка: при одинаковом ненулевом потоке разность \\(q_1 - q_2\\) равна нулю, а начальная компонента — нет.",
        "",
        _flux_weight_paragraph(selection),
        "",
        "## Веса",
        "",
        "Между полными прогонами с начальным потоком меняются только три веса: уравнения двух слоёв и стык потока. "
        "Граница, начальная температура и стык температуры остаются числами эксперимента 4: "
        "0.230, 0.210 и 0.171. `log_sigma` и `DynamicLossWeights` не используются.",
        "",
        "- baseline: уравнения и стык потока по 0.01;",
        "- equal: эти три веса равны 1;",
        "- flux priority: уравнения по 0.1, стык потока 1;",
        "- physics priority: уравнения по 1, стык потока 0.1.",
        "",
        "На каждом шаге журнала пишутся сырые компоненты, веса и взвешенные вклады. "
        "Нормы градиента по компонентам считаются отдельным проходом на шагах журнала и на лучшем checkpoint; "
        "этот проход не пишет обновление оптимизатора.",
        "",
        "## Какие прогоны выполнены",
        "",
        _executed_paragraph(ranked, screen, selection),
        "",
        "## Сравнение метрик",
        "",
        "Ориентиры, которые не сдвигались после прогонов: относительная \\(L_2\\) ниже \\(10^{-2}\\), "
        "максимальное относительное рассогласование потока ниже \\(10^{-2}\\), скачок температуры ниже \\(10^{-2}\\) "
        "при амплитуде 1, ошибка начального потока меньше базовой хотя бы вдвое, RMSE невязки не хуже базовой больше чем вдвое, "
        "поздняя относительная \\(L_2\\) не хуже базовой больше чем в 1.5 раза.",
        "",
        _metric_table(baseline, ranked),
        "",
        _guide_paragraph(ranked),
        "",
        "## Окно \\(t \\in [0, 0.01]\\)",
        "",
        _early_paragraph(baseline, ranked),
        "",
        _range_table(baseline, ranked),
        "",
        "## Потоки на стыке",
        "",
        _interface_paragraph(baseline, ranked),
        "",
        "## Позднее время",
        "",
        _late_paragraph(baseline, ranked),
        "",
        "## Лучший вариант",
        "",
        _winner_paragraph(baseline, ranked),
        "",
        "## Ограничения",
        "",
        "Адаптивная выборка по невязке не реализована. Временная декомпозиция на \\([0, 0.01]\\) и \\([0.01, 0.1]\\) не запускалась. "
        "Полное обучение каждого варианта выполнено один раз, seed один. Короткий отбор использует меньше шагов, чем полные прогоны; "
        "поэтому выбор \\(p\\) и веса начального потока — не тот же бюджет, что таблица E4.1-A…G. "
        "Эталон по-прежнему неявный Эйлер первого порядка по времени. Замкнутого ряда для \\(k_1 \\ne k_2\\) нет. "
        "Контактного сопротивления, излучения, пиролиза и обучения \\(k(T)\\) нет.",
        "",
        "Графики сравнения лежат в `comparison/`. У каждого полного прогона есть `metrics.json`, `config.json`, "
        "`history.npz`, `checkpoint.pt`, `comparison.npz` и `diagnostics.npz`.",
        "",
    ]
    return "\n".join(lines)


def _flux_rise_paragraph(rise: dict) -> str:
    levels = rise["first_time_abs_flux_reaches"]
    samples = ", ".join(f"t={sci(item['time'])}: q={sci(item['flux'])}" for item in rise["samples"])
    reached = ", ".join(f"|q|={name} при t={sci(value)}" for name, value in levels.items() if value is not None)
    return (
        f"Поток FD в момент 0 равен {sci(rise['flux_at_0'])}, максимум модуля {sci(rise['max_abs'])}. "
        f"Первая разность \\((q_1 - q_0)/\\Delta t\\) равна {sci(rise['initial_backward_difference'])} "
        f"при \\(\\Delta t = {sci(rise['dt'])}\\). Первые достижения: {reached}. "
        f"Отсчёты FD: {samples}."
    )


def _selection_paragraph(selection: dict | None, screen: list[dict]) -> str:
    del screen
    if selection is None:
        return "Короткий отбор ещё не записан."
    tables = "\n\n".join(
        (
            "Степени геометрического закона.",
            _choice_table(selection["geometric_table"]),
            "Сравнение законов.",
            _choice_table(selection["sampling_table"]),
            "Веса начального потока.",
            _choice_table(selection["flux_table"]),
        )
    )
    return (
        f"Короткий отбор выбрал геометрическую степень \\(p = {float(selection['geometric_power']):g}\\), "
        f"закон `{selection['sampling_kind']}` и вес начального потока {float(selection['lambda_initial_flux']):g}. "
        f"Запасной выбор без порогов: степень — {'да' if selection['power_used_fallback_without_gates'] else 'нет'}, "
        f"закон — {'да' if selection['sampling_used_fallback_without_gates'] else 'нет'}, "
        f"вес потока — {'да' if selection['flux_used_fallback_without_gates'] else 'нет'}. "
        f"Короткий прогон без начального потока лучше выбранного положительного веса: "
        f"{'да' if selection['short_run_prefers_zero_flux_weight'] else 'нет'}.\n\n{tables}"
    )


def _choice_table(rows: list[dict]) -> str:
    return _simple_table(
        ("Прогон", "счёт", "пороги", "отн. L2", "нач. поток", "ранний поток"),
        [
            (
                row["name"],
                sci(row["score"]),
                "да" if row["passes_gates"] else "нет",
                sci(row["relative_l2"]),
                sci(row["initial_flux_error"]),
                sci(row["early_flux_rmse"]),
            )
            for row in rows
        ],
    )


def _flux_weight_paragraph(selection: dict | None) -> str:
    if selection is None:
        return "Вес начального потока по короткому отбору ещё не выбран."
    return (
        f"В полные прогоны D–G передан вес {float(selection['lambda_initial_flux']):g}, "
        "выбранный среди 0.1, 1 и 10 по тому же счёту, а не по одной только начальной производной. "
        "Прогоны A–C этого члена не содержат."
    )


def _executed_paragraph(ranked: list[dict], screen: list[dict], selection: dict | None) -> str:
    if not screen and not ranked:
        return "Ни короткие, ни полные прогоны не найдены."
    screen_names = ", ".join(row["name"] for row in screen) if screen else "нет"
    full_names = ", ".join(str(item["metrics"]["experiment_id"]) for item in ranked) if ranked else "нет"
    device = ""
    if ranked:
        device = (
            f" Полные прогоны считались на {ranked[0]['metrics'].get('gpu')} , "
            f"`{ranked[0]['metrics'].get('torch')}`."
        )
    elif screen:
        device = f" Короткие прогоны считались на {screen[0].get('gpu', 'не записано')}."
    selected = ""
    if selection is not None:
        selected = (
            f" Отобраны p={float(selection['geometric_power']):g}, `{selection['sampling_kind']}`, "
            f"λ={float(selection['lambda_initial_flux']):g}."
        )
    return f"Короткие каталоги: {screen_names}. Полные каталоги: {full_names}.{selected}{device}"


def _metric_table(baseline: dict, ranked: list[dict]) -> str:
    header = (
        "Эксперимент",
        "отн. L2",
        "нач. поток",
        "потоки / масштаб",
        "RMSE невязки",
        "скачок T",
        "поздняя L2",
        "счёт",
        "время, с",
    )
    rows = [
        (
            "E4",
            sci(baseline["score_inputs"]["relative_l2"]),
            sci(baseline["score_inputs"]["initial_flux_error"]),
            sci(baseline["score_inputs"]["flux_mismatch_over_scale"]),
            sci(baseline["score_inputs"]["mean_residual_rmse"]),
            sci(baseline["score_inputs"]["temperature_jump_max"]),
            sci(baseline["score_inputs"]["late_relative_l2"]),
            "6.000e+00",
            sci(baseline["published_train_seconds"]),
        )
    ]
    for item in ranked:
        metrics = item["metrics"]
        score_inputs = metrics["score_inputs"]
        rows.append(
            (
                str(metrics["experiment_id"]),
                sci(score_inputs["relative_l2"]),
                sci(score_inputs["initial_flux_error"]),
                sci(score_inputs["flux_mismatch_over_scale"]),
                sci(score_inputs["mean_residual_rmse"]),
                sci(score_inputs["temperature_jump_max"]),
                sci(score_inputs["late_relative_l2"]),
                sci(item["score"]),
                sci(metrics["train_seconds"]),
            )
        )
    return _simple_table(header, rows)


def _guide_paragraph(ranked: list[dict]) -> str:
    if not ranked:
        return "Полных прогонов для проверки ориентиров нет."
    parts = []
    for item in ranked:
        failed = [name for name, passed in item["flags"].items() if not passed]
        if failed:
            parts.append(f"{item['metrics']['experiment_id']}: не выполнено {', '.join(failed)}")
        else:
            parts.append(f"{item['metrics']['experiment_id']}: все шесть ориентиров выполнены")
    return " ".join(parts) + "."


def _early_paragraph(baseline: dict, ranked: list[dict]) -> str:
    base = baseline["score_inputs"]
    text = (
        f"У checkpoint RMSE потока на \\([0, 0.01]\\) равен {sci(base['early_flux_rmse'])}, "
        f"относительная \\(L_2\\) температуры {sci(base['early_relative_l2'])}."
    )
    if not ranked:
        return text
    bits = []
    for item in ranked:
        score_inputs = item["metrics"]["score_inputs"]
        bits.append(
            f"{item['metrics']['experiment_id']}: поток {sci(score_inputs['early_flux_rmse'])}, "
            f"поле {sci(score_inputs['early_relative_l2'])}"
        )
    return text + " Полные прогоны — " + "; ".join(bits) + "."


def _range_table(baseline: dict, ranked: list[dict]) -> str:
    labels = [row["label"] for row in baseline["time_ranges"]]
    header = ("Окно", "E4 поле", "E4 поток") + tuple(str(item["metrics"]["experiment_id"]) + " поле" for item in ranked)
    rows = []
    for label in labels:
        base_row = _find_range(baseline["time_ranges"], label)
        values = [label, sci(base_row["relative_l2"]), sci(base_row["flux_rmse_vs_fd"])]
        for item in ranked:
            row = _find_range(item["metrics"]["time_ranges"], label)
            values.append(sci(row["relative_l2"]))
        rows.append(tuple(values))
    return "Относительная \\(L_2\\) температуры по окнам. Для E4 рядом RMSE потока против FD.\n\n" + _simple_table(header, rows)


def _interface_paragraph(baseline: dict, ranked: list[dict]) -> str:
    base = baseline["score_inputs"]
    text = (
        f"У checkpoint максимум \\(|q_1 - q_2| / q_{{scale}}\\) равен {sci(base['flux_mismatch_over_scale'])}, "
        f"скачок температуры {sci(base['temperature_jump_max'])}."
    )
    if not ranked:
        return text
    bits = [
        (
            f"{item['metrics']['experiment_id']}: "
            f"q(0)=({sci(item['metrics']['score_inputs']['flux_1_at_0'])}, {sci(item['metrics']['score_inputs']['flux_2_at_0'])}), "
            f"рассогласование {sci(item['metrics']['score_inputs']['flux_mismatch_over_scale'])}"
        )
        for item in ranked
    ]
    return text + " " + "; ".join(bits) + "."


def _late_paragraph(baseline: dict, ranked: list[dict]) -> str:
    base = float(baseline["score_inputs"]["late_relative_l2"])
    text = f"Поздняя относительная \\(L_2\\) checkpoint на \\([0.02, 0.1]\\) равна {sci(base)}."
    if not ranked:
        return text
    limit = GUIDE_LATE_MAX_FACTOR * base
    bits = []
    for item in ranked:
        value = float(item["metrics"]["score_inputs"]["late_relative_l2"])
        mark = "в пределах 1.5×" if value <= limit else "хуже порога 1.5×"
        bits.append(f"{item['metrics']['experiment_id']} {sci(value)} ({mark})")
    return text + " " + "; ".join(bits) + "."


def _winner_paragraph(baseline: dict, ranked: list[dict]) -> str:
    if not ranked:
        return "Полных прогонов нет, победитель не назначается."
    best = min(ranked, key=lambda item: float(item["score"]))
    beats = float(best["score"]) < 6.0
    relation = "ниже счёта checkpoint" if beats else "не ниже счёта checkpoint"
    flags = best["flags"]
    passed = sum(1 for value in flags.values() if value)
    return (
        f"Наименьший полный счёт у {best['metrics']['experiment_id']} (`{best['metrics']['name']}`): {sci(best['score'])}, {relation}. "
        f"Ориентиры этого прогона: {passed} из {len(flags)}. "
        f"Его относительная \\(L_2\\) {sci(best['metrics']['score_inputs']['relative_l2'])}, "
        f"начальный поток {sci(best['metrics']['score_inputs']['initial_flux_error'])} "
        f"против {sci(baseline['score_inputs']['initial_flux_error'])} у checkpoint, "
        f"рассогласование потоков {sci(best['metrics']['score_inputs']['flux_mismatch_over_scale'])}. "
        "Счёт не заменяет проверку ориентиров: вариант с меньшим счётом может всё ещё не проходить порог потока или скачка."
    )


def _baseline_csv_row(baseline: dict, published: dict) -> dict[str, object]:
    row = {key: "" for key in CSV_FIELDS}
    row.update(baseline["score_inputs"])
    row.update(
        {
            "name": "baseline",
            "experiment_id": "E4",
            "phase": "published-checkpoint",
            "sampling": "uniform",
            "power": 1.0,
            "lambda_initial_flux": 0.0,
            "weight_mode": "baseline",
            "train_seconds": published["train_seconds"],
            "score": 6.0,
        }
    )
    return row


def _run_csv_row(metrics: dict, score: float) -> dict[str, object]:
    config = metrics["config"]
    row = {key: "" for key in CSV_FIELDS}
    row.update(metrics["score_inputs"])
    row.update(
        {
            "name": metrics["name"],
            "experiment_id": metrics["experiment_id"],
            "phase": metrics["phase"],
            "sampling": config["sampling"]["kind"],
            "power": config["sampling"]["power"],
            "lambda_initial_flux": config["lambda_initial_flux"],
            "weight_mode": config["weight_mode"],
            "train_seconds": metrics["train_seconds"],
            "score": score,
        }
    )
    return row


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def _screen_rows(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    rows = []
    for path in sorted(directory.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        score_inputs = payload["score_inputs"]
        rows.append(
            {
                "name": payload["name"],
                "experiment_id": payload["experiment_id"],
                "gpu": payload.get("gpu"),
                "train_seconds": payload.get("train_seconds"),
                **score_inputs,
            }
        )
    return rows


def _baseline_bar(baseline: dict) -> dict[str, object]:
    row = {"name": "E4"}
    row.update(baseline["score_inputs"])
    return row


def _run_bar(item: dict) -> dict[str, object]:
    row = {"name": item["metrics"]["experiment_id"]}
    row.update(item["metrics"]["score_inputs"])
    return row


def _baseline_loss(published: dict) -> dict[str, object]:
    weighted = published.get("final_weighted_contributions", {})
    return {"name": "E4", "final_weighted": weighted if isinstance(weighted, dict) else {}}


def _run_loss(item: dict) -> dict[str, object]:
    return {"name": item["metrics"]["experiment_id"], "final_weighted": item["metrics"].get("final_weighted", {})}


def _baseline_curves(output_dir: Path) -> dict[str, np.ndarray | str] | None:
    return _curves(output_dir / "baseline" / "diagnostics.npz", "E4")


def _run_curves(output_dir: Path, item: dict) -> dict[str, np.ndarray | str] | None:
    return _curves(output_dir / str(item["metrics"]["name"]) / "diagnostics.npz", str(item["metrics"]["experiment_id"]))


def _curves(path: Path, name: str) -> dict[str, np.ndarray | str] | None:
    if not path.is_file():
        return None
    data = np.load(path)
    row: dict[str, np.ndarray | str] = {"name": name}
    for key in data.files:
        row[key] = data[key]
    return row


def _flux_series(row: dict[str, np.ndarray | str]) -> dict[str, np.ndarray | str]:
    return {
        "name": row["name"],
        "t": row["t"],
        "primary": row["interface_flux_1"],
        "secondary": row["interface_flux_2"],
        "fd": row["interface_flux_fd"],
    }


def _temperature_series(row: dict[str, np.ndarray | str]) -> dict[str, np.ndarray | str]:
    return {
        "name": row["name"],
        "t": row["t"],
        "primary": row["interface_temperature_1"],
        "secondary": row["interface_temperature_2"],
        "fd": row["interface_temperature_fd"],
    }


def _profiles(output_dir: Path, baseline: dict, ranked: list[dict]) -> list[dict[str, object]]:
    del baseline
    wanted = [("E4", output_dir / "baseline" / "comparison.npz")]
    best = sorted(ranked, key=lambda item: float(item["score"]))[:2]
    for item in best:
        wanted.append((str(item["metrics"]["experiment_id"]), output_dir / str(item["metrics"]["name"]) / "comparison.npz"))
    loaded = []
    for name, path in wanted:
        if path.is_file():
            loaded.append((name, np.load(path)))
    if not loaded:
        return []
    times = (0.0, 0.001, 0.01, 0.1)
    profiles = []
    reference = loaded[0][1]
    for target in times:
        index = int(np.argmin(np.abs(reference["t"] - target)))
        pinn = {}
        for name, data in loaded:
            local = int(np.argmin(np.abs(data["t"] - target)))
            pinn[name] = data["pinn"][local]
        profiles.append(
            {
                "time": float(reference["t"][index]),
                "x": reference["x"],
                "fd": reference["finite_difference"][index],
                "pinn": pinn,
            }
        )
    return profiles


def _interior_times(problem: TwoLayerTransient, sampling: TimeSampling) -> np.ndarray:
    batch = sample_transient_two_layer(
        problem,
        n_interior=N_INTERIOR,
        n_boundary=N_BOUNDARY,
        n_initial=N_INITIAL,
        n_interface=N_INTERFACE,
        seed=SEED,
        device=torch.device("cpu"),
        time_sampling=sampling,
    )
    return batch.t_interior_1.detach().cpu().numpy().reshape(-1)


def _find_range(rows: list[dict], label: str) -> dict:
    for row in rows:
        if row["label"] == label:
            return row
    raise KeyError(label)


def _simple_table(header: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} is not an object")
    return payload


def sci(value: object) -> str:
    return f"{float(value):.3e}"
