"""Текст отчёта 4.13. Все числа читаются из summary.json этого прогона."""

from __future__ import annotations

import json
from pathlib import Path

from thermal_protection.evaluation.interface_robustness import STABILITY_RATIO
from thermal_protection.experiments.exp4_12_report import (
    DIAGNOSTIC_JUMP_LABELS,
    ENERGY_LABELS,
    FIELD_LABELS,
    FLUX_LABELS,
    GRID_LABELS,
    UNIFORM_LABELS,
    WINDOW_LABELS,
    WINDOW_METRIC_LABELS,
)

REGION_LABELS = (
    ("strong_form_rmse", "strong-form"),
    ("pooled_rmse", "pooled RMSE"),
)
KEY_METRICS = (
    ("field", "relative_l2", "относительная L2"),
    ("field", "rmse", "RMSE поля"),
    ("field", "temperature_jump_max", "max abs ΔT, поле"),
    ("field", "temperature_jump_rmse", "RMSE ΔT, поле"),
    ("uniform_interface", "temperature_jump_max", "max abs ΔT, 8001"),
    ("uniform_interface", "flux_mismatch_rmse", "RMSE Δq, 8001"),
    ("grid:800x4001", "strong_form_rmse", "strong-form 800×4001"),
    ("energy:[0, 0.1]", "global_raw", "глобальный raw [0, 0.1]"),
)


def write_report(output_dir: Path) -> None:
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    samples = json.loads((output_dir / "samples.json").read_text(encoding="utf-8"))
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    (output_dir / "README.md").write_text(_document(summary, samples, config), encoding="utf-8")


def _document(summary: dict, samples: dict, config: dict) -> str:
    lines = [
        "# Эксперимент 4.13. Расширенная проверка устойчивости интерфейсных потерь",
        "",
        "Проверялось, отделяется ли температурный вариант E4.11 B от совместного варианта E4.11 D, когда к seed 0–2 добавляются seed 3–7. Физическая постановка, архитектура, коэффициенты и процедура обучения не менялись. FD-эталон в обучение не входил.",
        "",
        "## 1. Постановка",
        "",
        "A — только дополнительная потеря температуры, доля 0.5: это E4.11 B и E4.12 A. "
        f"λ_T = {_sci(config['temperature']['lambda_temperature'])}, λ_q = {_sci(config['temperature']['lambda_flux'])}.",
        "D — совместная потеря температуры и потока, доля 0.1: это E4.11 D и E4.12 B. "
        f"λ_T = {_sci(config['both']['lambda_temperature'])}, λ_q = {_sci(config['both']['lambda_flux'])}.",
        f"Общие коэффициенты: λ_local = {_sci(config['lambda_local'])}. "
        f"Adam {config['adam_steps']} шагов, начальная скорость {_sci(config['adam_lr'])}, LBFGS {config['lbfgs_steps']}, обрезка градиента {_sci(config['clip_norm'])}. "
        "Коэффициенты заново не вычислялись.",
        "C — checkpoint E4.10 B без дообучения. A и D каждого seed стартуют с этих весов и не продолжают друг друга.",
        f"Seed {', '.join(str(seed) for seed in samples['imported_seeds'])} взяты из уже посчитанных E4.11 и E4.12 и не переобучались. "
        f"Новые прогоны — seed {', '.join(str(seed) for seed in samples['new_seeds'])}. Итоговая выборка — seed 0–7.",
        "",
        "## 2. Методика",
        "",
        "Внутренние точки даёт `sample_transient_two_layer` с размерами 4096/512/512/512. Время внутренних точек равномерное: повтор seed с явным `TimeSampling('uniform')` совпал с вызовом без аргумента. "
        "A и D одного seed читают один и тот же файл точек. Между seed отличаются внутренние x и t обоих слоёв. "
        "Сетки торцов, начального слоя и базового стыка — `linspace`, они общие. Локальные точки E4.10 и дополнительная интерфейсная сетка E4.11 заморожены.",
        samples["what_stays"] + ".",
        "Каждый новый прогон создаёт свой Adam. Снимок `optimizer.state` снимается в конструкторе, до первого шага. Отдельно считается число вызовов `load_state_dict`. "
        "Моменты, которые Adam накапливает собственными шагами, этим снимком не считаются загруженными.",
        summary["spread_rule"],
        "Парная разность d_s = metric_A − metric_D. Для ошибок меньше значит лучше. Для знакового residual ближе к нулю значит лучше, а сама разность остаётся знаковой. "
        "Для масштаба потока победитель не назначается.",
        summary["interval_method"],
        "Два критерия отвечают на разные вопросы. Парный интервал оценивает среднее разности A−D. "
        "Основное правило сравнивает модуль разности средних с большим из std A и std D. "
        "Результат одного не отменяет результат другого. Сводка — в разделе 12.",
        f"Среда новых прогонов: {config['gpu']}, torch {config['torch']}, CUDA {config['cuda']}, TF32 выключен. Интерпретатор `{config['executable']}`.",
        "",
        "## 3. Проверки корректности",
        "",
    ]
    lines.extend(_audit_lines(summary["optimizer_audit"]))
    lines.append("")
    for key, value in summary["checks"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "Проверка, которая не сошлась, останавливает эксперимент до отчёта. Ниже приведены только прошедшие проверки.", ""])
    lines.extend(_seed_section(summary))
    lines.extend(_mean_section("5. Агрегированные результаты", summary, "field", (*FIELD_LABELS, *FLUX_LABELS)))
    lines.extend(_stability_lines(summary))
    lines.extend(_paired_section(summary))
    lines.extend(_strong_section(summary))
    lines.extend(_interface_section(summary))
    lines.extend(_energy_section(summary))
    lines.extend(_limitations())
    lines.extend(_decision_section(summary))
    lines.extend(_criteria_section(summary))
    lines.extend(_findings_section(summary))
    return "\n".join(lines) + "\n"


def _audit_lines(audit: dict) -> list[str]:
    flag = audit["e412_flag_interpretation"]
    decayed = _sci(audit["e410_final_adam_lr"])
    initial = _sci(audit["new_adam_lr"])
    return [
        "В E4.12 строка README выглядит как подтверждение `adam_moments_loaded = True`. "
        f"Фактически напечатано: `{audit['e412_readme_sentence']}`. "
        f"Подставляется ключ `{audit['e412_summary_key']}`, его значение {audit['e412_summary_value']}. "
        "Этот ключ истинен, когда у всех прогонов поле `adam_moments_loaded` равно False.",
        f"Исходник E4.12 записывает константу False, а не читает `optimizer.state`: {audit['e412_writes_constant_false']}. "
        f"Поле измеряло состояние оптимизатора: {flag['stored_flag_was_measured_from_optimizer_state']}. "
        f"Сохранённые флаги говорят, что моменты не загружались: {flag['stored_flags_say_moments_were_not_loaded']}.",
        audit["what_e412_checked"],
        f"Ключи checkpoint E4.10: {', '.join(audit['e410_checkpoint_keys'])}. Пути состояния оптимизатора: {audit['e410_optimizer_paths'] or 'нет'}.",
        f"Обучение создаёт `torch.optim.Adam`: {audit['trainer_creates_new_adam']}. "
        f"`load_state_dict` в обучении: {audit['trainer_loads_optimizer_state']}. "
        f"Упоминание FD в обучении: {audit['trainer_mentions_fd']}.",
        f"Последняя скорость Adam в истории E4.10 равна {decayed}. Новый Adam стартует с {initial}, не с уже уменьшенного шага. "
        "Для seed 0–2 живой Adam повторно не наблюдался: эти прогоны не перезапускались. "
        "Их checkpoint не содержит буферов моментов. Для seed 3–7 снимок снят в конструкторе.",
    ]


def _seed_section(summary: dict) -> list[str]:
    lines = ["## 4. Результаты каждого seed", "", _run_header()]
    for run in summary["runs"]:
        seed = "—" if run["seed"] is None else str(run["seed"])
        seconds = "—" if run["train_seconds"] is None else f"{float(run['train_seconds']):.1f}"
        lines.append(
            f"| {run['letter']} | {seed} | {run['source']} | {run['best_index']} | {run['best_stage']} | {seconds} | {run['finite']} |"
        )
    lines.extend(["", "Порядок seed в ячейках — 0, 1, 2, 3, 4, 5, 6, 7. Полный список метрик лежит в `metrics.csv`.", ""])
    header = "| seed | " + " | ".join(f"A {label}" for _group, _key, label in KEY_METRICS) + " | " + " | ".join(f"D {label}" for _group, _key, label in KEY_METRICS) + " |"
    separator = "| ---: | " + " | ".join("---:" for _item in KEY_METRICS) + " | " + " | ".join("---:" for _item in KEY_METRICS) + " |"
    lines.extend([header, separator])
    seeds = summary["seeds"]
    for index, seed in enumerate(seeds):
        cells = []
        for letter in ("A", "D"):
            for group, key, _label in KEY_METRICS:
                cells.append(_sci(summary["tables"][group][key][letter]["values"][index]))
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _mean_section(title: str, summary: dict, group: str, labels: tuple[tuple[str, str], ...]) -> list[str]:
    return _aggregate_table(title, summary, group, labels)


def _aggregate_table(title: str, summary: dict, group: str, labels: tuple[tuple[str, str], ...]) -> list[str]:
    top_level = title.startswith("##") or (len(title) > 2 and title[0].isdigit() and title[1] == ".")
    lines = [
        title if title.startswith("##") else (f"## {title}" if top_level else f"### {title}"),
        "",
        "| Метрика | A по seed | среднее A | std A | D по seed | среднее D | std D | C | разрыв | правило разброса |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for key, label in labels:
        row = summary["tables"][group][key]
        comparison = row["comparison"]
        lower = {"left": "A", "right": "D", "tie": "ничья"}[comparison["lower"]]
        shown = lower if comparison["shown"] and lower != "ничья" else "нет"
        lines.append(
            "| {label} | {a_values} | {a_mean} | {a_std} | {d_values} | {d_mean} | {d_std} | {control} | {gap} | {shown} |".format(
                label=label,
                a_values=_values(row["A"]["values"]),
                a_mean=_sci(row["A"]["mean"]),
                a_std=_sci(row["A"]["std"]),
                d_values=_values(row["D"]["values"]),
                d_mean=_sci(row["D"]["mean"]),
                d_std=_sci(row["D"]["std"]),
                control=_sci(row["C"]),
                gap=_sci(comparison["gap"]),
                shown=shown,
            )
        )
    lines.append("")
    return lines


def _stability_lines(summary: dict) -> list[str]:
    stability = summary["stability"]
    counts = stability["counts"]
    return [
        f"Меньший std у A на {counts['left']} метриках, у D на {counts['right']}, сопоставимы на {counts['comparable']}. "
        f"Порог отношения стандартных отклонений {STABILITY_RATIO:.2f}. Всего метрик {stability['n_metrics']}. "
        "Сопоставимость означает, что отношение std меньше этого порога.",
        "",
    ]


def _paired_section(summary: dict) -> list[str]:
    lines = [
        "## 6. Анализ парных разностей",
        "",
        "d_s = metric_A − metric_D. Среднее, стандартное отклонение и медиана считаются по этим восьми разностям. "
        "Медиана при чётном числе seed — среднее двух центральных значений.",
        summary["interval_method"],
        "Интервал не заменяет правило разброса и не объявляется тестом гипотезы. Правило разброса по-прежнему сравнивает модуль разности средних двух вариантов с большим из их стандартных отклонений.",
        _denominator_note(summary),
        "",
    ]
    titles = {
        "field": "Поле и поток на диагностической сетке",
        "uniform_interface": "Стык, 8001",
    }
    for window, label in WINDOW_LABELS:
        titles[f"window:{window}"] = f"Стык 8001, окно {label}"
    for grid in summary["grid_order"]:
        titles[f"grid:{grid}"] = f"Strong-form, {grid}"
    titles["region:target"] = "Окно E4.9, цель"
    titles["region:control"] = "Окно E4.9, контроль"
    for interval in summary["energy_order"]:
        titles[f"energy:{interval}"] = f"Энергия {interval}, знаковый residual"
        titles[f"absolute:{interval}"] = f"Энергия {interval}, абсолютный residual"
    for group, metrics in summary["paired"].items():
        lines.extend(_paired_table(titles.get(group, group), metrics))
        if group.startswith("energy:"):
            lines.extend([
                "В этой таблице «A лучше» значит ближе к нулю, а не меньшее знаковое значение. Сама разность d_s остаётся знаковой.",
                "",
            ])
        elif group.startswith("absolute:"):
            lines.extend([
                "В этой таблице «A лучше» значит меньший |residual|. Это не вывод о физическом балансе.",
                "",
            ])
    return lines


def _paired_table(title: str, metrics: dict) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| Метрика | d по seed | среднее | std | медиана | A лучше | D лучше | ничья | 95% интервал |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for metric, row in metrics.items():
        interval = row["interval"]
        lines.append(
            "| {metric} | {diffs} | {mean} | {std} | {median} | {a_better} | {d_better} | {ties} | [{low}, {high}] |".format(
                metric=metric,
                diffs=_values(row["differences"]),
                mean=_sci(row["mean"]),
                std=_sci(row["std"]),
                median=_sci(row["median"]),
                a_better="—" if row["a_better"] is None else row["a_better"],
                d_better="—" if row["d_better"] is None else row["d_better"],
                ties="—" if row["ties"] is None else row["ties"],
                low=_sci(interval["low"]),
                high=_sci(interval["high"]),
            )
        )
    lines.append("")
    return lines


def _strong_section(summary: dict) -> list[str]:
    lines = ["## 7. Strong-form", ""]
    lines.append("Три сетки не усредняются между собой. Допуск 5% относится к худшему seed относительно C на той же сетке.")
    lines.append("")
    for grid in summary["grid_order"]:
        lines.extend(_aggregate_table(grid, summary, f"grid:{grid}", GRID_LABELS))
        status = summary["decision"]["strong_form"][grid]
        lines.append(
            f"Сетка {grid}: ухудшение A относительно C по правилу разброса — {status['A']['worsened']}, "
            f"худший seed внутри 5% — {status['A']['within_tolerance']}. "
            f"Ухудшение D — {status['D']['worsened']}, худший seed внутри 5% — {status['D']['within_tolerance']}."
        )
        lines.append("")
    for region, title in (("target", "Цель [0.0001, 0.001) × |x−ξ| < 0.005"), ("control", "Контроль [0.01, 0.02) × |x−ξ| < 0.005")):
        lines.extend(_aggregate_table(title, summary, f"region:{region}", REGION_LABELS))
    lines.extend(["### Счёт окон E4.9", "", "| Вариант | seed | хуже | лучше | сопоставимо |", "| --- | ---: | ---: | ---: | ---: |"])
    for variant, letter in (("temperature", "A"), ("both", "D")):
        for row in summary["window_counts"][variant]:
            lines.append(f"| {letter} | {row['seed']} | {row['хуже']} | {row['лучше']} | {row['сопоставимо']} |")
    lines.extend(["", _strong_safety_note(summary), ""])
    return lines


def _interface_section(summary: dict) -> list[str]:
    lines = ["## 8. Интерфейсные условия", "", "Сетка поля и равномерные 8001 узлов не складываются в одно число.", ""]
    lines.extend(_aggregate_table("Скачки на сетке поля", summary, "field", DIAGNOSTIC_JUMP_LABELS))
    lines.extend(_aggregate_table("Стык, 8001", summary, "uniform_interface", UNIFORM_LABELS))
    for key, label in WINDOW_LABELS:
        lines.extend(_aggregate_table(f"Стык 8001, окно {label}", summary, f"window:{key}", WINDOW_METRIC_LABELS))
    return lines


def _energy_section(summary: dict) -> list[str]:
    lines = [
        "## 9. Энергетический баланс",
        "",
        "Знаковое среднее может уменьшаться из-за взаимной компенсации положительных и отрицательных seed. "
        "По нему нельзя делать вывод о консервативности. Рядом приведены |residual| каждого seed, среднее абсолютных значений и их выборочное стандартное отклонение.",
        "",
    ]
    for interval in summary["energy_order"]:
        lines.extend(_aggregate_table(f"Знаковый residual {interval}", summary, f"energy:{interval}", ENERGY_LABELS))
        lines.extend(_absolute_table(interval, summary["absolute_energy"][interval]))
    lines.extend([_energy_reading(summary), ""])
    return lines


def _absolute_table(interval: str, metrics: dict) -> list[str]:
    lines = [
        f"### Абсолютный residual {interval}",
        "",
        "| Метрика | |A| по seed | mean |A| | std |A| | |D| по seed | mean |D| | std |D| | |C| | знаковое среднее A | знаковое среднее D |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in ENERGY_LABELS:
        row = metrics[key]
        lines.append(
            "| {label} | {a_values} | {a_mean} | {a_std} | {d_values} | {d_mean} | {d_std} | {control} | {signed_a} | {signed_d} |".format(
                label=label,
                a_values=_values(row["A"]["absolute_values"]),
                a_mean=_sci(row["A"]["mean_absolute"]),
                a_std=_sci(row["A"]["std_absolute"]),
                d_values=_values(row["D"]["absolute_values"]),
                d_mean=_sci(row["D"]["mean_absolute"]),
                d_std=_sci(row["D"]["std_absolute"]),
                control=_sci(row["C_absolute"]),
                signed_a=_sci(row["A"]["signed_mean"]),
                signed_d=_sci(row["D"]["signed_mean"]),
            )
        )
    lines.append("")
    lines.append("Колонка «правило разброса» знаковой таблицы называет вариант с меньшим знаковым средним, если разрыв больше разброса. Это не вывод о консервативности.")
    lines.append("")
    return lines


def _limitations() -> list[str]:
    return [
        "## 10. Ограничения",
        "",
        "Восемь seed и один checkpoint E4.10 B. Seed 0–2 не переобучались: seed 0 — опубликованный E4.11, seed 1 и 2 — E4.12. "
        "Живое состояние Adam для них не восстанавливалось. Дополнительная интерфейсная сетка от seed не зависит, поэтому проверка смотрит устойчивость дообучения к базовой коллокации. "
        "Локальный член остаётся выборкой E4.10. Официальная точка каждого прогона — первый строгий минимум полной потери. Коэффициенты теплопроводности постоянные. "
        "Интервал Стьюдента описывает среднее парных разностей при модели нормального разброса и не заменяет правило сравнения средних.",
        "",
    ]


def _decision_section(summary: dict) -> list[str]:
    decision = summary["decision"]
    choice = decision["checkpoint"]
    nonlinear = decision["nonlinear"]
    if choice["variant"] == "control":
        point = "контрольный checkpoint E4.10 B, `control/checkpoint.pt`"
        seed_text = "Отдельный seed A или D следующим этапом не выбирается."
    elif choice["variant"] == "temperature":
        point = f"вариант A, seed {choice['seed']}, `temperature/seed_{choice['seed']}/checkpoint.pt`"
        seed_text = "Этот seed ближайший к среднему RMSE скачка температуры на сетке поля, а не seed с наименьшей ошибкой."
    else:
        point = f"вариант D, seed {choice['seed']}, `both/seed_{choice['seed']}/checkpoint.pt`"
        seed_text = "Этот seed ближайший к среднему RMSE скачка потока на сетке 8001, а не seed с наименьшей ошибкой."
    reasons = {
        "no_shown_advantage": (
            "По основному правилу ни температурное сопряжение, ни потоковое сопряжение не отделились от разброса на обеих сетках сразу. "
            "Это не утверждение, что парные интервалы содержат ноль: такие интервалы перечислены в разделе 12."
        ),
        "mixed_advantages": "Температурные и потоковые метрики отделились от разброса в разные стороны. Один вариант не назначается.",
        "temperature_blocked": "Температурное сопряжение отделилось от разброса, но поле, strong-form или абсолютный глобальный residual это блокируют.",
        "flux_blocked": "Потоковое сопряжение отделилось от разброса, но strong-form или абсолютный глобальный residual это блокируют.",
        "temperature_coupling_separated": "Температурные скачки A меньше D на сетке поля и на 8001, разрыв средних больше разброса, а встречные блокировки не сработали.",
        "flux_coupling_separated": "Скачки потока D меньше A на сетке поля и на 8001, разрыв средних больше разброса, а встречные блокировки не сработали.",
    }
    relative = decision["relative_l2_winner"] or "ни один"
    worsened_a = [grid for grid, sides in decision["strong_form"].items() if sides["A"]["worsened"]]
    outside_a = [grid for grid, sides in decision["strong_form"].items() if not sides["A"]["within_tolerance"]]
    worsened_d = [grid for grid, sides in decision["strong_form"].items() if sides["D"]["worsened"]]
    outside_d = [grid for grid, sides in decision["strong_form"].items() if not sides["D"]["within_tolerance"]]
    lines = [
        "## 11. Итоговое решение",
        "",
        f"Относительная L2 сама по себе победителя не выбирает. По правилу разброса меньшее среднее у: {relative}.",
        f"По основному правилу температурное сопряжение, max и RMSE |ΔT| на обеих сетках сразу, отделилось в пользу A: {decision['temperature_coupling_shown']}.",
        f"По основному правилу потоковое сопряжение, max и RMSE |Δq| на обеих сетках сразу, отделилось в пользу D: {decision['flux_coupling_shown']}.",
        "Эти два флага не читают парный интервал. Парный эффект может быть выраженным и при этом не проходить основное правило.",
        f"Полевая ошибка отделилась в пользу D: {decision['field_shown_for_d']}.",
        f"Показанное ухудшение среднего strong-form A относительно C: {'нет' if not worsened_a else ', '.join(worsened_a)}. "
        f"Худший seed A выходит за допуск 5% к C: {'нет' if not outside_a else ', '.join(outside_a)}.",
        f"Показанное ухудшение среднего strong-form D относительно C: {'нет' if not worsened_d else ', '.join(worsened_d)}. "
        f"Худший seed D выходит за допуск 5% к C: {'нет' if not outside_d else ', '.join(outside_d)}.",
        f"Абсолютный глобальный raw на [0, 0.1] отделился в пользу: {decision['energy_abs_winner'] or 'ни одного'}. "
        "Это сравнение средних |residual|, не знаковых средних.",
        reasons[choice["reason"]],
        f"Рабочая точка: {point}. Код причины: `{choice['reason']}`. {seed_text}",
        f"Переход к k1(T), k2(T) не делается. Флаг готовности линейного стыка: {nonlinear['ready']}. "
        f"Скачок закрыт относительно E4.8: {nonlinear['jump_closed_versus_e48']}. "
        f"Средний максимум скачка A на сетке поля {_sci(nonlinear['diagnostic_jump_mean'])}, у E4.8 {_sci(nonlinear['e48_diagnostic_jump'])}.",
        "",
    ]
    return lines


_FOCUS = (
    ("field", "relative_l2", "относительная L2", "error"),
    ("field", "rmse", "RMSE поля", "error"),
    ("field", "mae", "MAE поля", "error"),
    ("field", "max_abs", "максимум ошибки поля", "error"),
    ("field", "late_relative_l2", "поздняя L2", "error"),
    ("field", "temperature_jump_max", "max abs ΔT, поле", "error"),
    ("field", "temperature_jump_rmse", "RMSE ΔT, поле", "error"),
    ("uniform_interface", "temperature_jump_max", "max abs ΔT, 8001", "error"),
    ("uniform_interface", "temperature_jump_rmse", "RMSE ΔT, 8001", "error"),
    ("field", "flux_mismatch_max", "max abs Δq, поле", "error"),
    ("field", "flux_mismatch_rmse", "RMSE Δq, поле", "error"),
    ("uniform_interface", "flux_mismatch_max", "max abs Δq, 8001", "error"),
    ("uniform_interface", "flux_mismatch_rmse", "RMSE Δq, 8001", "error"),
    ("uniform_interface", "flux_mismatch_mean_abs", "среднее abs Δq, 8001", "error"),
    ("grid:800x4001", "strong_form_rmse", "strong-form 800×4001", "strong"),
    ("grid:1600x8001", "strong_form_rmse", "strong-form 1600×8001", "strong"),
    ("grid:interface_refined", "strong_form_rmse", "strong-form interface_refined", "strong"),
    ("energy:[0, 0.1]", "global_raw", "знаковый global raw [0, 0.1]", "signed"),
    ("absolute:[0, 0.1]", "global_raw", "модуль global raw [0, 0.1]", "absolute"),
    ("energy:[0, 0.1]", "identity_gap", "identity_gap [0, 0.1]", "identity"),
)


def _denominator_note(summary: dict) -> str:
    paired = summary["paired"]["grid:800x4001"]["strong_form_rmse"]
    row = summary["tables"]["grid:800x4001"]["strong_form_rmse"]
    comparison = row["comparison"]
    return (
        "Почему критерии расходятся, видно на strong-form сетки 800×4001. "
        f"|mean(A)−mean(D)| = {_sci(comparison['gap'])}, max(std A, std D) = {_sci(comparison['spread'])}, "
        f"std парных разностей = {_sci(paired['std'])}. "
        "Оба критерия смотрят на одну разность средних. Правило разброса делит её на разброс вариантов. "
        "Интервал делит её на стандартную ошибку среднего парных разностей. "
        "Общий для A и D разброс seed входит в std варианта и почти вычитается из d_s. "
        "Поэтому интервал может не содержать ноль, когда правило разброса пишет «нет»."
    )


def _strong_safety_note(summary: dict) -> str:
    below = True
    hidden = True
    outside = True
    for grid in summary["grid_order"]:
        row = summary["tables"][f"grid:{grid}"]["strong_form_rmse"]
        for letter in ("A", "D"):
            mean = float(row[letter]["mean"])
            control = float(row["C"])
            if not mean < control:
                below = False
            if abs(mean - control) > float(row[letter]["std"]):
                hidden = False
            if summary["decision"]["strong_form"][grid][letter]["within_tolerance"]:
                outside = False
    if not (below and hidden and outside):
        return (
            "Сравнение среднего с C и допуск худшего seed — разные проверки. "
            "Отсутствие показанного ухудшения среднего не означает, что каждый seed внутри допуска."
        )
    return (
        "Отсутствие показанного ухудшения среднего не означает, что каждый seed безопасен. "
        "Ухудшение среднего засчитывается, только если среднее выше C и |среднее − C| больше std этого варианта. "
        "Допуск 5% смотрит на худший seed отдельно: max(seed) ≤ 1.05·C. "
        "На всех трёх сетках средние A и D ниже C, но |сдвиг| не больше std, поэтому показанного ухудшения среднего нет. "
        "Худший seed при этом больше 1.05·C на каждой сетке и у обоих вариантов. "
        "Разброс велик потому, что один seed заметно выше C, а остальные ниже: среднее это компенсирует, допуск по максимуму — нет."
    )


def _energy_reading(summary: dict) -> str:
    full = "[0, 0.1]"
    signed = summary["tables"][f"energy:{full}"]["global_raw"]
    identity = summary["tables"][f"energy:{full}"]["identity_gap"]
    absolute = summary["absolute_energy"][full]["global_raw"]
    signed_pair = summary["paired"][f"energy:{full}"]["global_raw"]
    absolute_pair = summary["paired"][f"absolute:{full}"]["global_raw"]
    identity_pair = summary["paired"][f"energy:{full}"]["identity_gap"]
    both_negative = all(float(value) < 0.0 for value in (*signed["A"]["values"], *signed["D"]["values"]))
    other_contain = []
    for interval in summary["energy_order"]:
        if interval == full:
            continue
        interval_pair = summary["paired"][f"absolute:{interval}"]["global_raw"]["interval"]
        contains = float(interval_pair["low"]) <= 0.0 <= float(interval_pair["high"])
        other_contain.append(contains)
    sign_text = (
        "На [0, 0.1] global raw отрицателен у всех восьми seed A и у всех восьми seed D. "
        if both_negative
        else "Знаки global raw на [0, 0.1] не одинаковы у всех seed. "
    )
    short_text = (
        "На трёх более коротких окнах парный интервал |global raw| содержит ноль. Эти окна с полным интервалом не складываются."
        if other_contain and all(other_contain)
        else "Короткие окна |global raw| с полным интервалом не складываются."
    )
    return (
        "Чтение энергетических таблиц. "
        f"{sign_text}"
        f"Парный интервал знакового global raw {_ci_phrase(signed_pair)}. "
        f"Парный интервал |global raw| {_ci_phrase(absolute_pair)}. "
        f"Основное правило для |global raw| — {_rule_phrase(absolute['comparison'], 'absolute')}. "
        "Меньшее знаковое среднее не называется улучшением консервативности. "
        f"identity_gap имеет среднее A {_sci(identity['A']['mean'])} и среднее D {_sci(identity['D']['mean'])}; "
        f"его парный интервал {_ci_phrase(identity_pair)}. "
        "identity_gap — невязка дискретного тождества global_raw = layer_1_raw + layer_2_raw + ∫(q1−q2) dt, а не вердикт о балансе. "
        f"{short_text}"
    )


def _criteria_section(summary: dict) -> list[str]:
    total, excludes = _ci_counts(summary)
    lines = [
        "## 12. Сводка двух критериев",
        "",
        "Парный 95% интервал оценивает среднее d_s = metric_A − metric_D. "
        "Основное правило сравнивает |mean A − mean D| с max(std A, std D) и не является формальным тестом. "
        "Они отвечают на разные вопросы. Результат одного не отменяет результат другого.",
        f"По каталогу парных метрик, кроме масштаба потока, ноль не содержат {excludes} интервалов из {total}. "
        f"Показанных преимуществ по основному правилу, включая |residual|: {_shown_count(summary)}.",
        "",
        "| Критерий | Направление парного эффекта | Парный 95% CI | Основное правило | Вывод относительно C |",
        "| --- | --- | --- | --- | --- |",
    ]
    for group, metric, label, kind in _FOCUS:
        record = _focus_record(summary, group, metric, kind)
        cells = (label, record["direction"], record["interval"], record["rule"], record["versus"])
        if any("|" in str(cell) for cell in cells):
            raise RuntimeError(f"ячейка сводной таблицы содержит символ |: {label}")
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    lines.extend([
        "",
        "Для ошибок «A ниже» значит меньшая ошибка A на указанном числе seed. Для знакового residual направление описывает алгебраический знак d_s и отдельно близость к нулю. "
        "Колонка относительно C не использует парный интервал A−D.",
        "",
    ])
    return lines


def _findings_section(summary: dict) -> list[str]:
    _check_findings(summary)
    decision = summary["decision"]
    return [
        "## 13. Что показал E4.13",
        "",
        "### Что подтверждено данными",
        "",
        "По основному правилу ни одна метрика агрегированных таблиц и ни один |residual| не отделяются от разброса. "
        "Относительная L2, RMSE, MAE и поздняя L2 не отделяют A от D ни этим правилом, ни парным интервалом: все четыре интервала содержат ноль.",
        "На обеих сетках max |ΔT| и RMSE ΔT меньше у A на всех 8 seed, и парные интервалы ноль не содержат. "
        "На сетке 8001 парные интервалы max |Δq|, RMSE Δq и среднего |Δq| ноль не содержат, среднее d положительно. "
        "RMSE Δq меньше у D на всех 8 seed, max |Δq| на 7 из 8, среднее |Δq| на 6 из 8. "
        "Strong-form RMSE меньше у D на всех 8 seed на сетках 800×4001, 1600×8001 и interface_refined; три интервала ноль не содержат.",
        "Средние strong-form A и D ниже C на всех трёх сетках, но сдвиг не больше std, поэтому показанного ухудшения среднего нет. "
        "Худший seed обоих вариантов выходит за допуск 5% на каждой из трёх сеток.",
        f"Рабочая точка по принятому правилу — контрольный E4.10 B, код `{decision['checkpoint']['reason']}`. "
        f"Флаг готовности к k1(T), k2(T): {decision['nonlinear']['ready']}.",
        "",
        "### Что наблюдается, но не проходит основное правило",
        "",
        "Парные эффекты температурного скачка, потокового скачка на 8001 и strong-form RMSE перечислены выше. "
        "Разность средних у них в несколько раз меньше max(std A, std D), поэтому правило разброса пишет «нет».",
        "Максимум ошибки поля меньше у A на всех 8 seed, парный интервал ноль не содержит, основное правило не выполнено.",
        "На полном окне [0, 0.1] |global raw| меньше у A, парный интервал ноль не содержит, основное правило не выполнено. "
        "Знаковый интервал того же окна тоже не содержит ноль, потому что все seed отрицательны и D отрицательнее. "
        "Это не преимущество по консервативности.",
        "",
        "### Что не удалось установить",
        "",
        "Победителя по основному правилу нет. Потоковое преимущество D не установлено на диагностической сетке поля: "
        "парные интервалы max |Δq| и RMSE Δq там содержат ноль, а по max |Δq| меньшая ошибка у A на 5 seed из 8, хотя среднее чуть меньше у D.",
        "Не установлено, что дообучение улучшает стык относительно C. Средние температурных скачков A и D выше C, средние потоковых скачков на 8001 тоже выше C. "
        "Сдвиги не больше собственных std.",
        "Не установлено, что каждый seed безопасен относительно C. Не установлена физическая консервативность по знаковому среднему или по identity_gap.",
        "Парный интервал и основное правило друг друга не отменяют. Код `no_shown_advantage` относится только к основному правилу.",
        "",
        "### Какие ограничения остаются",
        "",
        "Восемь seed, один стартовый checkpoint, импортированные seed 0–2, замороженная интерфейсная сетка и постоянные k1, k2. "
        "Парный интервал предполагает модель Стьюдента для среднего восьми разностей. Основное правило — порог разброса, не тест. "
        "Переход к k1(T), k2(T) по этим данным не открывается: линейный стык не отделён принятым правилом, а скачок A не закрыт относительно E4.8.",
        "",
    ]


def _check_findings(summary: dict) -> None:
    if _shown_count(summary) != 0:
        raise RuntimeError("текст раздела 13 рассчитан на нуль показанных преимуществ")
    for group, metric in (
        ("field", "temperature_jump_max"),
        ("field", "temperature_jump_rmse"),
        ("uniform_interface", "temperature_jump_max"),
        ("uniform_interface", "temperature_jump_rmse"),
    ):
        record = _focus_record(summary, group, metric, "error")
        paired = summary["paired"][group][metric]
        if not (paired["mean"] < 0.0 and paired["a_better"] == 8 and record["excludes"] and not record["shown"]):
            raise RuntimeError(f"температурный скачок изменился: {group}:{metric}")
    expected_flux_counts = {
        "flux_mismatch_max": 7,
        "flux_mismatch_rmse": 8,
        "flux_mismatch_mean_abs": 6,
    }
    for metric, expected in expected_flux_counts.items():
        record = _focus_record(summary, "uniform_interface", metric, "error")
        paired = summary["paired"]["uniform_interface"][metric]
        if not (paired["mean"] > 0.0 and paired["d_better"] == expected and record["excludes"] and not record["shown"]):
            raise RuntimeError(f"поток 8001 изменился: {metric}")
    for metric in ("flux_mismatch_max", "flux_mismatch_rmse"):
        record = _focus_record(summary, "field", metric, "error")
        if record["excludes"] or record["shown"]:
            raise RuntimeError(f"поток поля изменился: {metric}")
    field_max = summary["paired"]["field"]["flux_mismatch_max"]
    if field_max["a_better"] != 5:
        raise RuntimeError("счёт seed для max |Δq| на поле изменился")
    for group in ("grid:800x4001", "grid:1600x8001", "grid:interface_refined"):
        record = _focus_record(summary, group, "strong_form_rmse", "strong")
        paired = summary["paired"][group]["strong_form_rmse"]
        if not (paired["d_better"] == 8 and paired["mean"] > 0.0 and record["excludes"] and not record["shown"]):
            raise RuntimeError(f"strong-form изменился: {group}")
    for metric in ("relative_l2", "rmse", "mae", "late_relative_l2"):
        record = _focus_record(summary, "field", metric, "error")
        if record["excludes"] or record["shown"]:
            raise RuntimeError(f"полевая метрика изменилась: {metric}")
    peak = _focus_record(summary, "field", "max_abs", "error")
    if not (summary["paired"]["field"]["max_abs"]["a_better"] == 8 and peak["excludes"] and not peak["shown"]):
        raise RuntimeError("максимум ошибки поля изменился")
    absolute = _focus_record(summary, "absolute:[0, 0.1]", "global_raw", "absolute")
    signed = _focus_record(summary, "energy:[0, 0.1]", "global_raw", "signed")
    identity = _focus_record(summary, "energy:[0, 0.1]", "identity_gap", "identity")
    if not (absolute["excludes"] and not absolute["shown"] and signed["excludes"] and not identity["excludes"]):
        raise RuntimeError("энергетическое чтение изменилось")
    if summary["decision"]["checkpoint"] != {"variant": "control", "reason": "no_shown_advantage", "seed": None}:
        raise RuntimeError("итоговое решение изменилось")
    if summary["decision"]["nonlinear"]["ready"]:
        raise RuntimeError("флаг нелинейной проводимости изменился")


def _focus_record(summary: dict, group: str, metric: str, kind: str) -> dict[str, object]:
    paired = summary["paired"][group][metric]
    interval = paired["interval"]
    excludes = float(interval["low"]) > 0.0 or float(interval["high"]) < 0.0
    if kind == "absolute":
        interval_name = group.split(":", 1)[1]
        block = summary["absolute_energy"][interval_name][metric]
        comparison = block["comparison"]
        values = {"A": block["A"]["absolute_values"], "D": block["D"]["absolute_values"]}
        stats = {
            "A": {"mean": block["A"]["mean_absolute"], "std": block["A"]["std_absolute"]},
            "D": {"mean": block["D"]["mean_absolute"], "std": block["D"]["std_absolute"]},
        }
        control = float(block["C_absolute"])
    else:
        row = summary["tables"][group][metric]
        comparison = row["comparison"]
        values = {"A": row["A"]["values"], "D": row["D"]["values"]}
        stats = {"A": row["A"], "D": row["D"]}
        control = float(row["C"])
    if kind in {"signed", "identity"}:
        direction = _signed_direction(paired)
        versus = _signed_versus(stats, control)
    elif kind == "strong":
        direction = _error_direction(paired)
        versus = _strong_versus(summary, group, values, stats, control)
    else:
        direction = _error_direction(paired)
        versus = _error_versus(stats, control)
    return {
        "direction": direction,
        "interval": _ci_phrase(paired),
        "rule": _rule_phrase(comparison, kind),
        "versus": versus,
        "excludes": excludes,
        "shown": bool(comparison["shown"]),
    }


def _error_direction(paired: dict) -> str:
    mean = float(paired["mean"])
    if mean < 0.0:
        sign = "среднее d < 0"
    elif mean > 0.0:
        sign = "среднее d > 0"
    else:
        sign = "среднее d = 0"
    return f"A ниже на {paired['a_better']}/8, D ниже на {paired['d_better']}/8, {sign}"


def _signed_direction(paired: dict) -> str:
    mean = float(paired["mean"])
    if mean > 0.0:
        algebraic = "D алгебраически меньше A, среднее d > 0"
    elif mean < 0.0:
        algebraic = "A алгебраически меньше D, среднее d < 0"
    else:
        algebraic = "знаковые средние совпали"
    return f"{algebraic}; ближе к нулю A {paired['a_better']}/8, D {paired['d_better']}/8"


def _ci_phrase(paired: dict) -> str:
    interval = paired["interval"]
    contains = float(interval["low"]) <= 0.0 <= float(interval["high"])
    word = "содержит 0" if contains else "не содержит 0"
    return f"[{_sci(interval['low'])}, {_sci(interval['high'])}], {word}"


def _rule_phrase(comparison: dict, kind: str) -> str:
    if comparison["shown"] and comparison["lower"] != "tie":
        side = "A" if comparison["lower"] == "left" else "D"
        text = f"показано в пользу {side}"
    else:
        text = "не показано"
    if kind == "signed":
        return text + "; сравниваются знаковые средние, не консервативность"
    if kind == "identity":
        return text + "; identity_gap не есть консервативность"
    return text


def _error_versus(stats: dict, control: float) -> str:
    return "; ".join(_shift_phrase(letter, stats[letter], control) for letter in ("A", "D"))


def _shift_phrase(letter: str, side: dict, control: float) -> str:
    mean = float(side["mean"])
    if mean < control:
        place = "среднее ниже C"
    elif mean > control:
        place = "среднее выше C"
    else:
        place = "среднее равно C"
    shift = "сдвиг больше std" if abs(mean - control) > float(side["std"]) else "сдвиг не больше std"
    return f"{letter}: {place}, {shift}"


def _strong_versus(summary: dict, group: str, values: dict, stats: dict, control: float) -> str:
    grid = group.split(":", 1)[1]
    parts = []
    for letter in ("A", "D"):
        series = [float(value) for value in values[letter]]
        index = min(range(len(series)), key=lambda item: (-series[item], summary["seeds"][item]))
        seed = summary["seeds"][index]
        status = summary["decision"]["strong_form"][grid][letter]
        tolerance = "допуск 5% выполнен" if status["within_tolerance"] else "допуск 5% не выполнен"
        parts.append(
            f"{_shift_phrase(letter, stats[letter], control)}, худший seed {seed}, max/C = {_sci(series[index] / control)}, {tolerance}"
        )
    return "; ".join(parts)


def _signed_versus(stats: dict, control: float) -> str:
    parts = []
    for letter in ("A", "D"):
        mean = float(stats[letter]["mean"])
        if mean < control:
            place = "алгебраически меньше C"
        elif mean > control:
            place = "алгебраически больше C"
        else:
            place = "алгебраически равно C"
        parts.append(f"{letter}: {place}")
    return "не сравнение ошибок с C; " + "; ".join(parts)


def _shown_count(summary: dict) -> int:
    count = sum(
        1
        for metrics in summary["tables"].values()
        for row in metrics.values()
        if row["comparison"]["shown"]
    )
    count += sum(
        1
        for metrics in summary["absolute_energy"].values()
        for row in metrics.values()
        if row["comparison"]["shown"]
    )
    return count


def _ci_counts(summary: dict) -> tuple[int, int]:
    total = 0
    excludes = 0
    for metrics in summary["paired"].values():
        for row in metrics.values():
            if row["better_rule"] == "none":
                continue
            total += 1
            low = float(row["interval"]["low"])
            high = float(row["interval"]["high"])
            if low > 0.0 or high < 0.0:
                excludes += 1
    return total, excludes


def _run_header() -> str:
    return "\n".join(
        [
            "| Вариант | seed | источник | лучший шаг | стадия | секунды | потери конечны |",
            "| --- | ---: | --- | ---: | --- | ---: | --- |",
        ]
    )


def _values(values: list) -> str:
    return ", ".join(_sci(value) for value in values)


def _sci(value: object) -> str:
    return f"{float(value):.4e}"
