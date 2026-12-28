"""Текст эксперимента 4.11 только из сохранённых чисел этого прогона."""

from __future__ import annotations

import json
import math
from pathlib import Path


def write_report(output_dir: Path) -> None:
    text = _document(
        _read(output_dir / "config.json"),
        _read(output_dir / "probe.json"),
        _read(output_dir / "diagnostic.json"),
        _read(output_dir / "decision.json"),
        _read(output_dir / "comparison.json"),
        _read(output_dir / "localization.json"),
        _read(output_dir / "energy.json"),
        _read(output_dir / "interface.json"),
        {name: _read(output_dir / name / "metrics.json") for name in ("temperature", "flux", "both")},
    )
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def _document(config, probe, diagnostic, decision, comparison, localization, energy, interface, metrics) -> str:
    scores = comparison["scores"]
    strong = comparison["global_strong_form"]
    assessments = comparison["assessments"]
    lines = [
        "# Эксперимент 4.11. Восстановление интерфейсного сопряжения",
        "",
        "Проверялось, можно ли после локальной strong-form добавки E4.10 B уменьшить максимум скачка температуры на стыке, не потеряв поле, ранний поток, RMSE скачка потока и выигрыш strong-form. Новых архитектур, контактного сопротивления, непрерывности T_t и обучаемых весов нет. FD-эталон в обучение не входил.",
        "",
        "## Постановка",
        "",
        "A — checkpoint E4.10 B без дообучения. B, C и D стартуют с этих же весов и не продолжают друг друга.",
        "",
        "База остаётся потерей E4.10: взвешенные члены E4.8 без начального условия плюс замороженный локальный член целевого окна. К ней добавляется член на отдельной выборке `(ξ, t)`:",
        "",
        "- B: `L = L_base + λ_T MSE(T1 − T2)`.",
        "- C: `L = L_base + λ_q MSE(k1 T1_x − k2 T2_x)`.",
        "- D: оба члена сразу.",
        "",
        "Поток `q = k ∂T/∂x`, знак на стыке не меняется. Производные считает autograd. Официальные веса — минимум полной потери, не последний шаг.",
        "",
        f"λ_local E4.10 = {_sci(config['lambda_local'])}. Начальная скорость нового Adam = {_sci(config['adam_lr'])}. "
        f"Последний шаг Adam в истории E4.10 был {_sci(config['e410_final_adam_lr'])}: ReduceLROnPlateau уменьшил его у оптимизатора, у которого уже были моменты. "
        "В checkpoint моментов нет. Новый Adam их не загружает и поэтому не стартует с уже уменьшенного шага; своё расписание ReduceLROnPlateau у этого прогона отдельное. "
        f"Обрезка градиента {float(config['clip_norm']):.1f}.",
        "",
        f"Среда: {config['gpu']}, torch {config['torch']}, CUDA {config['cuda']}, TF32 выключен. Интерпретатор `{config['executable']}`.",
        "",
        "## Почему в дополнительной выборке нет t = 0",
        "",
        f"Базовая сетка стыка E4.8 по-прежнему содержит t = 0: точек {int(probe['base_interface_count'])}, минимум времени {_sci(probe['base_interface_min_t'])}, ноль присутствует: {probe['base_interface_includes_t0']}. Её этот эксперимент не переписывает.",
        "",
        f"На одной точке t = 0 у checkpoint: MSE температуры {_sci(probe['corner_t0']['temperature_mse'])}, MSE потока {_sci(probe['corner_t0']['flux_mse'])}, "
        f"норма градиента температуры {_sci(probe['corner_t0']['grad_temperature'])}, потока {_sci(probe['corner_t0']['grad_flux'])}.",
        "",
        probe["corner_t0"]["reason"] + ".",
        "",
        f"Дополнительная сетка детерминированная: ранних точек {int(probe['audit']['n_early'])} от {_sci(probe['audit']['early_min'])} до {_sci(probe['audit']['early_max'])}, "
        f"поздних {int(probe['audit']['n_late'])} от {_sci(probe['audit']['late_min'])} до {_sci(probe['audit']['late_max'])}. "
        f"Все x равны ξ: {probe['audit']['x_equals_interface']}. Один и тот же тензор x у обеих сетей: {probe['audit']['same_coordinate_for_both_networks']}. "
        f"Autograd по x включён: {probe['audit']['x_requires_grad']}. t = 0 в этой сетке: {probe['audit']['includes_t0']}. "
        "Один и тот же файл выборки читают B, C и D.",
        "",
        "## Масштаб на checkpoint",
        "",
        f"Полная база L_base = {_sci(probe['base_total'])}. Взвешенная физика w1 L1 + w2 L2 = {_sci(probe['weighted_physics'])}. "
        f"Исходный интерфейсный член температуры в базе = {_sci(probe['base_interface_temperature'])}, потока = {_sci(probe['base_interface_flux'])}.",
        "",
        f"Новый MSE температуры = {_sci(probe['sample']['temperature'])}, из них ранний блок {_sci(probe['sample']['temperature_early'])}, поздний {_sci(probe['sample']['temperature_late'])}. "
        f"Новый MSE потока = {_sci(probe['sample']['flux'])}, ранний {_sci(probe['sample']['flux_early'])}, поздний {_sci(probe['sample']['flux_late'])}.",
        "",
        "| Компонента | норма градиента | отношение к базе |",
        "| --- | ---: | ---: |",
    ]
    base_grad = float(probe["gradients"]["base"])
    for key, label in (
        ("base", "L_base"),
        ("transient_weighted", "взвешенная база без локального члена"),
        ("local_term", "λ_local L_local"),
        ("base_interface_temperature", "базовый MSE температуры, без веса"),
        ("weighted_base_interface_temperature", "базовый член температуры со своим весом"),
        ("base_interface_flux", "базовый MSE потока, без веса"),
        ("weighted_base_interface_flux", "базовый член потока со своим весом"),
        ("sample_temperature", "новый MSE температуры"),
        ("sample_flux", "новый MSE потока"),
    ):
        value = float(probe["gradients"][key])
        lines.append(f"| {label} | {_sci(value)} | {_sci(value / base_grad)} |")
    lines.extend(
        [
            "",
            "λ заморожен формулой `fraction * ||∇ L_base|| / ||∇ L_component||`. Проверенные доли — 0.1, 0.3 и 0.5. Совместный член D не перенормировался: каждый коэффициент остаётся своим.",
            "",
            "| доля | λ_T | λ_q | отношение ∇(λ_T L_T) | отношение ∇(λ_q L_q) | отношение суммы |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in ("0.1", "0.3", "0.5"):
        row = probe["fractions"][key]
        lines.append(
            f"| {key} | {_sci(row['lambda_temperature'])} | {_sci(row['lambda_flux'])} | {_sci(row['temperature_ratio'])} | "
            f"{_sci(row['flux_ratio'])} | {_sci(row['joint_ratio'])} |"
        )
    lines.extend(["", "Зонд веса не изменил: " + str(probe["fingerprint_unchanged_by_probe"]) + ". У обучающей функции нет аргумента эталона: " + str(probe["trainer_has_no_reference_argument"]) + ".", "", "## Короткие прогоны", ""])
    lines.append(
        f"До шагов: относительная L2 {_sci(diagnostic['relative_l2_before'])}, максимум скачка температуры {_sci(diagnostic['temperature_jump_before'])}, "
        f"RMSE скачка потока {_sci(diagnostic['flux_mismatch_before'])}. Adam {int(diagnostic['adam_steps'])}, LBFGS {int(diagnostic['lbfgs_steps'])}."
    )
    lines.extend(
        [
            "",
            "| Вариант | доля | ΔT после | Δq RMSE после | L2 после | ранний поток | strong-form proxy | перспективен | секунды |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in diagnostic["rows"]:
        lines.append(
            f"| {row['variant']} | {_sci(row['fraction'])} | {_sci(row['temperature_jump_max_after'])} | {_sci(row['flux_mismatch_rmse_after'])} | "
            f"{_sci(row['relative_l2_after'])} | {_sci(row['flux_rmse_0_001_after'])} | {_sci(row['mean_residual_rmse_after'])} | "
            f"{'да' if row['promising'] else 'нет'} | {float(row['train_seconds']):.1f} |"
        )
    lines.extend(["", "Перспективным считался конечный прогон, в котором целевой скачок варианта строго снизился, относительная L2 выросла не больше чем на 5%, ранний поток не больше чем на 1%, прокси strong-form не больше чем на 5%, а второй скачок не ушёл дальше 5%. Прокси strong-form — `mean_residual_rmse` полевой сетки, не RMSE центров ячеек.", ""])
    lines.append("| Вариант | доля | полный бюджет | причина |")
    lines.append("| --- | ---: | --- | --- |")
    for name in ("temperature", "flux", "both"):
        choice = decision[name]
        lines.append(f"| {name} | {_sci(choice['fraction'])} | {'да' if choice['full_budget'] else 'нет'} | {choice['reason']} |")
    lines.extend(["", decision["adam_moments"] + ".", "", "## Поле и потоки", ""])
    lines.append("Относительная L2, RMSE, MAE и максимум ошибки — диагностическая сетка E4.8, та же функция, что в E4.10. Поток по окнам — она же. Скачок температуры и RMSE скачка потока в этой таблице тоже с неё, не с равномерных 8001 узлов.")
    lines.extend(["", "| Метрика | E4.3 B | E4.8 | A | B | C | D |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key, label in (
        ("relative_l2", "относительная L2"),
        ("rmse", "RMSE поля"),
        ("mae", "MAE поля"),
        ("max_abs", "максимум ошибки"),
        ("flux_rmse_0_001", "поток [0, 0.001]"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("flux_rmse_0_01_to_0_1", "поток [0.01, 0.1]"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "strong-form на сетке поля"),
        ("residual_1_rmse", "невязка слоя 1, сетка поля"),
        ("residual_2_rmse", "невязка слоя 2, сетка поля"),
        ("temperature_jump_max", "скачок температуры"),
        ("temperature_jump_rmse", "RMSE скачка температуры"),
        ("flux_mismatch_rmse", "скачок потока, RMSE"),
        ("flux_mismatch_max", "скачок потока, максимум"),
        ("flux_mismatch_over_scale", "скачок потока / масштаб"),
    ):
        lines.append("| " + label + " | " + " | ".join(_sci(scores[name][key]) for name in ("E4.3 B", "E4.8", "A", "B", "C", "D")) + " |")
    lines.extend(["", "## Strong-form по сеткам", "", "Здесь полусумма RMSE слоёв на центрах ячеек. Эталон на 1600×8001 и interface_refined не пересчитывался.", ""])
    lines.append("| Сетка | модель | strong-form | слой 1 | слой 2 | MAE | максимум |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for grid in ("800x4001", "1600x8001", "interface_refined"):
        for name in ("E4.3 B", "E4.8", "A", "B", "C", "D"):
            row = strong[grid][name]
            lines.append(
                f"| {grid} | {name} | {_sci(row['strong_form_rmse'])} | {_sci(row['layer_1_rmse'])} | {_sci(row['layer_2_rmse'])} | {_sci(row['mae'])} | {_sci(row['max_abs'])} |"
            )
    lines.extend(["", "## Локальные окна на interface_refined", ""])
    lines.append("| Модель | цель strong-form | цель pooled | контроль strong-form | контроль pooled |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    regions = comparison["regions"]["interface_refined"]
    for name in ("E4.3 B", "E4.8", "A", "B", "C", "D"):
        target = regions[name]["target"]
        control = regions[name]["control"]
        lines.append(
            f"| {name} | {_sci(target['strong_form_rmse'])} | {_sci(target['pooled_rmse'])} | {_sci(control['strong_form_rmse'])} | {_sci(control['pooled_rmse'])} |"
        )
    for letter, title in (("B", "B против A"), ("C", "C против A"), ("D", "D против A")):
        lines.extend(["", f"### {title}, pooled RMSE окон E4.9", ""])
        lines.extend(_window_table(localization[f"{letter}_vs_A"]))
        worse, better, similar = _window_counts(localization[f"{letter}_vs_A"])
        lines.append("")
        lines.append(f"Окна {letter} против A: хуже {worse}, лучше {better}, сопоставимо {similar}.")
    lines.extend(["", "## Стык на равномерной сетке 8001", "", "Это не скачок из таблицы поля. Здесь 8001 равномерный узел.", ""])
    lines.append("| Модель | скачок T, max | скачок T, RMSE | скачок q, RMSE | скачок q, max | среднее |Δq| | масштаб q |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    uniform = interface["uniform_8001"]
    for name in ("E4.3 B", "E4.8", "A", "B", "C", "D"):
        row = uniform[name]
        lines.append(
            f"| {name} | {_sci(row['temperature_jump_max'])} | {_sci(row['temperature_jump_rmse'])} | {_sci(row['flux_mismatch_rmse'])} | "
            f"{_sci(row['flux_mismatch_max'])} | {_sci(row['flux_mismatch_mean_abs'])} | {_sci(row['flux_scale'])} |"
        )
    lines.extend(["", "### Ранний и поздний стык на той же сетке", ""])
    lines.append("| Модель | окно | max |ΔT| | RMSE ΔT | max |Δq| | RMSE Δq | среднее |Δq| |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for name in ("E4.3 B", "E4.8", "A", "B", "C", "D"):
        for window, label in (("very_early", "[0, 0.001]"), ("early", "[0, 0.01)"), ("late", "[0.02, 0.1]")):
            row = uniform[name][window]
            lines.append(
                f"| {name} | {label} | {_sci(row['temperature_jump_max'])} | {_sci(row['temperature_jump_rmse'])} | "
                f"{_sci(row['flux_mismatch_max'])} | {_sci(row['flux_mismatch_rmse'])} | {_sci(row['flux_mismatch_mean_abs'])} |"
            )
    lines.extend(
        [
            "",
            "## Энергия",
            "",
            "Квадратура Гаусса–Лежандра, 8 узлов. Поток `q = k ∂T/∂x` знак на стыке не меняет. `identity_gap` — насколько глобальный дисбаланс отличается от суммы слоёв и интеграла разрыва потока.",
            "",
            "| Модель | интервал | глобальный raw | слой 1 raw | слой 2 raw | ∫(q1−q2) | identity gap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ("E4.3 B", "E4.8", "A", "B", "C", "D"):
        for row in energy["models"][name]:
            lines.append(
                f"| {name} | [{_fmt_time(row['t_a'])}, {_fmt_time(row['t_b'])}] | {_sci(row['global_raw'])} | {_sci(row['layer_1_raw'])} | "
                f"{_sci(row['layer_2_raw'])} | {_sci(row['interface_flux_integral'])} | {_sci(row['identity_gap'])} |"
            )
    lines.extend(["", "## Критерии и бюджет", ""])
    for letter, variant in (("B", "temperature"), ("C", "flux"), ("D", "both")):
        item = assessments[letter]
        run = metrics[variant]
        lines.append(
            f"{letter}: доля {_sci(item['fraction'])}, полный бюджет {item['full_budget']}, шаги Adam {int(run['adam_steps'])}, LBFGS {int(run['lbfgs_steps'])}, "
            f"лучший индекс {int(run['best_index'])} ({run['best_stage']}), {float(run['train_seconds']):.1f} с. "
            f"ΔT отношение {_sci(item['temperature_jump_ratio'])}, уменьшился: {item['temperature_jump_decreased']}, не хуже E4.8: {item['temperature_jump_not_worse_than_e48']}. "
            f"L2 отношение {_sci(item['relative_l2_ratio'])}, допуск: {item['relative_l2_ok']}. "
            f"Ранний поток отношение {_sci(item['early_flux_ratio'])}, допуск: {item['early_flux_ok']}. "
            f"RMSE Δq отношение {_sci(item['flux_mismatch_ratio'])}, не хуже: {item['flux_mismatch_ok']}. "
            f"Strong-form 800×4001 отношение {_sci(item['strong_form_ratio'])}, допуск и ниже E4.8: {item['strong_form_ok']}. "
            f"Поздняя L2 отношение {_sci(item['late_l2_ratio'])}. Вердикт: {item['recommendation']}."
        )
    lines.extend(["", "## Ограничения", ""])
    lines.append(
        "Один checkpoint E4.10 B и один seed. Свежий Adam не продолжает моменты E4.10: первые шаги поэтому не эквивалентны ещё одному шагу старого оптимизатора. "
        "Коэффициенты заморожены по градиенту на старте и внутри цикла не меняются. Официальная точка — минимум полной потери, а не минимум одного скачка. "
        "Дополнительная выборка не совпадает с базовой сеткой стыка и не совпадает с сеткой оценки. Коэффициенты теплопроводности постоянные."
    )
    lines.extend(["", "## Ответы", ""])
    lines.extend(_answers(scores, strong, assessments, comparison["candidate"], energy, metrics))
    lines.append("")
    return "\n".join(lines)


def _answers(scores, strong, assessments, candidate, energy, metrics) -> list[str]:
    b = assessments["B"]
    c = assessments["C"]
    d = assessments["D"]
    if b["temperature_jump_decreased"] and not c["temperature_jump_decreased"]:
        component = "Температурное сопряжение сдвигает член MSE(T1 − T2). Член потока сам по себе максимум скачка температуры не уменьшил."
    elif c["temperature_jump_decreased"] and not b["temperature_jump_decreased"]:
        component = "В этом прогоне максимум скачка температуры сдвинул член потока, а отдельный температурный член — нет."
    elif b["temperature_jump_decreased"] and c["temperature_jump_decreased"]:
        component = "Оба отдельных члена уменьшили максимум скачка температуры. Температурный член — прямой штраф за ΔT, член потока действует на него только через общую динамику весов."
    else:
        component = "Ни отдельный температурный член, ни отдельный член потока не уменьшили максимум скачка температуры относительно A."
    if d["temperature_jump_decreased"]:
        component += f" Совместный вариант D скачок температуры {'уменьшил' if d['temperature_jump_decreased'] else 'не уменьшил'}."
    both_ok = [name for name in ("B", "C", "D") if assessments[name]["temperature_jump_decreased"] and assessments[name]["flux_mismatch_ok"]]
    if both_ok:
        recovery = "Восстановить ΔT, не ухудшив RMSE Δq, удалось у " + ", ".join(both_ok) + "."
    else:
        recovery = "Восстановить ΔT, не ухудшив RMSE Δq, ни один вариант не смог."
    if b["temperature_jump_decreased"] and not b["flux_mismatch_ok"]:
        recovery += " B уменьшает температуру и ухудшает поток: это конфликт температурного члена."
    if c["flux_mismatch_decreased"] and not c["temperature_jump_decreased"]:
        recovery += " C улучшает поток и не уменьшает скачок температуры: это конфликт члена потока."
    field = (
        f"Относительная L2: A {_sci(scores['A']['relative_l2'])}, B {_sci(scores['B']['relative_l2'])}, "
        f"C {_sci(scores['C']['relative_l2'])}, D {_sci(scores['D']['relative_l2'])}. "
        f"Ранний поток: A {_sci(scores['A']['flux_rmse_0_001'])}, B {_sci(scores['B']['flux_rmse_0_001'])}, "
        f"C {_sci(scores['C']['flux_rmse_0_001'])}, D {_sci(scores['D']['flux_rmse_0_001'])}. "
        f"Strong-form 800×4001: E4.8 {_sci(strong['800x4001']['E4.8']['strong_form_rmse'])}, "
        f"A {_sci(strong['800x4001']['A']['strong_form_rmse'])}, B {_sci(strong['800x4001']['B']['strong_form_rmse'])}, "
        f"C {_sci(strong['800x4001']['C']['strong_form_rmse'])}, D {_sci(strong['800x4001']['D']['strong_form_rmse'])}."
    )
    base = _full_row(energy["models"]["A"])
    energy_text = (
        f"На [0, 0.1] глобальный raw: A {_sci(base['global_raw'])}, B {_sci(_full_row(energy['models']['B'])['global_raw'])}, "
        f"C {_sci(_full_row(energy['models']['C'])['global_raw'])}, D {_sci(_full_row(energy['models']['D'])['global_raw'])}. "
        f"Слой 1: A {_sci(base['layer_1_raw'])}, B {_sci(_full_row(energy['models']['B'])['layer_1_raw'])}, "
        f"C {_sci(_full_row(energy['models']['C'])['layer_1_raw'])}, D {_sci(_full_row(energy['models']['D'])['layer_1_raw'])}. "
        f"Слой 2: A {_sci(base['layer_2_raw'])}, B {_sci(_full_row(energy['models']['B'])['layer_2_raw'])}, "
        f"C {_sci(_full_row(energy['models']['C'])['layer_2_raw'])}, D {_sci(_full_row(energy['models']['D'])['layer_2_raw'])}. "
        f"Интеграл разрыва потока: A {_sci(base['interface_flux_integral'])}, B {_sci(_full_row(energy['models']['B'])['interface_flux_integral'])}, "
        f"C {_sci(_full_row(energy['models']['C'])['interface_flux_integral'])}, D {_sci(_full_row(energy['models']['D'])['interface_flux_integral'])}."
    )
    name = candidate["name"]
    if name and assessments[name]["full_budget"]:
        candidate_text = (
            f"Формальный кандидат — {name}: полный бюджет и вердикт {assessments[name]['recommendation']}. "
            "Это один seed, не набор независимых прогонов."
        )
        if name == "D" and bool(assessments["B"]["success"]):
            candidate_text += (
                f" B тоже проходит все допуски и уменьшает максимум скачка сильнее: "
                f"{_sci(scores['B']['temperature_jump_max'])} против {_sci(scores['D']['temperature_jump_max'])} у D. "
                "Strong-form на сетке 800×4001 у B выше, чем у A, но остаётся в допуске 5% и ниже E4.8. "
                "Если следующий эксперимент целит в скачок температуры, рабочая точка — B. "
                "D назван кандидатом, потому что он закрывает обе стыковые задачи и не отдаёт strong-form."
            )
    elif name:
        candidate_text = f"{name} проходит критерии на коротком бюджете. Полный бюджет для него не запускался, поэтому устойчивым кандидатом он ещё не является."
    else:
        candidate_text = "Устойчивого кандидата нет: ни один вариант не закрыл скачок температуры вместе с потоком, полем и strong-form."
    if name and assessments[name]["full_budget"] and assessments[name]["success"]:
        nxt = (
            "К следующему этапу можно переходить только как к продолжению с этого checkpoint, не как к закрытому стыку. "
            f"У {name} максимум скачка всё ещё хуже E4.8: флаг не хуже E4.8 равен {assessments[name]['temperature_jump_not_worse_than_e48']}. "
            "Новую архитектуру этот прогон не обосновывает."
        )
    else:
        nxt = "К следующему этапу моделирования переходить рано: интерфейсное сопряжение не восстановлено без потери уже полученных свойств. Новую архитектуру этот прогон не обосновывает."
    budgets = ", ".join(
        f"{letter} {'полный' if assessments[letter]['full_budget'] else 'короткий'} {int(metrics[{'B': 'temperature', 'C': 'flux', 'D': 'both'}[letter]]['adam_steps'])} Adam"
        for letter in ("B", "C", "D")
    )
    return [
        "1. " + component,
        "2. " + recovery,
        "3. " + field,
        "4. " + energy_text,
        "5. " + candidate_text + f" Бюджеты: {budgets}.",
        "6. " + nxt,
    ]


def _window_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Время | Расстояние | A | кандидат | отношение | вердикт | доля прироста |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['time']} | {row['distance']} | {_sci(row['rmse_reference'])} | {_sci(row['rmse_candidate'])} | "
            f"{_sci(row['ratio'])} | {row['verdict']} | {_sci(row['share_of_positive_excess'])} |"
        )
    return lines


def _window_counts(rows: list[dict]) -> tuple[int, int, int]:
    worse = sum(row["verdict"] == "хуже" for row in rows)
    better = sum(row["verdict"] == "лучше" for row in rows)
    similar = sum(row["verdict"] == "сопоставимо" for row in rows)
    return worse, better, similar


def _full_row(rows: list[dict]) -> dict:
    for row in rows:
        if abs(float(row["t_a"])) < 1e-12 and abs(float(row["t_b"]) - 0.1) < 1e-12:
            return row
    raise RuntimeError("в энергии нет интервала [0, 0.1]")


def _fmt_time(value: float) -> str:
    number = float(value)
    if abs(number) < 1e-12:
        return "0"
    return f"{number:g}"


def _read(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"для отчёта нет {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sci(value) -> str:
    number = float(value)
    if not math.isfinite(number):
        return "nan"
    text = f"{number:.4e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"
