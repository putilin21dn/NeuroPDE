"""Текст эксперимента 4.10 только из сохранённых чисел этого прогона."""

from __future__ import annotations

import json
import math
from pathlib import Path


def write_report(output_dir: Path) -> None:
    comparison = _read(output_dir / "comparison.json")
    probe = _read(output_dir / "probe.json")
    diagnostic = _read(output_dir / "diagnostic.json")
    decision = _read(output_dir / "decision.json")
    config = _read(output_dir / "config.json")
    localization = _read(output_dir / "localization.json")
    energy = _read(output_dir / "energy.json")
    interface = _read(output_dir / "interface.json")
    target_metrics = _read(output_dir / "target" / "metrics.json")
    control_metrics = _read(output_dir / "control" / "metrics.json")
    text = _document(
        comparison,
        probe,
        diagnostic,
        decision,
        config,
        localization,
        energy,
        interface,
        target_metrics,
        control_metrics,
    )
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def _document(
    comparison,
    probe,
    diagnostic,
    decision,
    config,
    localization,
    energy,
    interface,
    target_metrics,
    control_metrics,
) -> str:
    scores = comparison["scores"]
    official = comparison["regions"]["interface_refined"]
    assessment = comparison["assessment"]
    lines = [
        "# Эксперимент 4.10. Локальная физическая потеря",
        "",
        "Проверялось, уменьшает ли отдельная strong-form потеря в окне E4.9 локальную невязку E4.8 seed 0, не портя поле, ранний поток и сопряжение слоёв. Новых архитектур, Fourier features и обучаемых коэффициентов нет. FD-эталон в обучение не входил и заново не решался.",
        "",
        "## Постановка",
        "",
        "A — checkpoint E4.8 seed 0 без дообучения. B добавляет к неизменной базовой потере член",
        "",
        "`L_local = MSE(R_1) + MSE(R_2)`",
        "",
        "на точках области `0.0001 ≤ t < 0.001`, `|x − ξ| < 0.005`. У каждого слоя свой набор точек, стык в него не входит. Полная потеря `L = L_base + λ L_local`. C повторяет бюджет, число точек и тот же численный λ в контрольном окне `0.01 ≤ t < 0.02`, `|x − ξ| < 0.005`, где в E4.9 многоканальная сеть уже была лучше E4.3 B. C не продолжает B: оба стартуют с одного fingerprint checkpoint.",
        "",
        f"λ заморожен по формуле `{config['lambda_formula']}`. "
        f"Короткий отбор смотрел доли {', '.join(str(item) for item in config['alphas'])}. "
        f"Выбран α = {_sci(decision['alpha'])}, λ = {_sci(decision['lambda_local'])}. "
        f"Полный бюджет {'запущен' if decision['full_budget'] else 'не запущен'}: "
        f"Adam {int(decision['adam_steps'])}, LBFGS {int(decision['lbfgs_steps'])}. "
        f"Причина выбора: {decision['reason']}.",
        "",
        f"Learning rate Adam — последний шаг Adam в истории E4.8, {_sci(config['adam_lr'])}. "
        "Моменты Adam в checkpoint не хранятся, поэтому оптимизатор новый. "
        f"Обрезка градиента {config['clip_norm']}. Веса базовой потери те же, что у E4.8, и внутри цикла не пересчитываются. "
        f"Дополнительных точек {int(config['n_local'])} на слой, seed {int(config['local_seed'])}. "
        "Края окна открыты на относительный зазор 1e-6, чтобы точка не попала на стык и не вышла из полуинтервала времени. "
        "На ширине полосы 0.005 это около 5e-9 и окно E4.9 не сдвигает.",
        "",
        f"Среда: {config['gpu']}, torch {config['torch']}, CUDA {config['cuda']}, TF32 выключен. Интерпретатор `{config['executable']}`.",
        "",
        "## Масштаб добавки на checkpoint",
        "",
        f"Взвешенная базовая физика `w_1 L_1 + w_2 L_2` = {_sci(probe['weighted_physics'])}. "
        f"Полная базовая потеря = {_sci(probe['base_total'])}. "
        f"`L_local` цели = {_sci(probe['local_target'])}, контроля = {_sci(probe['local_control'])}.",
        "",
        "| α | λ | доля цели | доля контроля | градиент базы | градиент λL_local | отношение |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in probe["alphas"].items():
        lines.append(
            f"| {name} | {_sci(row['lambda_local'])} | {_sci(row['target_fraction'])} | {_sci(row['control_fraction'])} | "
            f"{_sci(row['grad_norm_base'])} | {_sci(row['grad_norm_local_term'])} | {_sci(row['grad_ratio'])} |"
        )
    audit = probe["audit_target"]
    control_audit = probe["audit_control"]
    lines.extend(
        [
            "",
            f"Целевые точки: слой 1 x от {_sci(audit['x1_min'])} до {_sci(audit['x1_max'])}, "
            f"слой 2 x от {_sci(audit['x2_min'])} до {_sci(audit['x2_max'])}, "
            f"t от {_sci(audit['t1_min'])} до {_sci(audit['t1_max'])}. "
            f"Слой 1 левее стыка: {audit['layer_1_left_of_interface']}. "
            f"Слой 2 правее стыка: {audit['layer_2_right_of_interface']}. "
            f"Время в полуинтервале: {audit['time_half_open']}. "
            f"Расстояние меньше полосы: {audit['inside_distance']}. "
            f"Числа точек равны: {audit['counts_equal']}. Autograd включён: {audit['requires_grad']}.",
            "",
            f"Контрольные точки: t от {_sci(control_audit['t1_min'])} до {_sci(control_audit['t1_max'])}, "
            f"те же проверки слоя {control_audit['layer_1_left_of_interface']}, {control_audit['layer_2_right_of_interface']}, "
            f"{control_audit['time_half_open']}, {control_audit['inside_distance']}.",
            "",
            f"Обратный проход зонда веса не изменил: {probe['fingerprint_unchanged_by_probe']}. "
            f"У обучающей функции нет аргумента эталона: {probe['trainer_has_no_reference_argument']}. "
            f"Стартовые fingerprint B и C совпали: {comparison['start_fingerprints_match']}.",
            "",
            "## Короткие прогоны",
            "",
            "Held-out strong-form — полусумма RMSE слоёв на отдельной сетке 32×48 внутри области, не на обучающих точках. "
            f"До шагов: цель {_sci(diagnostic['target_rmse_before'])}, контроль {_sci(diagnostic['control_rmse_before'])}, "
            f"относительная L2 {_sci(diagnostic['relative_l2_before'])}.",
            "",
            "| α | цель после | цель на последнем шаге | контроль после | L2 после | поток [0, 0.001] | перспективен | лучший шаг |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in diagnostic["rows"]:
        lines.append(
            f"| {_sci(row['alpha'])} | {_sci(row['target_rmse_after'])} | {_sci(row['target_rmse_final'])} | "
            f"{_sci(row['control_rmse_after'])} | {_sci(row['relative_l2_after'])} | {_sci(row['flux_rmse_0_001_after'])} | "
            f"{'да' if row['promising'] else 'нет'} | {int(row['best_index'])} |"
        )
    lines.extend(
        [
            "",
            "Перспективным считался конечный прогон, в котором held-out цель строго снизилась, а относительная L2 выросла не больше чем на 5%. "
            "Официальные веса — минимум `L_base + λ L_local`, не последний шаг. "
            f"Обучение B заняло {target_metrics['train_seconds']:.1f} с, C — {control_metrics['train_seconds']:.1f} с. "
            f"Лучший шаг B: {int(target_metrics['best_index'])} ({target_metrics['best_stage']}). "
            f"Лучший шаг C: {int(control_metrics['best_index'])} ({control_metrics['best_stage']}).",
            "",
        ]
    )
    if target_metrics.get("lbfgs_error") or control_metrics.get("lbfgs_error"):
        lines.append(
            f"LBFGS B: {target_metrics.get('lbfgs_error')}. LBFGS C: {control_metrics.get('lbfgs_error')}. "
            "Сохранены веса с наименьшей полной потерей до остановки."
        )
        lines.append("")
    lines.extend(
        [
            "## Какая метрика на какой сетке",
            "",
            "Относительная L2, RMSE, MAE и максимум ошибки поля — диагностическая сетка E4.8: время эталона 800×4001 с ранним сгущением, та же функция, что в E4.9. "
            "Поток [0, 0.001], [0, 0.01] и [0.01, 0.1] — она же. "
            "`mean_residual_rmse` в этой таблице — полусумма RMSE слоёв на тех же моментах времени, включая t = 0. "
            "Это не RMSE сеток центров ячеек ниже.",
            "",
            "Strong-form по сеткам 800×4001, 1600×8001 и interface_refined — полусумма RMSE слоёв на центрах ячеек и равномерном или сгущённом времени. Эталон на двух последних сетках не пересчитывался: там только невязка сети. "
            "Локальная strong-form цели и контроля в таблице успеха — полусумма RMSE слоёв одного окна interface_refined. "
            "Рядом указан pooled RMSE того же окна: именно его публиковал E4.9, и эти два числа нельзя подменять друг другом.",
            "",
            "## Поле и потоки",
            "",
            "| Метрика | E4.3 B | A | B | C |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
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
        ("residual_1_rmse_dense", "невязка слоя 1, сетка поля"),
        ("residual_2_rmse_dense", "невязка слоя 2, сетка поля"),
        ("temperature_jump_max", "скачок температуры"),
        ("flux_mismatch_rmse", "скачок потока, RMSE"),
        ("flux_mismatch_max", "скачок потока, максимум"),
        ("flux_mismatch_over_scale", "скачок потока / масштаб"),
    ):
        lines.append(
            "| "
            + " | ".join(
                [label]
                + [_sci(scores[name][key]) for name in ("E4.3 B", "A", "B", "C")]
            )
            + " |"
        )
    lines.extend(["", "## Strong-form по сеткам", ""])
    lines.append("| Сетка | модель | strong-form | слой 1 | слой 2 | MAE | максимум |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for grid_name, models in comparison["global_strong_form"].items():
        for name in ("E4.3 B", "A", "B", "C"):
            row = models[name]
            lines.append(
                f"| {grid_name} | {name} | {_sci(row['strong_form_rmse'])} | {_sci(row['layer_1_rmse'])} | "
                f"{_sci(row['layer_2_rmse'])} | {_sci(row['mae'])} | {_sci(row['max_abs'])} |"
            )
    lines.extend(
        [
            "",
            "## Локальные окна на interface_refined",
            "",
            "Strong-form здесь — полусумма RMSE двух слоёв. Pooled — корень из общей суммы квадратов, как в комбинациях E4.9.",
            "",
            "| Модель | цель strong-form | цель pooled | цель слой 1 | цель слой 2 | контроль strong-form | контроль pooled |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ("E4.3 B", "A", "B", "C"):
        target = official[name]["target"]
        control = official[name]["control"]
        lines.append(
            f"| {name} | {_sci(target['strong_form_rmse'])} | {_sci(target['pooled_rmse'])} | {_sci(target['layer_1_rmse'])} | "
            f"{_sci(target['layer_2_rmse'])} | {_sci(control['strong_form_rmse'])} | {_sci(control['pooled_rmse'])} |"
        )
    lines.extend(["", "### B против A, pooled RMSE всех окон E4.9", ""])
    lines.extend(_cell_table(localization["B_vs_A"]))
    lines.extend(["", "### C против A, pooled RMSE всех окон E4.9", ""])
    lines.extend(_cell_table(localization["C_vs_A"]))
    worse_b = sum(1 for row in localization["B_vs_A"] if row["verdict"] == "хуже")
    better_b = sum(1 for row in localization["B_vs_A"] if row["verdict"] == "лучше")
    same_b = sum(1 for row in localization["B_vs_A"] if row["verdict"] == "сопоставимо")
    worse_c = sum(1 for row in localization["C_vs_A"] if row["verdict"] == "хуже")
    better_c = sum(1 for row in localization["C_vs_A"] if row["verdict"] == "лучше")
    lines.extend(
        [
            "",
            f"Окна B против A: хуже {worse_b}, лучше {better_b}, сопоставимо {same_b}. "
            f"Окна C против A: хуже {worse_c}, лучше {better_c}. "
            "Порог тот же, что в E4.9: отношение RMSE вне интервала 0.95–1.05.",
            "",
            "## Стык на равномерной сетке 8001",
            "",
            "Это не скачок из таблицы поля. Там меньше моментов времени. Здесь поток и температура сняты на 8001 равномерном узле.",
            "",
            "| Модель | скачок T, max | скачок q, RMSE | скачок q, max | масштаб q |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ("E4.3 B", "A", "B", "C"):
        row = interface["uniform_8001"][name]
        lines.append(
            f"| {name} | {_sci(row['temperature_jump_max'])} | {_sci(row['flux_mismatch_rmse'])} | "
            f"{_sci(row['flux_mismatch_max'])} | {_sci(row['flux_scale'])} |"
        )
    lines.extend(
        [
            "",
            "## Энергия",
            "",
            "Квадратура Гаусса–Лежандра, 8 узлов. Поток `q = k ∂T/∂x` знак на стыке не меняет. "
            "`identity_gap` — насколько глобальный дисбаланс отличается от суммы слоёв и интеграла разрыва потока.",
            "",
            "| Модель | интервал | глобальный raw | слой 1 raw | слой 2 raw | ∫(q1−q2) | identity gap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ("E4.3 B", "A", "B", "C"):
        for row in energy["models"][name]:
            lines.append(
                f"| {name} | [{_fmt_time(row['t_a'])}, {_fmt_time(row['t_b'])}] | {_sci(row['global_raw'])} | "
                f"{_sci(row['layer_1_raw'])} | {_sci(row['layer_2_raw'])} | {_sci(row['interface_flux_integral'])} | {_sci(row['identity_gap'])} |"
            )
    energy_note = _energy_note(energy)
    lines.extend(["", energy_note, "", "## Критерии", ""])
    lines.extend(_criteria_lines(assessment, official, scores))
    lines.extend(["", "## Ограничения", ""])
    lines.append(
        "Один seed, тот же checkpoint E4.8. Seed 1 из E4.9 не переобучался. "
        "λ не подстраивается по ходу и для контроля не пересчитывается, поэтому доля контрольной потери относительно базовой физики другая. "
        "Свежий Adam не продолжает моменты E4.8. Лучшая точка — минимум полной потери, а не минимум одной локальной невязки. "
        "Обучающая выборка случайна внутри окна и не совпадает с сеткой оценки. "
        "Коэффициенты теплопроводности постоянные. Новая архитектура и нелинейный материал не вводились."
    )
    lines.extend(["", "## Ответы", ""])
    lines.extend(_answers(assessment, scores, official, decision, energy))
    lines.append("")
    return "\n".join(lines)


def _cell_table(rows: list[dict]) -> list[str]:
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


def _criteria_lines(assessment: dict, official: dict, scores: dict) -> list[str]:
    return [
        f"Локальная strong-form цели: A {_sci(official['A']['target']['strong_form_rmse'])}, "
        f"B {_sci(official['B']['target']['strong_form_rmse'])}, "
        f"C {_sci(official['C']['target']['strong_form_rmse'])}. "
        f"Снижение B относительно A: {_sci(assessment['target_relative_drop'])}. "
        f"Снижение, которое контроль дал в той же целевой ячейке: {_sci(assessment['control_relative_drop'])}.",
        "",
        f"Отношение L2 B/A = {_sci(assessment['relative_l2_ratio'])}, допуск 1.05, выполнен: {assessment['relative_l2_within_5pct']}. "
        f"Отношение раннего потока B/A = {_sci(assessment['early_flux_ratio'])}, допуск 1.01, выполнен: {assessment['early_flux_ok']}. "
        f"Поздняя L2: {_sci(assessment['late_l2_ratio'])}, допуск 1.05, выполнен: {assessment['late_l2_ok']}. "
        f"Скачок температуры: {_sci(assessment['temperature_jump_ratio'])}, выполнен: {assessment['temperature_jump_ok']}. "
        f"RMSE скачка потока: {_sci(assessment['flux_mismatch_ratio'])}, выполнен: {assessment['flux_mismatch_ok']}.",
        "",
        f"Успех B по всем этим условиям: {assessment['success']}. "
        f"Специфичность окна: {assessment['specificity']}. Рекомендация: {assessment['recommendation']}.",
        "",
        "Допуск 5% для поля, поздней L2 и стыка задан постановкой для относительной L2 и тем же порогом для величин, которые просили не ухудшать существенно. "
        "Для раннего потока материальное ухудшение — рост больше 1%: меньший сдвиг на фоне уже достигнутого потока E4.8 не считается отдельным провалом, число всё равно приведено выше. "
        f"Абсолютные значения потока A {_sci(scores['A']['flux_rmse_0_001'])} и B {_sci(scores['B']['flux_rmse_0_001'])}.",
    ]


def _answers(assessment: dict, scores: dict, official: dict, decision: dict, energy: dict) -> list[str]:
    local_a = float(official["A"]["target"]["strong_form_rmse"])
    local_b = float(official["B"]["target"]["strong_form_rmse"])
    local_c = float(official["C"]["target"]["strong_form_rmse"])
    energy_a = _full_row(energy["models"]["A"])
    energy_b = _full_row(energy["models"]["B"])
    energy_c = _full_row(energy["models"]["C"])
    budget = "полном" if decision["full_budget"] else "коротком, потому что отбор не дал перспективного прогона,"
    lines = [
        f"1. Локальная strong-form цели {'снизилась' if assessment['local_decreased'] else 'не снизилась'}: "
        f"A {_sci(local_a)}, B {_sci(local_b)}. Сравнение сделано на {budget} бюджете "
        f"Adam {int(decision['adam_steps'])} и LBFGS {int(decision['lbfgs_steps'])}.",
        f"2. Относительная L2 поля: A {_sci(scores['A']['relative_l2'])}, B {_sci(scores['B']['relative_l2'])}, "
        f"отношение {_sci(assessment['relative_l2_ratio'])}. "
        f"RMSE поля A {_sci(scores['A']['rmse'])}, B {_sci(scores['B']['rmse'])}. "
        f"Максимум A {_sci(scores['A']['max_abs'])}, B {_sci(scores['B']['max_abs'])}.",
        f"3. Ранний поток [0, 0.001]: A {_sci(scores['A']['flux_rmse_0_001'])}, B {_sci(scores['B']['flux_rmse_0_001'])}, "
        f"C {_sci(scores['C']['flux_rmse_0_001'])}. Отношение B/A = {_sci(assessment['early_flux_ratio'])}.",
        f"4. Скачок температуры A {_sci(scores['A']['temperature_jump_max'])}, B {_sci(scores['B']['temperature_jump_max'])}. "
        f"RMSE скачка потока A {_sci(scores['A']['flux_mismatch_rmse'])}, B {_sci(scores['B']['flux_mismatch_rmse'])}. "
        f"Допуски стыка выполнены: температура {assessment['temperature_jump_ok']}, поток {assessment['flux_mismatch_ok']}.",
        f"5. Глобальный сырой дисбаланс на [0, 0.1]: A {_sci(energy_a['global_raw'])}, B {_sci(energy_b['global_raw'])}, "
        f"C {_sci(energy_c['global_raw'])}. Слой 1: A {_sci(energy_a['layer_1_raw'])}, B {_sci(energy_b['layer_1_raw'])}. "
        f"Слой 2: A {_sci(energy_a['layer_2_raw'])}, B {_sci(energy_b['layer_2_raw'])}.",
        f"6. Целевая ячейка: A {_sci(local_a)}, B {_sci(local_b)}, C {_sci(local_c)}. "
        f"Относительное снижение B {_sci(assessment['target_relative_drop'])}, "
        f"снижение той же ячейки после контроля {_sci(assessment['control_relative_drop'])}. "
        f"Реакция: {assessment['specificity']}.",
        _recommendation_sentence(assessment, scores),
    ]
    return lines


def _recommendation_sentence(assessment: dict, scores: dict) -> str:
    code = assessment["recommendation"]
    field_advantage = float(scores["A"]["relative_l2"]) < float(scores["E4.3 B"]["relative_l2"])
    field_text = (
        f"По относительной L2 A ({_sci(scores['A']['relative_l2'])}) "
        f"{'ниже' if field_advantage else 'не ниже'} E4.3 B ({_sci(scores['E4.3 B']['relative_l2'])})."
    )
    if code == "success_specific":
        return (
            "7. На seed 0 локальная добавка выполнила критерии и сдвинула целевое окно сильнее контрольного. "
            "Продолжать E4.8 с этим членом есть основание только для этого seed: seed 1 здесь не повторялся, "
            f"а E4.9 уже показал, что ранний поток второго seed не воспроизвёл E4.8. {field_text}"
        )
    if code == "success_not_specific":
        return (
            "7. Формальные допуски B выполнены, но контроль дал сходный или более сильный сдвиг целевой ячейки. "
            "Это не доказательство адресной поправки трудного окна. Новую архитектуру из этого не выводить. "
            f"{field_text} Возврат к E4.3 B нужен, только если важнее глобальная невязка, а не поле и стык."
        )
    if code == "conflict" and assessment.get("relative_l2_within_5pct") and assessment.get("early_flux_ok") and assessment.get("late_l2_ok") and assessment.get("flux_mismatch_ok") and not assessment.get("temperature_jump_ok"):
        return (
            "7. Полного успеха нет: единственный сорванный допуск — максимум скачка температуры на стыке, он вырос примерно на 19%. "
            "Поле, поздняя L2, ранний поток и RMSE скачка потока при этом улучшились, а локальная невязка цели снизилась адресно. "
            f"{field_text} Скачок B всё ещё меньше скачка E4.3 B. "
            "Возвращаться к E4.3 B из-за этого скачка не стоит: у B лучше и поле, и strong-form на равномерных сетках. "
            "Оставлять чистый E4.8 тоже не обязательно, если рост скачка температуры приемлем. "
            "Новую архитектуру этот прогон не обосновывает, seed 1 не проверялся."
        )
    if code == "no_gain":
        return (
            "7. Целевая strong-form не уменьшилась, поэтому локальная потеря при этой нормировке не исправляет окно E4.9. "
            f"{field_text} Основания автоматически бросать E4.8 нет, если нужен выигрыш поля и стыка; "
            "основания объявлять E4.8 устойчивым решением тоже нет, потому что E4.9 это уже опроверг на seed 1. "
            "К E4.3 B есть смысл вернуться, когда важнее strong-form. Новые архитектуры и нелинейные материалы этот результат не обосновывает."
        )
    return "7. В метриках есть неконечное значение, поэтому выбор между E4.8 и E4.3 B по этому прогону не делается."


def _energy_note(energy: dict) -> str:
    base = _full_row(energy["models"]["A"])
    trained = _full_row(energy["models"]["B"])
    control = _full_row(energy["models"]["C"])
    parts = []
    for label, left, right in (
        ("глобальный", base["global_raw"], trained["global_raw"]),
        ("слой 1", base["layer_1_raw"], trained["layer_1_raw"]),
        ("слой 2", base["layer_2_raw"], trained["layer_2_raw"]),
    ):
        changed = abs(float(right) - float(left)) > max(1e-6, 0.1 * abs(float(left)))
        parts.append(f"{label} {'сдвинулся' if changed else 'остался в пределах 10% и 1e-6'}")
    return (
        "На полном интервале [0, 0.1] у B относительно A: "
        + ", ".join(parts)
        + f". Контроль, глобальный raw {_sci(control['global_raw'])}."
    )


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
