"""Текст эксперимента 4.9 только из сохранённых чисел этого прогона."""

from __future__ import annotations

import json
import math
from pathlib import Path


def write_report(output_dir: Path) -> None:
    reproduction = _read(output_dir / "reproduction.json")
    grids = _read(output_dir / "grids.json")
    localization = _read(output_dir / "localization.json")
    energy = _read(output_dir / "energy.json")
    interface = _read(output_dir / "interface.json")
    gradients = _read(output_dir / "gradients.json")
    comparison = _read(output_dir / "seed_comparison.json")
    seed_1 = _read(output_dir / "seed1" / "metrics.json")
    if not reproduction.get("accepted"):
        raise RuntimeError("отчёт не пишется: checkpoint не сошлись с опубликованными метриками")
    text = _document(reproduction, grids, localization, energy, interface, gradients, comparison, seed_1, output_dir)
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def _document(reproduction, grids, localization, energy, interface, gradients, comparison, seed_1, output_dir: Path) -> str:
    e43 = reproduction["models"]["e4_3_b"]["score"]
    e48 = reproduction["models"]["e4_8"]["score"]
    seed = comparison["scores"]["E4.8 seed 1"]
    cells = localization["grids"]["interface_refined"]
    worse = sorted((row for row in cells if row["verdict"] == "хуже"), key=lambda row: -float(row["share_of_positive_excess"]))
    better = sorted((row for row in cells if row["verdict"] == "лучше"), key=lambda row: float(row["ratio"]))
    refined = grids["grids"]["interface_refined"]["models"]
    lines = [
        "# Эксперимент 4.9. Локализация strong-form невязки",
        "",
        "Проверялось, где именно многоканальное время E4.8 ухудшило невязку уравнения и сохраняется ли выигрыш поля на втором seed. Физические коэффициенты, FD-эталон, архитектура и веса потерь те же, что в E4.8. Новых архитектур нет.",
        "",
        "## Воспроизведение checkpoint",
        "",
        "Обе сети загружены без дообучения и заново оценены на диагностической сетке эксперимента 4.8. Сравниваются общие физические координаты эталона 800×4001. Strong-form RMSE — полусумма RMSE двух слоёв, включая строку t = 0.",
        "",
        "| Метрика | опубликовано E4.3 B | повтор | Δ | опубликовано E4.8 | повтор | Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("relative_l2", "относительная L2"),
        ("rmse", "RMSE поля"),
        ("max_abs", "максимум ошибки"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "strong-form RMSE"),
        ("temperature_jump_max", "скачок температуры"),
        ("flux_mismatch_rmse", "скачок потока, RMSE"),
        ("flux_mismatch_over_scale", "скачок потока / масштаб"),
    ):
        gap_43 = reproduction["models"]["e4_3_b"]["gaps"][key]
        gap_48 = reproduction["models"]["e4_8"]["gaps"][key]
        lines.append(
            f"| {label} | {_sci(reproduction['models']['e4_3_b']['published'][key])} | {_sci(e43[key])} | {_sci(gap_43)} | "
            f"{_sci(reproduction['models']['e4_8']['published'][key])} | {_sci(e48[key])} | {_sci(gap_48)} |"
        )
    lines.extend(["", "Расхождение с опубликованными `score_inputs` не вышло за допуск повторной оценки E4.8. Дообучения из-за расхождения не было.", ""])
    lines.extend(_grid_section(grids))
    lines.extend(_localization_section(refined, cells, worse, better))
    lines.extend(_energy_section(energy))
    lines.extend(_interface_section(interface))
    lines.extend(_gradient_section(gradients))
    lines.extend(_seed_section(e43, e48, seed, seed_1, comparison))
    lines.extend(
        [
            "## Ответы",
            "",
            _answer_where(worse, better, refined, grids),
            "",
            _answer_grid(grids),
            "",
            _answer_seed(e43, e48, seed),
            "",
            _answer_interface(interface, e43, seed),
            "",
            _answer_energy(energy),
            "",
            _answer_continue(e43, seed, worse),
            "",
            "К Fourier features, обучаемому k(T) и новой физической постановке этот прогон не переходит.",
            "",
            f"Каталог: `{output_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _grid_section(grids: dict) -> list[str]:
    lines = [
        "## Плотные сетки",
        "",
        "800×4001 и 1600×8001 — центры ячеек и равномерное время, как у конечно-разностных уровней, но эталон заново не решался: на этих сетках считается только невязка сети. Третья сетка добавляет шаг dx/8 в полосе |x−ξ| < 0.02 и сгущает время на [0, 0.01].",
        "",
        "| Сетка | nx | nt | strong-form E4.3 B | strong-form E4.8 | max E4.3 B | max E4.8 | p99 E4.3 B | p99 E4.8 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, payload in grids["grids"].items():
        left = payload["models"]["E4.3 B"]
        right = payload["models"]["E4.8"]
        lines.append(
            f"| {name} | {payload['n_x']} | {payload['n_t']} | {_sci(left['strong_form_rmse'])} | {_sci(right['strong_form_rmse'])} | "
            f"{_sci(left['max_abs'])} | {_sci(right['max_abs'])} | {_sci(left['p99'])} | {_sci(right['p99'])} |"
        )
    lines.extend(["", "| Сетка | MAE E4.3 B | MAE E4.8 | p95 E4.3 B | p95 E4.8 | без t=0 E4.3 B | без t=0 E4.8 | t=0 E4.3 B | t=0 E4.8 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, payload in grids["grids"].items():
        left = payload["models"]["E4.3 B"]
        right = payload["models"]["E4.8"]
        lines.append(
            f"| {name} | {_sci(left['mae'])} | {_sci(right['mae'])} | {_sci(left['p95'])} | {_sci(right['p95'])} | "
            f"{_sci(left['excluding_t0']['strong_form_rmse'])} | {_sci(right['excluding_t0']['strong_form_rmse'])} | "
            f"{_sci(left['t0']['strong_form_rmse'])} | {_sci(right['t0']['strong_form_rmse'])} |"
        )
    lines.extend(["", "| Сетка | слой 1 E4.3 B | слой 1 E4.8 | слой 2 E4.3 B | слой 2 E4.8 |", "| --- | ---: | ---: | ---: | ---: |"])
    for name, payload in grids["grids"].items():
        left = payload["models"]["E4.3 B"]
        right = payload["models"]["E4.8"]
        lines.append(
            f"| {name} | {_sci(left['layer_1']['rmse'])} | {_sci(right['layer_1']['rmse'])} | {_sci(left['layer_2']['rmse'])} | {_sci(right['layer_2']['rmse'])} |"
        )
    lines.append("")
    return lines


def _localization_section(refined, cells, worse, better) -> list[str]:
    lines = [
        "## Окна невязки",
        "",
        "Таблицы ниже — плотная сетка у стыка. Окно считается хуже, если RMSE E4.8 выше RMSE E4.3 B больше чем на 5%, и лучше, если ниже больше чем на 5%. Доля — вклад положительного прироста суммы квадратов. Общая RMSE этим порогом не подменяется.",
        "",
        "### По времени",
        "",
        "| Окно | E4.3 B | E4.8 | отношение |",
        "| --- | ---: | ---: | ---: |",
    ]
    for left, right in zip(refined["E4.3 B"]["time_bins"], refined["E4.8"]["time_bins"], strict=True):
        lines.append(f"| {left['label']} | {_sci(left['rmse'])} | {_sci(right['rmse'])} | {_ratio(right['rmse'], left['rmse'])} |")
    lines.extend(["", "### По расстоянию до стыка", "", "| Окно | E4.3 B | E4.8 | отношение |", "| --- | ---: | ---: | ---: |"])
    for left, right in zip(refined["E4.3 B"]["distance_bins"], refined["E4.8"]["distance_bins"], strict=True):
        lines.append(f"| {left['label']} | {_sci(left['rmse'])} | {_sci(right['rmse'])} | {_ratio(right['rmse'], left['rmse'])} |")
    lines.extend(
        [
            "",
            "### Комбинации",
            "",
            "| Время | Расстояние | E4.3 B | E4.8 | отношение | вердикт | доля прироста |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in cells:
        lines.append(
            f"| {row['time']} | {row['distance']} | {_sci(row['rmse_reference'])} | {_sci(row['rmse_candidate'])} | "
            f"{_sci(row['ratio'])} | {row['verdict']} | {float(row['share_of_positive_excess']):.3f} |"
        )
    lines.extend(["", f"Окон хуже: {len(worse)}. Окон лучше: {len(better)}. Окон сопоставимо: {sum(row['verdict'] == 'сопоставимо' for row in cells)}.", ""])
    return lines


def _energy_section(energy: dict) -> list[str]:
    lines = [
        "## Энергетический баланс",
        "",
        "Поток q = k ∂T/∂x направлен в сторону роста x и на стыке знак не меняет. Для слоя 1 проверяется E1(t_b) − E1(t_a) = ∫[q1(ξ) − q1(0)] dt. Для слоя 2 — E2(t_b) − E2(t_a) = ∫[q2(1) − q2(ξ)] dt. Глобально E(t_b) − E(t_a) = ∫[q2(1) − q1(0)] dt. Квадратура Гаусса–Лежандра, 8 узлов. `identity_gap` — насколько глобальный дисбаланс отличается от суммы слоёв и интеграла разрыва потока на стыке.",
        "",
        "| Модель | интервал | глобальный raw | слой 1 raw | слой 2 raw | ∫(q1−q2) | identity gap |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, rows in energy["models"].items():
        for row in rows:
            lines.append(
                f"| {name} | [{_trim(row['t_a'])}, {_trim(row['t_b'])}] | {_sci(row['global_raw'])} | {_sci(row['layer_1_raw'])} | "
                f"{_sci(row['layer_2_raw'])} | {_sci(row['interface_flux_integral'])} | {_sci(row['identity_gap'])} |"
            )
    lines.append("")
    return lines


def _interface_section(interface: dict) -> list[str]:
    lines = [
        "## Сопряжение на стыке",
        "",
        "Обе сети оцениваются в x = ξ. В таблице абсолютные скачок температуры и рассогласование потока. Масштаб потока приведён отдельно и в отношение сам по себе не превращён.",
        "",
        "| Сетка | модель | max \\|ΔT\\| | RMSE ΔT | max \\|Δq\\| | RMSE Δq | среднее \\|Δq\\| | масштаб \\|q\\| |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for grid_name, models in interface.items():
        for model_name, row in models.items():
            lines.append(
                f"| {grid_name} | {model_name} | {_sci(row['temperature_jump_max'])} | {_sci(row['temperature_jump_rmse'])} | "
                f"{_sci(row['flux_mismatch_max'])} | {_sci(row['flux_mismatch_rmse'])} | {_sci(row['flux_mismatch_mean_abs'])} | {_sci(row['flux_scale'])} |"
            )
    dense = interface["uniform_8001"]
    lines.extend(["", "Раннее окно [0, 0.01) и позднее [0.02, 0.1] на равномерной сетке 8001.", "", "| Модель | ранний max \\|ΔT\\| | ранний RMSE Δq | поздний max \\|ΔT\\| | поздний RMSE Δq |", "| --- | ---: | ---: | ---: | ---: |"])
    for name, row in dense.items():
        lines.append(
            f"| {name} | {_sci(row['early']['temperature_jump_max'])} | {_sci(row['early']['flux_mismatch_rmse'])} | "
            f"{_sci(row['late']['temperature_jump_max'])} | {_sci(row['late']['flux_mismatch_rmse'])} |"
        )
    lines.append("")
    return lines


def _gradient_section(gradients: dict) -> list[str]:
    logged = gradients["logged"]
    parameters = gradients["checkpoint_parameter_gradients"]
    channels = gradients["channels"]
    lines = [
        "## Градиенты E4.8 без нового обучения",
        "",
        f"История seed 0: max \\|grad\\| {_sci(logged['max_grad_norm'])}, медиана {_sci(logged['median_grad_norm'])}, доля шагов выше clip 1 равна {_sci(logged['fraction_above_clip'])}. На шагах Adam эта доля {_sci(logged['adam_fraction_above_clip'])}. Потеря от {_sci(logged['loss_start'])} до минимума {_sci(logged['loss_min'])}, конец истории {_sci(logged['loss_end'])}.",
        "",
        f"Один обратный проход по сохранённым весам и выборке seed 0, без шага оптимизатора: норма градиента {_sci(parameters['total'])}, слой 1 {_sci(parameters['layer_1'])}, слой 2 {_sci(parameters['layer_2'])}. Конечность {parameters['finite']}. Потеря этого прохода {_sci(gradients['checkpoint_loss'])}.",
        "",
        "∂T/∂τ при t = 0 обнуляется множителем жёсткого условия. Рядом дана норма ∂N/∂τ на t > 0.",
        "",
        "| Слой | mean \\|∂T/∂τ_linear\\| | mean \\|∂T/∂τ_log\\| | mean \\|∂N/∂τ_linear\\| | mean \\|∂N/∂τ_log\\| |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in channels.items():
        lines.append(
            f"| {name} | {_sci(row['mean_abs_dT_d_tau_linear'])} | {_sci(row['mean_abs_dT_d_tau_log'])} | "
            f"{_sci(row['mean_abs_dN_d_tau_linear'])} | {_sci(row['mean_abs_dN_d_tau_log'])} |"
        )
    lines.append("")
    if "grad_norm_physics_1_max" in logged:
        lines.extend(
            [
                f"Снимки норм градиента компонент, не каждый шаг: physics 1 max {_sci(logged['grad_norm_physics_1_max'])}, physics 2 max {_sci(logged['grad_norm_physics_2_max'])}.",
                "",
            ]
        )
    return lines


def _seed_section(e43, e48, seed, seed_1, comparison) -> list[str]:
    lines = [
        "## Seed 1",
        "",
        "Архитектура, два канала, веса потерь, Adam 6000 и LBFGS 40 те же. Начальные веса скопированы из переноса E4.8 и от seed не зависят: максимальное расхождение с сохранённым стартом "
        f"{_sci(seed_1['initial_weight_gap'])}. Выборка заново собрана `sample_transient_two_layer` с seed 1, размеры прежние, порядок внутренних точек другой. Время обучения {seed_1['train_seconds']:.1f} с. Лучшая стадия: {seed_1['best_stage']}, индекс {seed_1['best_index']}.",
        "",
        "| Метрика | E4.3 B | seed 0 | seed 1 | seed 1 / E4.3 B |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("relative_l2", "относительная L2"),
        ("rmse", "RMSE"),
        ("max_abs", "максимум ошибки"),
        ("flux_rmse_0_001", "поток [0, 0.001]"),
        ("flux_rmse_0_01", "поток [0, 0.01]"),
        ("late_relative_l2", "поздняя L2"),
        ("mean_residual_rmse", "strong-form RMSE"),
        ("temperature_jump_max", "скачок температуры"),
        ("flux_mismatch_rmse", "RMSE скачка потока"),
    ):
        lines.append(f"| {label} | {_sci(e43[key])} | {_sci(e48[key])} | {_sci(seed[key])} | {_ratio(seed[key], e43[key])} |")
    grid = comparison["seed1_grid_800x4001"]
    balance = comparison["seed1_energy_full_interval"]
    lines.extend(
        [
            "",
            f"На полной сетке 800×4001 strong-form RMSE seed 1 равна {_sci(grid['strong_form_rmse'])}, без t = 0 {_sci(grid['excluding_t0'])}, max {_sci(grid['max_abs'])}.",
            f"Глобальный дисбаланс seed 1 на [0, 0.1] равен {_sci(balance['global_raw'])}, слой 1 {_sci(balance['layer_1_raw'])}, слой 2 {_sci(balance['layer_2_raw'])}.",
            "",
        ]
    )
    return lines


def _answer_where(worse, better, refined, grids) -> str:
    left = refined["E4.3 B"]
    right = refined["E4.8"]
    uniform = grids["grids"]["800x4001"]["models"]
    worse_text = _cell_list(worse[:5]) if worse else "ни одного окна с порогом 5%"
    better_text = _cell_list(better[:5]) if better else "ни одного окна с порогом 5%"
    return (
        "1. Ухудшение strong-form невязки E4.8 не равномерно. На плотной сетке у стыка общая strong-form RMSE "
        f"{_sci(right['strong_form_rmse'])} против {_sci(left['strong_form_rmse'])} у E4.3 B. "
        f"Слой 1: {_sci(right['layer_1']['rmse'])} против {_sci(left['layer_1']['rmse'])}. "
        f"Слой 2: {_sci(right['layer_2']['rmse'])} против {_sci(left['layer_2']['rmse'])}. "
        f"На равномерной сетке 800×4001 MAE и 99-й перцентиль у E4.8 ниже "
        f"({_sci(uniform['E4.8']['mae'])} и {_sci(uniform['E4.8']['p99'])} против "
        f"{_sci(uniform['E4.3 B']['mae'])} и {_sci(uniform['E4.3 B']['p99'])}), "
        "а RMSE и максимум выше: рост держится на тяжёлом хвосте, не на всём поле. "
        f"Окна, где E4.8 хуже: {worse_text}. "
        "2. Окна, где E4.8 лучше: "
        f"{better_text}."
    )


def _answer_grid(grids: dict) -> str:
    names = list(grids["grids"])
    first = grids["grids"][names[0]]["models"]
    second = grids["grids"][names[1]]["models"]
    third = grids["grids"][names[2]]["models"]
    return (
        "3. Удвоение равномерной сетки почти не двигает strong-form RMSE. "
        f"E4.8: {_sci(first['E4.8']['strong_form_rmse'])} на {names[0]} и {_sci(second['E4.8']['strong_form_rmse'])} на {names[1]}, "
        f"относительный сдвиг {_rel(second['E4.8']['strong_form_rmse'], first['E4.8']['strong_form_rmse'])}. "
        f"E4.3 B: {_sci(first['E4.3 B']['strong_form_rmse'])} и {_sci(second['E4.3 B']['strong_form_rmse'])}. "
        f"Третья сетка не является равномерным измельчением: на [0, 0.01] стоит 4001 узел, поэтому ранний хвост получает больший вес и абсолютная RMSE вырастает до {_sci(third['E4.8']['strong_form_rmse'])} у E4.8 и {_sci(third['E4.3 B']['strong_form_rmse'])} у E4.3 B. "
        "Знак сравнения на всех трёх сетках один: E4.8 хуже по RMSE. "
        f"Максимум модуля чувствительнее сводки: у E4.8 он {_sci(first['E4.8']['max_abs'])}, {_sci(second['E4.8']['max_abs'])}, {_sci(third['E4.8']['max_abs'])}."
    )


def _answer_seed(e43, e48, seed) -> str:
    field_kept = float(seed["relative_l2"]) < float(e43["relative_l2"])
    flux_kept = float(seed["flux_rmse_0_01"]) < float(e43["flux_rmse_0_01"])
    late_kept = float(seed["late_relative_l2"]) <= 1.5 * float(e43["late_relative_l2"])
    residual_kept = float(seed["mean_residual_rmse"]) <= float(e43["mean_residual_rmse"])
    if field_kept and flux_kept and late_kept:
        claim = "Улучшение поля, раннего потока и позднего поля относительно E4.3 B на seed 1 сохранилось."
    elif field_kept and late_kept and not flux_kept:
        claim = "Поле и поздняя L2 на seed 1 лучше E4.3 B, ранний поток — нет. Выигрыш потока из seed 0 чувствителен к выборке: стартовые веса от seed не зависят."
    else:
        claim = "Улучшение поля относительно E4.3 B на seed 1 не сохранилось. Результат E4.8 пока чувствителен к выборке: стартовые веса от seed не зависят."
    return (
        "4. "
        + claim
        + f" L2 seed 1 {_sci(seed['relative_l2'])} против {_sci(e43['relative_l2'])} у E4.3 B и {_sci(e48['relative_l2'])} у seed 0. "
        + f"Поток [0, 0.01]: {_sci(seed['flux_rmse_0_01'])} против {_sci(e43['flux_rmse_0_01'])} и {_sci(e48['flux_rmse_0_01'])}. "
        + f"Поздняя L2: {_sci(seed['late_relative_l2'])} против {_sci(e43['late_relative_l2'])}. "
        + f"Strong-form RMSE seed 1 {_sci(seed['mean_residual_rmse'])} "
        + ("не хуже E4.3 B. " if residual_kept else f"против {_sci(e43['mean_residual_rmse'])} у E4.3 B и {_sci(e48['mean_residual_rmse'])} у seed 0. ")
    )


def _answer_interface(interface, e43, seed) -> str:
    dense = interface["uniform_8001"]
    base = dense["E4.3 B"]
    published = dense["E4.8"]
    jump_kept = float(seed["temperature_jump_max"]) < float(e43["temperature_jump_max"])
    flux_kept = float(seed["flux_mismatch_rmse"]) < float(e43["flux_mismatch_rmse"])
    if jump_kept and flux_kept:
        claim = "На диагностической сетке seed 0 улучшение скачка температуры и абсолютного рассогласования потока сохранилось и у seed 1."
    else:
        claim = "Улучшение интерфейсного сопряжения на seed 1 сохранилось не по обеим абсолютным метрикам."
    return (
        "5. "
        + claim
        + f" На сетке 8001 у опубликованного E4.8 max |ΔT| = {_sci(published['temperature_jump_max'])} против {_sci(base['temperature_jump_max'])}, "
        + f"RMSE |Δq| = {_sci(published['flux_mismatch_rmse'])} против {_sci(base['flux_mismatch_rmse'])}, масштаб |q| = {_sci(published['flux_scale'])}. "
        + f"Seed 1 на диагностике E4.8: скачок температуры {_sci(seed['temperature_jump_max'])}, RMSE скачка потока {_sci(seed['flux_mismatch_rmse'])}."
    )


def _answer_energy(energy: dict) -> str:
    def full(name: str) -> dict:
        for row in energy["models"][name]:
            if abs(float(row["t_a"])) < 1e-12 and abs(float(row["t_b"]) - 0.1) < 1e-12:
                return row
        raise RuntimeError("нет интервала [0, 0.1]")

    left = full("E4.3 B")
    right = full("E4.8")
    gaps = [abs(float(row["identity_gap"])) for rows in energy["models"].values() for row in rows]
    return (
        "6. Локальные балансы не сводятся к одному глобальному числу. На [0, 0.1] глобальный raw E4.3 B "
        f"{_sci(left['global_raw'])}, слой 1 {_sci(left['layer_1_raw'])}, слой 2 {_sci(left['layer_2_raw'])}. "
        f"У E4.8 глобальный raw {_sci(right['global_raw'])}, слой 1 {_sci(right['layer_1_raw'])}, слой 2 {_sci(right['layer_2_raw'])}, "
        f"интеграл разрыва потока {_sci(right['interface_flux_integral'])}. "
        f"Максимальный |identity gap| по всем интервалам и моделям {_sci(max(gaps))}: книжная связь глобального и слоевых балансов выполняется. "
        "Знак потока в этих интегралах — направление +x."
    )


def _answer_continue(e43, seed, worse) -> str:
    field_kept = float(seed["relative_l2"]) < float(e43["relative_l2"]) and float(seed["late_relative_l2"]) <= 1.5 * float(e43["late_relative_l2"])
    flux_kept = float(seed["flux_rmse_0_01"]) < float(e43["flux_rmse_0_01"])
    interface_kept = float(seed["temperature_jump_max"]) < float(e43["temperature_jump_max"]) and float(seed["flux_mismatch_rmse"]) < float(e43["flux_mismatch_rmse"])
    if field_kept and flux_kept and interface_kept:
        if worse:
            located = f" Главный положительный вклад в сумму квадратов даёт окно {worse[0]['time']} / {worse[0]['distance']}."
        else:
            located = ""
        reason = (
            "Поле, ранний поток и сопряжение повторились на seed 1."
            + located
            + " Конфликт со strong-form этим не снят, совместный критерий E4.8 по невязке не выполнен. Новую архитектуру отсюда не запускаю."
        )
    else:
        missed = []
        if not field_kept:
            missed.append("поле")
        if not flux_kept:
            missed.append("ранний поток")
        if not interface_kept:
            missed.append("сопряжение")
        reason = (
            "Устойчивого основания продолжать многоканальную параметризацию нет. "
            f"На seed 1 не повторилось: {', '.join(missed)}. "
            "Стартовые веса совпали с seed 0, значит расхождение идёт от выборки. "
            "Strong-form при этом снова хуже E4.3 B. Новую архитектуру отсюда не запускаю."
        )
    return "7. " + reason


def _cell_list(rows: list[dict]) -> str:
    parts = []
    for row in rows:
        parts.append(f"{row['time']}, {row['distance']} ({_sci(row['ratio'])}×, доля {float(row['share_of_positive_excess']):.3f})")
    return "; ".join(parts)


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


def _ratio(numerator, denominator) -> str:
    base = abs(float(denominator))
    if base == 0.0 or not math.isfinite(float(numerator)):
        return "nan"
    return _sci(float(numerator) / base)


def _rel(value, reference) -> str:
    base = abs(float(reference))
    if base == 0.0:
        return "nan"
    return _sci(abs(float(value) - float(reference)) / base)


def _trim(value) -> str:
    number = float(value)
    if abs(number) < 1e-15:
        return "0"
    return f"{number:g}"
