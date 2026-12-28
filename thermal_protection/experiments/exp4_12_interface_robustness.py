"""Эксперимент 4.12: устойчивость E4.11 B и D к базовой коллокации.

A повторяет температурный член E4.11 B, B — оба члена E4.11 D. Оба стартуют
с checkpoint E4.10 B и не продолжают друг друга. Seed 0 — уже выполненный
E4.11. Меняются только внутренние точки базовой выборки. Локальный член,
дополнительная интерфейсная сетка и коэффициенты заморожены.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.interface_times import (
    N_EARLY,
    N_LATE,
    load_interface_sample,
    sample_interface_times,
)
from thermal_protection.collocation.local_band import TARGET_BAND, sample_local_band
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.interface_robustness import (
    STABILITY_RATIO,
    choose_checkpoint,
    compare_means,
    nonlinear_conductivity_ready,
    shift_from_control,
    strong_form_status,
    summarize_values,
    tighter_variant,
    verdict_counts,
)
from thermal_protection.evaluation.local_physics import CONTROL_CELL, TARGET_CELL, region_stats
from thermal_protection.evaluation.residual_localization import (
    compare_cells,
    interface_coupling,
    interface_refined_axes,
    layer_balance_rows,
    scan_models,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.experiments.exp4_10_local_physics import N_LOCAL, _fresh_pair, _load_points
from thermal_protection.experiments.exp4_11_interface_recovery import (
    FULL_ADAM_STEPS,
    FULL_LBFGS_STEPS,
    FULL_LOG_EVERY,
    _checkpoint_state,
    _pair_fingerprint,
    _tensor_hash,
)
from thermal_protection.experiments.exp4_11_report import _fmt_time
from thermal_protection.experiments.exp4_12_report import (
    DIAGNOSTIC_JUMP_LABELS,
    ENERGY_LABELS,
    FIELD_LABELS,
    FLUX_LABELS,
    GRID_LABELS,
    UNIFORM_LABELS,
    WINDOW_LABELS,
    WINDOW_METRIC_LABELS,
    write_report,
)
from thermal_protection.experiments.exp4_9_residual_localization import (
    BATCH_FIELDS,
    _e48_dir,
    _load_batch,
    _load_reference,
    _save_batch,
    _score_pair,
)
from thermal_protection.experiments.exp4_two_layer_transient import N_BOUNDARY, N_INITIAL, N_INTERFACE, N_INTERIOR
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.interface_recovery import CLIP_NORM, train_interface_recovery
from thermal_protection.training.local_physics import state_fingerprint
from thermal_protection.visualization.interface_robustness import save_history_overlay, save_seed_spread

SEEDS = (0, 1, 2)
NEW_SEEDS = (1, 2)
GRID_NAMES = ("800x4001", "1600x8001", "interface_refined")
ENERGY_KEYS = ("global_raw", "layer_1_raw", "layer_2_raw", "interface_flux_integral", "identity_gap")
LETTERS = {"temperature": "A", "both": "B", "control": "C"}
STABILITY_KEYS = (
    ("field", "relative_l2"),
    ("field", "rmse"),
    ("field", "mae"),
    ("field", "max_abs"),
    ("field", "late_relative_l2"),
    ("field", "flux_rmse_0_001"),
    ("field", "flux_rmse_0_01"),
    ("field", "flux_rmse_0_01_to_0_1"),
    ("field", "temperature_jump_max"),
    ("field", "temperature_jump_rmse"),
    ("field", "flux_mismatch_max"),
    ("field", "flux_mismatch_rmse"),
    ("uniform_interface", "temperature_jump_max"),
    ("uniform_interface", "temperature_jump_rmse"),
    ("uniform_interface", "flux_mismatch_max"),
    ("uniform_interface", "flux_mismatch_rmse"),
    ("uniform_interface", "flux_mismatch_mean_abs"),
)


def main() -> None:
    arguments = _parse_args()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    problem = TwoLayerTransient()
    if arguments.phase in {"all", "prepare"}:
        _prepare(problem, output_dir)
    if arguments.phase in {"all", "train"}:
        _require_cuda()
        _train(problem, output_dir, arguments.force)
    if arguments.phase in {"all", "evaluate"}:
        _require_cuda()
        _evaluate(problem, output_dir, arguments.force)
    if arguments.phase in {"all", "report"}:
        _report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.12")
    parser.add_argument("--phase", default="all", choices=("all", "prepare", "train", "evaluate", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _prepare(problem: TwoLayerTransient, output_dir: Path) -> None:
    _assert_problem(problem)
    _assert_trainer_has_no_reference()
    config = _frozen_config()
    batches = {}
    checksums = {}
    for seed in SEEDS:
        batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, seed, torch.device("cpu"))
        directory = output_dir / "points" / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        _save_batch(batch, directory / "collocation.pt")
        batches[seed] = batch
        checksums[seed] = _batch_checksums(batch)
    _assert_seed_protocol(batches, checksums)
    interface = sample_interface_times(problem, N_EARLY, N_LATE, device=torch.device("cpu"))
    stored_interface = load_interface_sample(_e411_dir() / "points_interface.pt", torch.device("cpu"), problem)
    interface_matches = torch.equal(interface.t.detach(), stored_interface.t.detach()) and torch.equal(
        interface.x.detach(), stored_interface.x.detach()
    )
    if not interface_matches:
        raise RuntimeError("дополнительная интерфейсная сетка не совпала с файлом E4.11")
    if _tensor_hash(interface.t) != config["interface_time_hash"] or _tensor_hash(interface.x) != config["interface_x_hash"]:
        raise RuntimeError("хеш интерфейсной сетки не совпал с config E4.11")
    local = sample_local_band(problem, TARGET_BAND, N_LOCAL, 0, torch.device("cpu"))
    stored_local = _load_points(_e410_dir() / "points_target.pt", torch.device("cpu"), TARGET_BAND)
    local_matches = all(torch.equal(getattr(local, name).detach(), getattr(stored_local, name).detach()) for name in ("x_1", "t_1", "x_2", "t_2"))
    if not local_matches:
        raise RuntimeError("локальные точки не совпали с файлом E4.10")
    if _tensor_hash(stored_local.x_1) != config["local_x_hash"]:
        raise RuntimeError("хеш локальных точек не совпал с прогоном E4.11")
    frozen_hashes = {
        "local_x": _tensor_hash(stored_local.x_1),
        "interface_t": _tensor_hash(interface.t),
        "interface_x": _tensor_hash(interface.x),
    }
    for seed in SEEDS:
        checksums[seed].update(frozen_hashes)
    shutil.copy2(_e411_dir() / "points_interface.pt", output_dir / "points" / "interface.pt")
    shutil.copy2(_e410_dir() / "points_target.pt", output_dir / "points" / "local_target.pt")
    start = _state_pair_fingerprint(_checkpoint_state())
    if start != config["start_fingerprint"]:
        raise RuntimeError("fingerprint E4.10 B не совпал с записанным стартом E4.11")
    _write_json(
        output_dir / "samples.json",
        {
            "seeds": list(SEEDS),
            "new_seeds": list(NEW_SEEDS),
            "seed0_matches_e48": True,
            "local_matches_seed0": True,
            "interface_matches_e411": True,
            "linspace_identical": True,
            "interior_depends_on_seed": True,
            "per_seed": {str(seed): checksums[seed] for seed in SEEDS},
            "what_changes": "внутренние x и t обоих слоёв и их порядок",
            "what_stays": "linspace торцов, начального слоя и базового стыка; локальные точки E4.10; дополнительная интерфейсная сетка E4.11",
        },
    )
    _write_json(output_dir / "config.json", config)
    _copy_published_runs(output_dir, start)
    print("подготовка 4.12 записана", flush=True)


def _train(problem: TwoLayerTransient, output_dir: Path, force: bool) -> None:
    _require(output_dir / "config.json")
    _require(output_dir / "samples.json")
    config = _read_json(output_dir / "config.json")
    device = torch.device("cuda")
    points = _load_points(output_dir / "points" / "local_target.pt", device, TARGET_BAND)
    sample = load_interface_sample(output_dir / "points" / "interface.pt", device, problem)
    if not sample.x.requires_grad:
        raise RuntimeError("интерфейсный поток требует autograd по x")
    weights = {key: float(value) for key, value in config["weights"].items()}
    for seed in NEW_SEEDS:
        batch = _load_batch(output_dir / "points" / f"seed_{seed}" / "collocation.pt", device)
        expected = _read_json(output_dir / "samples.json")["per_seed"][str(seed)]
        current = _batch_checksums(batch)
        if current["base_x"] != expected["base_x"] or current["base_t"] != expected["base_t"]:
            raise RuntimeError(f"выборка seed {seed} не совпала с подготовленным файлом")
        for variant in ("temperature", "both"):
            directory = output_dir / variant / f"seed_{seed}"
            if (directory / "train.json").is_file() and (directory / "checkpoint.pt").is_file() and not force:
                print(f"{variant} seed {seed} уже обучен", flush=True)
                continue
            coefficients = config[variant]
            _run_one(
                problem,
                device,
                batch,
                points,
                sample,
                weights,
                config,
                coefficients,
                seed,
                variant,
                directory,
            )
            torch.cuda.empty_cache()


def _run_one(problem, device, batch, points, sample, weights, config, coefficients, seed: int, variant: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    checksums = {
        **_batch_checksums(batch),
        "local_x": _tensor_hash(points.x_1),
        "interface_t": _tensor_hash(sample.t),
        "interface_x": _tensor_hash(sample.x),
    }
    if checksums["interface_t"] != config["interface_time_hash"] or checksums["local_x"] != config["local_x_hash"]:
        raise RuntimeError("замороженные точки стыка или локальной области изменились")
    model_1, model_2 = _fresh_pair(problem, device, _checkpoint_state())
    start = _pair_fingerprint(model_1, model_2)
    if start != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с E4.10 B")
    set_seed(seed)
    print(f"старт {variant} seed {seed}, Adam {FULL_ADAM_STEPS}, LBFGS {FULL_LBFGS_STEPS}", flush=True)
    started = time.perf_counter()
    trained = train_interface_recovery(
        model_1,
        model_2,
        batch,
        points,
        sample,
        problem,
        weights,
        float(config["lambda_local"]),
        float(coefficients["lambda_temperature"]),
        float(coefficients["lambda_flux"]),
        adam_epochs=FULL_ADAM_STEPS,
        adam_lr=float(config["adam_lr"]),
        lbfgs_steps=FULL_LBFGS_STEPS,
        log_every=FULL_LOG_EVERY,
        include_initial=False,
    )
    seconds = time.perf_counter() - started
    if _tensor_hash(batch.x_interior_1) != checksums["base_x"] or _tensor_hash(sample.t) != checksums["interface_t"]:
        raise RuntimeError("обучение изменило координаты")
    if not trained.finite:
        raise RuntimeError(f"{variant} seed {seed} получил неконечную историю")
    final = state_fingerprint(trained.best_state[0]) + ":" + state_fingerprint(trained.best_state[1])
    payload = {
        "variant": variant,
        "letter": LETTERS[variant],
        "seed": seed,
        "source": "новый прогон",
        "start_fingerprint": start,
        "final_fingerprint": final,
        "adam_moments_loaded": False,
        "optimizer": "новый Adam и новый LBFGS; моменты E4.10 не загружаются",
        "seed_fixed_before_training": seed,
        "train_seconds": seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "best_total": trained.best_total,
        "opening": trained.opening,
        "finite": True,
        "lbfgs_error": trained.lbfgs_error,
        "checksums": checksums,
        "coefficients": coefficients,
    }
    _write_json(directory / "train.json", payload)
    _write_json(directory / "config.json", {"variant": variant, "seed": seed, **coefficients, "adam_moments_loaded": False})
    np.savez_compressed(directory / "history.npz", **trained.history.as_arrays())
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "final_model_layer_1": trained.final_state[0],
            "final_model_layer_2": trained.final_state[1],
            "variant": variant,
            "seed": seed,
            "start_fingerprint": start,
            "final_fingerprint": final,
            "adam_moments_loaded": False,
        },
        directory / "checkpoint.pt",
    )
    print(f"{variant} seed {seed}: лучший {trained.best_stage} {trained.best_index}, {seconds:.1f} с", flush=True)


def _evaluate(problem: TwoLayerTransient, output_dir: Path, force: bool) -> None:
    _require(output_dir / "config.json")
    published = _published_tables()
    _transplant_published(output_dir, published, force)
    device = torch.device("cuda")
    reference = _load_reference(problem)
    control_cells = published["grids"]["interface_refined"]["models"]["A"]["cells"]
    axes = _axes(problem)
    for seed in NEW_SEEDS:
        for variant in ("temperature", "both"):
            directory = output_dir / variant / f"seed_{seed}"
            target = directory / "metrics.json"
            if target.is_file() and not force:
                print(f"оценка {variant} seed {seed} уже есть", flush=True)
                continue
            _require(directory / "checkpoint.pt")
            _require(directory / "train.json")
            print(f"оценка {variant} seed {seed}", flush=True)
            bundle = _evaluate_checkpoint(
                problem,
                device,
                reference,
                directory / "checkpoint.pt",
                _read_json(directory / "train.json"),
                axes,
                control_cells,
            )
            _write_json(target, bundle)
            torch.cuda.empty_cache()


def _evaluate_checkpoint(problem, device, reference, checkpoint: Path, train: dict, axes, control_cells) -> dict:
    model_1, model_2 = _fresh_pair(problem, device, torch.load(checkpoint, map_location="cpu", weights_only=False))
    model_1.eval()
    model_2.eval()
    final = _pair_fingerprint(model_1, model_2)
    if final != train["final_fingerprint"]:
        raise RuntimeError("checkpoint не совпал с fingerprint лучшей точки")
    field = _score_pair(model_1, model_2, problem, reference, device)
    _require_mapping_finite(field, "поле")
    grids = {}
    refined_cells = None
    for name, (x_axis, time_axis) in axes.items():
        started = time.perf_counter()
        summary = scan_models(model_1, model_2, problem, x_axis, time_axis, device)
        print(f"  {name}: strong-form {float(summary['strong_form_rmse']):.6e}, {time.perf_counter() - started:.1f} с", flush=True)
        grids[name] = _grid_brief(summary)
        if name == "interface_refined":
            refined_cells = summary["cells"]
            regions = {
                "target": region_stats(summary, TARGET_CELL[0], TARGET_CELL[1]),
                "control": region_stats(summary, CONTROL_CELL[0], CONTROL_CELL[1]),
            }
    if refined_cells is None:
        raise RuntimeError("нет ячеек interface_refined")
    coupling = interface_coupling(model_1, model_2, problem, uniform_times(8001, problem.t_min, problem.t_final), device)
    energy = layer_balance_rows(model_1, model_2, problem, device, order=8)
    localization = compare_cells(control_cells, refined_cells)
    _require_mapping_finite(grids, "сетки")
    _require_mapping_finite(coupling["summary"], "стык")
    bundle = {
        **{key: train[key] for key in ("variant", "letter", "seed", "source", "start_fingerprint", "adam_moments_loaded", "train_seconds", "best_index", "best_stage", "finite", "checksums", "coefficients")},
        "final_fingerprint": final,
        "field": field,
        "grids": grids,
        "regions": {
            "target": {"strong_form_rmse": float(regions["target"]["strong_form_rmse"]), "pooled_rmse": float(regions["target"]["pooled_rmse"])},
            "control": {"strong_form_rmse": float(regions["control"]["strong_form_rmse"]), "pooled_rmse": float(regions["control"]["pooled_rmse"])},
        },
        "uniform_interface": coupling["summary"],
        "energy": energy,
        "localization": localization,
        "window_counts": verdict_counts(localization),
    }
    del model_1, model_2
    return bundle


def _report(output_dir: Path) -> None:
    runs = [_read_json(output_dir / variant / f"seed_{seed}" / "metrics.json") for variant in ("temperature", "both") for seed in SEEDS]
    control = _read_json(output_dir / "control" / "metrics.json")
    samples = _read_json(output_dir / "samples.json")
    config = _read_json(output_dir / "config.json")
    summary = _build_summary(runs, control, samples, config)
    _write_json(output_dir / "summary.json", summary)
    _write_figures(output_dir, summary)
    write_report(output_dir)
    print(f"отчёт: {output_dir / 'README.md'}", flush=True)


def _build_summary(runs: list[dict], control: dict, samples: dict, config: dict) -> dict:
    grouped = {variant: sorted((run for run in runs if run["variant"] == variant), key=lambda run: int(run["seed"])) for variant in ("temperature", "both")}
    for variant, group in grouped.items():
        if [int(run["seed"]) for run in group] != list(SEEDS):
            raise RuntimeError(f"у {variant} не полный набор seed")
    _assert_run_protocol(grouped, control, samples, config)
    tables: dict[str, dict] = {}
    tables["field"] = _metric_table(grouped, control, lambda run, key: run["field"][key], list(dict.fromkeys([*dict(FIELD_LABELS), *dict(FLUX_LABELS), *dict(DIAGNOSTIC_JUMP_LABELS)])))
    tables["uniform_interface"] = _metric_table(grouped, control, lambda run, key: run["uniform_interface"][key], [key for key, _label in UNIFORM_LABELS])
    for key, _label in WINDOW_LABELS:
        tables[f"window:{key}"] = _metric_table(
            grouped,
            control,
            lambda run, metric, window=key: run["uniform_interface"][window][metric],
            [metric for metric, _label in WINDOW_METRIC_LABELS],
        )
    for grid in GRID_NAMES:
        tables[f"grid:{grid}"] = _metric_table(grouped, control, lambda run, key, name=grid: run["grids"][name][key], [key for key, _label in GRID_LABELS])
    for region in ("target", "control"):
        tables[f"region:{region}"] = _metric_table(
            grouped,
            control,
            lambda run, key, name=region: run["regions"][name][key],
            ["strong_form_rmse", "pooled_rmse"],
        )
    energy_order = [_interval_key(float(row["t_a"]), float(row["t_b"])) for row in control["energy"]]
    for run in runs:
        order = [_interval_key(float(row["t_a"]), float(row["t_b"])) for row in run["energy"]]
        if order != energy_order:
            raise RuntimeError("интервалы энергии не совпали")
    for interval in energy_order:
        tables[f"energy:{interval}"] = _metric_table(
            grouped,
            control,
            lambda run, key, name=interval: _energy_row(run["energy"], name)[key],
            list(ENERGY_KEYS),
        )
    references = _reference_numbers()
    decision = _decision(tables, references)
    stability_rows = _stability_rows(tables)
    stability = tighter_variant(stability_rows)
    answers = _answers(tables, decision, stability, references, stability_rows)
    return {
        "adam_moments_loaded_all_false": all(not bool(run["adam_moments_loaded"]) for run in runs),
        "single_start_fingerprint": True,
        "shared_points_within_seed": True,
        "interior_differs_across_seeds": True,
        "final_weights_differ_within_seed": True,
        "grid_order": list(GRID_NAMES),
        "energy_order": energy_order,
        "tables": tables,
        "window_counts": {
            variant: [{"seed": int(run["seed"]), **run["window_counts"]} for run in grouped[variant]] for variant in ("temperature", "both")
        },
        "runs": [_run_row(run) for run in runs] + [_run_row(control)],
        "checkpoint": decision["checkpoint"],
        "decision": decision,
        "stability": stability,
        "answers": answers,
        "references": references,
    }


def _decision(tables: dict, references: dict) -> dict:
    temperature_metrics = ("relative_l2", "temperature_jump_max", "temperature_jump_rmse")
    diagnostic_temperature = all(_shown_lower(tables["field"][key], "left") for key in temperature_metrics)
    uniform_opposes_temperature = any(
        _shown_lower(tables["uniform_interface"][key], "right") for key in ("temperature_jump_max", "temperature_jump_rmse")
    )
    temperature_shown = diagnostic_temperature and not uniform_opposes_temperature
    flux_metrics = ("flux_mismatch_rmse", "flux_mismatch_max")
    diagnostic_flux = all(_shown_lower(tables["field"][key], "right") for key in flux_metrics)
    uniform_opposes_flux = any(_shown_lower(tables["uniform_interface"][key], "left") for key in flux_metrics)
    flux_shown = diagnostic_flux and not uniform_opposes_flux
    strong = {
        grid: {
            "A": strong_form_status(tables[f"grid:{grid}"]["strong_form_rmse"]["A"], float(tables[f"grid:{grid}"]["strong_form_rmse"]["C"])),
            "B": strong_form_status(tables[f"grid:{grid}"]["strong_form_rmse"]["B"], float(tables[f"grid:{grid}"]["strong_form_rmse"]["C"])),
        }
        for grid in GRID_NAMES
    }
    checkpoint = choose_checkpoint(
        temperature_shown,
        flux_shown,
        tables["field"]["relative_l2"]["A"],
        tables["uniform_interface"]["flux_mismatch_rmse"]["B"],
        strong["800x4001"]["A"],
    )
    strong_ok = all(not strong[grid]["A"]["worsened"] and bool(strong[grid]["A"]["within_tolerance"]) for grid in GRID_NAMES)
    nonlinear = nonlinear_conductivity_ready(
        temperature_shown,
        strong_ok,
        float(tables["field"]["temperature_jump_max"]["A"]["mean"]),
        float(references["e48_field"]["temperature_jump_max"]),
    )
    return {
        "temperature_advantages_shown": temperature_shown,
        "both_flux_advantages_shown": flux_shown,
        "strong_form": strong,
        "checkpoint": checkpoint,
        "nonlinear": nonlinear,
    }


def _answers(tables: dict, decision: dict, stability: dict, references: dict, stability_rows: list[dict]) -> list[str]:
    field = _vs_pair("Относительная L2", tables["field"]["relative_l2"])
    field_control = _vs_control("Относительная L2 A", tables["field"]["relative_l2"]["A"], float(tables["field"]["relative_l2"]["C"]))
    extras = ", ".join(
        _short_metric(label, tables["field"][key])
        for key, label in (("rmse", "RMSE"), ("mae", "MAE"), ("max_abs", "максимум ошибки"), ("late_relative_l2", "поздняя L2"))
    )
    jump_field = _vs_pair("Максимум скачка температуры на сетке поля", tables["field"]["temperature_jump_max"])
    jump_rmse = _vs_pair("RMSE скачка температуры на сетке поля", tables["field"]["temperature_jump_rmse"])
    jump_uniform = _vs_pair("Максимум скачка температуры на 8001", tables["uniform_interface"]["temperature_jump_max"])
    jump_uniform_rmse = _vs_pair("RMSE скачка температуры на 8001", tables["uniform_interface"]["temperature_jump_rmse"])
    flux_rmse = _vs_pair("RMSE скачка потока на 8001", tables["uniform_interface"]["flux_mismatch_rmse"])
    flux_max = _vs_pair("Максимум скачка потока на 8001", tables["uniform_interface"]["flux_mismatch_max"])
    flux_field = _vs_pair("RMSE скачка потока на сетке поля", tables["field"]["flux_mismatch_rmse"])
    flux_std = float(tables["uniform_interface"]["flux_mismatch_rmse"]["B"]["std"])
    flux_mean = float(tables["uniform_interface"]["flux_mismatch_rmse"]["B"]["mean"])
    strong_text = " ".join(_strong_sentence(grid, decision["strong_form"][grid]) for grid in GRID_NAMES)
    energy = _energy_sentence(tables)
    checkpoint = decision["checkpoint"]
    if checkpoint["seed"] is None:
        seed_text = "контроль E4.10 B"
        selection = "Показанного преимущества A над B нет, поэтому следующий этап не выбирает один из трёх seed."
    else:
        seed_text = f"вариант {LETTERS[checkpoint['variant']]}, seed {checkpoint['seed']}"
        selection = "Это seed, ближайший к среднему профильной метрики, а не лучший из трёх."
    path = _checkpoint_path(checkpoint)
    nonlinear = decision["nonlinear"]
    if nonlinear["ready"]:
        nonlinear_text = (
            "Линейный стык по этим трём seed устойчив и средний максимум скачка на сетке поля уже не хуже одиночного E4.8. "
            "Это ещё не измерение k(T); повод менять закон теплопроводности появляется только как следующий отдельный эксперимент."
        )
    else:
        shown_worse = [grid for grid in GRID_NAMES if decision["strong_form"][grid]["A"]["worsened"]]
        outside = [grid for grid in GRID_NAMES if not decision["strong_form"][grid]["A"]["within_tolerance"]]
        worse_text = "ни на одной сетке" if not shown_worse else ", ".join(shown_worse)
        outside_text = "ни на одной сетке" if not outside else ", ".join(outside)
        nonlinear_text = (
            "Основания менять постановку на k1(T) и k2(T) нет. "
            f"Преимущество температурного члена над совместным по правилу разброса показано: {nonlinear['temperature_advantage_shown']}. "
            f"Показанное ухудшение strong-form A относительно C: {worse_text}. "
            f"Худший seed A выходит за допуск 5% к C: {outside_text}. "
            f"Средний максимум скачка на сетке поля {_sci(nonlinear['diagnostic_jump_mean'])} против {_sci(nonlinear['e48_diagnostic_jump'])} у одиночного E4.8, "
            f"скачок закрыт относительно E4.8: {nonlinear['jump_closed_versus_e48']}. "
            "Пока линейное сопряжение не закрыто и не отделено от разброса выборки, температурная зависимость k смешает два эффекта."
        )
    stability_text = _stability_sentence(stability, stability_rows)
    return [
        f"{field} {field_control} Остальные полевые метрики: {extras}.",
        f"{jump_field} {jump_rmse} {jump_uniform} {jump_uniform_rmse} Сетки поля и 8001 не объединяются.",
        f"{flux_rmse} {flux_max} {flux_field} У B на 8001 среднее RMSE скачка потока {_sci(flux_mean)}, std {_sci(flux_std)}, отношение std к модулю среднего {_sci(flux_std / max(abs(flux_mean), 1e-12))}.",
        stability_text,
        strong_text,
        energy,
        f"Для следующего этапа берётся {seed_text}: {path}. Причина `{checkpoint['reason']}`. {selection}",
        nonlinear_text,
    ]


def _write_figures(output_dir: Path, summary: dict) -> None:
    figures = output_dir / "figures"
    tables = summary["tables"]
    save_seed_spread(_panels(tables["field"], FIELD_LABELS), figures / "field_spread.png", "Поле")
    save_seed_spread(_panels(tables["field"], FLUX_LABELS), figures / "flux_spread.png", "Поток, сетка поля")
    save_seed_spread(_panels(tables["field"], DIAGNOSTIC_JUMP_LABELS), figures / "diagnostic_jump_spread.png", "Скачки, сетка поля")
    save_seed_spread(_panels(tables["uniform_interface"], UNIFORM_LABELS), figures / "interface_spread.png", "Стык, 8001")
    window_panels = []
    for key, label in WINDOW_LABELS:
        window_panels.extend(_panels(tables[f"window:{key}"], tuple((metric, f"{metric_label}, {label}") for metric, metric_label in WINDOW_METRIC_LABELS)))
    save_seed_spread(window_panels, figures / "interface_windows_spread.png", "Окна стыка, 8001")
    strong_panels = []
    for grid in GRID_NAMES:
        strong_panels.extend(
            _panels(tables[f"grid:{grid}"], tuple((key, f"{label}, {grid}") for key, label in GRID_LABELS if key in {"strong_form_rmse", "layer_1_rmse", "layer_2_rmse"}))
        )
    save_seed_spread(strong_panels, figures / "strong_form_spread.png", "Strong-form по сеткам")
    full = summary["energy_order"][-1]
    save_seed_spread(_panels(tables[f"energy:{full}"], ENERGY_LABELS), figures / "energy_spread.png", f"Энергия {full}")
    histories = {}
    for variant, title in (("temperature", "A, температура"), ("both", "B, оба члена")):
        series = {}
        for seed in SEEDS:
            path = output_dir / variant / f"seed_{seed}" / "history.npz"
            if path.is_file():
                history = np.load(path, allow_pickle=True)
                series[f"seed {seed}"] = np.asarray(history["total"], dtype=np.float64)
        histories[title] = series
    save_history_overlay(histories, figures / "history_total.png")


def _metric_table(grouped, control, extract, keys: list[str]) -> dict[str, dict]:
    table = {}
    for key in keys:
        left = summarize_values([float(extract(run, key)) for run in grouped["temperature"]], [int(run["seed"]) for run in grouped["temperature"]])
        right = summarize_values([float(extract(run, key)) for run in grouped["both"]], [int(run["seed"]) for run in grouped["both"]])
        table[key] = {
            "A": left,
            "B": right,
            "C": float(extract(control, key)),
            "comparison": compare_means(left, right),
        }
    return table


def _assert_run_protocol(grouped, control, samples, config) -> None:
    fingerprints = {run["start_fingerprint"] for group in grouped.values() for run in group}
    fingerprints.add(control["start_fingerprint"])
    if fingerprints != {config["start_fingerprint"]}:
        raise RuntimeError(f"стартовые веса различаются: {fingerprints}")
    if any(bool(run["adam_moments_loaded"]) for group in grouped.values() for run in group):
        raise RuntimeError("моменты Adam были загружены")
    for seed in SEEDS:
        pair = [run for group in grouped.values() for run in group if int(run["seed"]) == seed]
        if pair[0]["checksums"]["base_x"] != pair[1]["checksums"]["base_x"] or pair[0]["checksums"]["interface_t"] != pair[1]["checksums"]["interface_t"]:
            raise RuntimeError(f"seed {seed}: A и B получили разные точки")
        if pair[0]["final_fingerprint"] == pair[1]["final_fingerprint"]:
            raise RuntimeError(f"seed {seed}: конечные веса A и B совпали")
        if pair[0]["coefficients"] != config[pair[0]["variant"]] or pair[1]["coefficients"] != config[pair[1]["variant"]]:
            raise RuntimeError(f"seed {seed}: коэффициенты отличаются от E4.11")
    interior = [samples["per_seed"][str(seed)]["base_x"] for seed in SEEDS]
    if len(set(interior)) != len(SEEDS):
        raise RuntimeError("внутренние точки seed совпали")
    frozen = [samples["per_seed"][str(seed)]["interface_t"] for seed in SEEDS]
    if len(set(frozen)) != 1:
        raise RuntimeError("интерфейсная сетка разошлась между seed")


def _assert_seed_protocol(batches, checksums) -> None:
    saved = torch.load(_e48_dir() / "collocation.pt", map_location="cpu", weights_only=False)
    for name in BATCH_FIELDS:
        current = getattr(batches[0], name).detach().cpu()
        if not torch.equal(current, saved[name]):
            raise RuntimeError(f"seed 0 не воспроизвёл {name} из E4.8")
    for seed in NEW_SEEDS:
        if torch.equal(batches[seed].x_interior_1.detach(), batches[0].x_interior_1.detach()):
            raise RuntimeError(f"seed {seed} повторил внутренние x seed 0")
        if torch.equal(batches[seed].t_interior_1.detach(), batches[0].t_interior_1.detach()):
            raise RuntimeError(f"seed {seed} повторил внутренние t seed 0")
        if not torch.equal(batches[seed].t_interface.detach(), batches[0].t_interface.detach()):
            raise RuntimeError("базовая сетка стыка зависит от seed")
        if not torch.equal(batches[seed].t_left.detach(), batches[0].t_left.detach()):
            raise RuntimeError("сетка левого торца зависит от seed")
    published = _read_json(_e411_dir() / "temperature" / "metrics.json")["checksums"]
    if checksums[0]["base_x"] != published["base_x"] or checksums[0]["base_t"] != published["base_t"]:
        raise RuntimeError("хеш seed 0 не совпал с E4.11")


def _copy_published_runs(output_dir: Path, start: str) -> None:
    e410 = _checkpoint_state()
    if "optimizer" in e410:
        raise RuntimeError("в checkpoint E4.10 лежит состояние оптимизатора")
    control_dir = output_dir / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_e410_checkpoint(), control_dir / "checkpoint.pt")
    for variant, folder in (("temperature", "temperature"), ("both", "both")):
        source = _e411_dir() / folder
        destination = output_dir / variant / "seed_0"
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("checkpoint.pt", "history.npz", "config.json"):
            shutil.copy2(source / name, destination / name)
        metrics = _read_json(source / "metrics.json")
        state = torch.load(destination / "checkpoint.pt", map_location="cpu", weights_only=False)
        final = state_fingerprint(state["model_layer_1"]) + ":" + state_fingerprint(state["model_layer_2"])
        if metrics["start_fingerprint"] != start:
            raise RuntimeError(f"E4.11 {variant} стартовал не с E4.10 B")
        _write_json(
            destination / "train.json",
            {
                "variant": variant,
                "letter": LETTERS[variant],
                "seed": 0,
                "source": "E4.11",
                "start_fingerprint": start,
                "final_fingerprint": final,
                "adam_moments_loaded": False,
                "optimizer": "новый Adam и новый LBFGS; моменты E4.10 не загружаются",
                "seed_fixed_before_training": 0,
                "train_seconds": float(metrics["train_seconds"]),
                "best_index": int(metrics["best_index"]),
                "best_stage": metrics["best_stage"],
                "finite": True,
                "checksums": _seed0_checksums(metrics["checksums"]),
                "coefficients": _read_json(output_dir / "config.json")[variant],
            },
        )


def _transplant_published(output_dir: Path, published: dict, force: bool) -> None:
    mapping = {"temperature": "B", "both": "D"}
    for variant, letter in mapping.items():
        destination = output_dir / variant / "seed_0" / "metrics.json"
        if destination.is_file() and not force:
            continue
        train = _read_json(output_dir / variant / "seed_0" / "train.json")
        _write_json(destination, _published_bundle(train, published, letter, variant))
    control_path = output_dir / "control" / "metrics.json"
    if not control_path.is_file() or force:
        _write_json(control_path, _control_bundle(output_dir, published))


def _published_bundle(train: dict, published: dict, letter: str, variant: str) -> dict:
    localization_key = {"temperature": "B_vs_A", "both": "D_vs_A"}[variant]
    rows = published["localization"][localization_key]
    official = _read_json(_e411_dir() / variant / "metrics.json")["score_after_best"]["relative_l2"]
    if abs(float(published["comparison"]["scores"][letter]["relative_l2"]) - float(official)) > 0.0:
        raise RuntimeError(f"таблица E4.11 и score {variant} разошлись")
    return {
        **train,
        "field": published["comparison"]["scores"][letter],
        "grids": {grid: _grid_brief(published["grids"][grid]["models"][letter]) for grid in GRID_NAMES},
        "regions": {
            name: {
                "strong_form_rmse": float(published["comparison"]["regions"]["interface_refined"][letter][name]["strong_form_rmse"]),
                "pooled_rmse": float(published["comparison"]["regions"]["interface_refined"][letter][name]["pooled_rmse"]),
            }
            for name in ("target", "control")
        },
        "uniform_interface": published["interface"]["uniform_8001"][letter],
        "energy": published["energy"]["models"][letter],
        "localization": rows,
        "window_counts": verdict_counts(rows),
    }


def _control_bundle(output_dir: Path, published: dict) -> dict:
    config = _read_json(output_dir / "config.json")
    samples = _read_json(output_dir / "samples.json")["per_seed"]["0"]
    return {
        "variant": "control",
        "letter": "C",
        "seed": None,
        "source": "E4.10 B",
        "start_fingerprint": config["start_fingerprint"],
        "final_fingerprint": config["start_fingerprint"],
        "adam_moments_loaded": False,
        "train_seconds": None,
        "best_index": None,
        "best_stage": None,
        "finite": True,
        "checksums": samples,
        "coefficients": None,
        "field": published["comparison"]["scores"]["A"],
        "grids": {grid: _grid_brief(published["grids"][grid]["models"]["A"]) for grid in GRID_NAMES},
        "regions": {
            name: {
                "strong_form_rmse": float(published["comparison"]["regions"]["interface_refined"]["A"][name]["strong_form_rmse"]),
                "pooled_rmse": float(published["comparison"]["regions"]["interface_refined"]["A"][name]["pooled_rmse"]),
            }
            for name in ("target", "control")
        },
        "uniform_interface": published["interface"]["uniform_8001"]["A"],
        "energy": published["energy"]["models"]["A"],
        "localization": None,
        "window_counts": None,
    }


def _frozen_config() -> dict:
    root = _read_json(_e411_dir() / "config.json")
    probe = _read_json(_e411_dir() / "probe.json")
    temperature = _variant_coefficients("temperature")
    both = _variant_coefficients("both")
    if float(temperature["lambda_temperature"]) != float(probe["fractions"]["0.5"]["lambda_temperature"]) or float(temperature["lambda_flux"]) != 0.0:
        raise RuntimeError("коэффициенты A не равны доле 0.5 E4.11")
    if float(both["lambda_temperature"]) != float(probe["fractions"]["0.1"]["lambda_temperature"]) or float(both["lambda_flux"]) != float(probe["fractions"]["0.1"]["lambda_flux"]):
        raise RuntimeError("коэффициенты B не равны доле 0.1 E4.11")
    if float(root["adam_lr"]) != 6.25e-5 or int(root["full_adam_steps"]) != FULL_ADAM_STEPS or int(root["full_lbfgs_steps"]) != FULL_LBFGS_STEPS:
        raise RuntimeError("бюджет E4.11 отличается от ожидаемого")
    if float(root["clip_norm"]) != CLIP_NORM:
        raise RuntimeError("обрезка градиента E4.11 отличается от обучающего кода")
    published = _read_json(_e411_dir() / "temperature" / "metrics.json")
    return {
        "temperature": temperature,
        "both": both,
        "weights": {key: float(value) for key, value in root["weights"].items()},
        "lambda_local": float(root["lambda_local"]),
        "adam_steps": FULL_ADAM_STEPS,
        "lbfgs_steps": FULL_LBFGS_STEPS,
        "adam_lr": float(root["adam_lr"]),
        "clip_norm": float(root["clip_norm"]),
        "include_initial": False,
        "start_fingerprint": root["start_fingerprint"],
        "interface_time_hash": root["interface_time_hash"],
        "interface_x_hash": root["interface_x_hash"],
        "local_x_hash": published["checksums"]["local_x"],
        "n_interior": N_INTERIOR,
        "n_boundary": N_BOUNDARY,
        "n_initial": N_INITIAL,
        "n_interface": N_INTERFACE,
        "n_early": N_EARLY,
        "n_late": N_LATE,
        "n_local": N_LOCAL,
        "optimizer": "новый Adam без моментов E4.10",
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tf32": False,
        "conductivity_1": 1.0,
        "conductivity_2": 5.0,
        "interface": 0.5,
        "t_final": 0.1,
        "time_derivative_continuity": False,
    }


def _variant_coefficients(variant: str) -> dict[str, float]:
    stored = _read_json(_e411_dir() / variant / "config.json")
    return {
        "fraction": float(stored["fraction"]),
        "lambda_temperature": float(stored["lambda_temperature"]),
        "lambda_flux": float(stored["lambda_flux"]),
        "lambda_local": float(stored["lambda_local"]),
    }


def _published_tables() -> dict:
    root = _e411_dir()
    return {
        "comparison": _read_json(root / "comparison.json"),
        "grids": _read_json(root / "grids.json")["grids"],
        "interface": _read_json(root / "interface.json"),
        "energy": _read_json(root / "energy.json"),
        "localization": _read_json(root / "localization.json"),
    }


def _reference_numbers() -> dict:
    published = _published_tables()
    return {
        "e48_field": {
            "relative_l2": float(published["comparison"]["scores"]["E4.8"]["relative_l2"]),
            "temperature_jump_max": float(published["comparison"]["scores"]["E4.8"]["temperature_jump_max"]),
            "temperature_jump_rmse": float(published["comparison"]["scores"]["E4.8"]["temperature_jump_rmse"]),
        },
        "e48_uniform_temperature_jump_max": float(published["interface"]["uniform_8001"]["E4.8"]["temperature_jump_max"]),
        "e48_strong_800x4001": float(published["grids"]["800x4001"]["models"]["E4.8"]["strong_form_rmse"]),
    }


def _axes(problem: TwoLayerTransient) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "800x4001": (uniform_cell_centers(800, problem.x_left, problem.x_right), uniform_times(4001, problem.t_min, problem.t_final)),
        "1600x8001": (uniform_cell_centers(1600, problem.x_left, problem.x_right), uniform_times(8001, problem.t_min, problem.t_final)),
        "interface_refined": interface_refined_axes(problem),
    }


def _grid_brief(summary: dict) -> dict[str, float]:
    brief = {
        "strong_form_rmse": float(summary["strong_form_rmse"]),
        "pooled_rmse": float(summary["pooled_rmse"]),
        "mae": float(summary["mae"]),
        "max_abs": float(summary["max_abs"]),
        "layer_1_rmse": float(summary["layer_1"]["rmse"]),
        "layer_2_rmse": float(summary["layer_2"]["rmse"]),
    }
    _require_mapping_finite(brief, "краткая сетка")
    return brief


def _batch_checksums(batch) -> dict[str, str]:
    return {
        "base_x": _tensor_hash(batch.x_interior_1),
        "base_t": _tensor_hash(batch.t_interior_1),
        "base_x_2": _tensor_hash(batch.x_interior_2),
        "base_t_2": _tensor_hash(batch.t_interior_2),
        "base_interface_t": _tensor_hash(batch.t_interface),
        "base_left_t": _tensor_hash(batch.t_left),
    }


def _seed0_checksums(published: dict) -> dict[str, str]:
    samples = _read_json(_output_dir() / "samples.json")["per_seed"]["0"]
    if samples["base_x"] != published["base_x"] or samples["base_t"] != published["base_t"]:
        raise RuntimeError("подготовленный seed 0 не совпал с checksum E4.11")
    if samples["local_x"] != published["local_x"] or samples["interface_t"] != published["interface_t"] or samples["interface_x"] != published["interface_x"]:
        raise RuntimeError("замороженные точки seed 0 не совпали с checksum E4.11")
    return samples


def _energy_row(rows: list[dict], interval: str) -> dict[str, float]:
    for row in rows:
        if _interval_key(float(row["t_a"]), float(row["t_b"])) == interval:
            return {key: float(row[key]) for key in ENERGY_KEYS}
    raise KeyError(interval)


def _interval_key(t_a: float, t_b: float) -> str:
    return f"[{_fmt_time(t_a)}, {_fmt_time(t_b)}]"


def _panels(table: dict, labels: tuple[tuple[str, str], ...]) -> list[dict[str, object]]:
    return [
        {"title": label, "series": {"A": table[key]["A"], "B": table[key]["B"]}, "control": table[key]["C"]}
        for key, label in labels
    ]


def _shown_lower(row: dict, side: str) -> bool:
    return bool(row["comparison"]["shown"]) and row["comparison"]["lower"] == side


def _vs_pair(label: str, row: dict) -> str:
    comparison = row["comparison"]
    if comparison["shown"] and comparison["lower"] == "left":
        return (
            f"{label}: среднее A {_sci(row['A']['mean'])} ниже среднего B {_sci(row['B']['mean'])}, "
            f"разрыв {_sci(comparison['gap'])} больше разброса {_sci(comparison['spread'])}."
        )
    if comparison["shown"] and comparison["lower"] == "right":
        return (
            f"{label}: среднее B {_sci(row['B']['mean'])} ниже среднего A {_sci(row['A']['mean'])}, "
            f"разрыв {_sci(comparison['gap'])} больше разброса {_sci(comparison['spread'])}."
        )
    return (
        f"{label}: среднее A {_sci(row['A']['mean'])}, среднее B {_sci(row['B']['mean'])}, "
        f"разрыв {_sci(comparison['gap'])} не больше разброса {_sci(comparison['spread'])}. "
        f"A ниже на {comparison['left_lower_count']} seed из {comparison['n']}."
    )


def _vs_control(label: str, summary: dict, control: float) -> str:
    shift = shift_from_control(summary, control)
    direction = "ниже" if float(summary["mean"]) < control else "выше"
    if shift["shown"]:
        return f"{label} {direction} C: сдвиг {_sci(shift['gap'])} больше std {_sci(summary['std'])}."
    return f"{label} против C: сдвиг {_sci(shift['gap'])} не больше std {_sci(summary['std'])}."


def _short_metric(label: str, row: dict) -> str:
    comparison = row["comparison"]
    if not comparison["shown"]:
        return f"{label} без показанной разницы"
    winner = "A" if comparison["lower"] == "left" else "B"
    return f"{label} в пользу {winner}"


def _strong_sentence(grid: str, status: dict) -> str:
    parts = [f"Сетка {grid}."]
    for letter in ("A", "B"):
        row = status[letter]
        if row["worsened"]:
            parts.append(f"{letter} хуже C, отношение среднего {_sci(row['mean_ratio'])}, худший seed {_sci(row['max_ratio'])}.")
        elif row["all_below"] and row["shown"]:
            parts.append(f"{letter} лучше C, отношение среднего {_sci(row['mean_ratio'])}.")
        elif row["all_above"]:
            parts.append(f"{letter} выше C на всех seed, но сдвиг не больше разброса, отношение среднего {_sci(row['mean_ratio'])}.")
        elif row["all_below"]:
            parts.append(f"{letter} ниже C на всех seed, но сдвиг не больше разброса, отношение среднего {_sci(row['mean_ratio'])}.")
        else:
            parts.append(f"{letter} против C не показывает сдвига вне разброса, отношение среднего {_sci(row['mean_ratio'])}.")
        parts.append(f"Худший seed внутри допуска 5% к C: {row['within_tolerance']}.")
    return " ".join(parts)


def _energy_sentence(tables: dict) -> str:
    interval = "[0, 0.1]"
    row = tables[f"energy:{interval}"]
    ratios = []
    for letter in ("A", "B"):
        identity = abs(float(row["identity_gap"][letter]["mean"]))
        scale = max(abs(float(row["global_raw"][letter]["mean"])), 1e-12)
        ratios.append(identity / scale)
    control_ratio = abs(float(row["identity_gap"]["C"])) / max(abs(float(row["global_raw"]["C"])), 1e-12)
    return (
        f"На [0, 0.1] глобальный raw: A {_sci(row['global_raw']['A']['mean'])} ± {_sci(row['global_raw']['A']['std'])}, "
        f"B {_sci(row['global_raw']['B']['mean'])} ± {_sci(row['global_raw']['B']['std'])}, C {_sci(row['global_raw']['C'])}. "
        f"Слой 1: A {_sci(row['layer_1_raw']['A']['mean'])}, B {_sci(row['layer_1_raw']['B']['mean'])}, C {_sci(row['layer_1_raw']['C'])}. "
        f"Слой 2: A {_sci(row['layer_2_raw']['A']['mean'])}, B {_sci(row['layer_2_raw']['B']['mean'])}, C {_sci(row['layer_2_raw']['C'])}. "
        f"Интеграл разрыва потока: A {_sci(row['interface_flux_integral']['A']['mean'])}, B {_sci(row['interface_flux_integral']['B']['mean'])}, C {_sci(row['interface_flux_integral']['C'])}. "
        f"Отношение |identity gap| к |глобальному raw|: A {_sci(ratios[0])}, B {_sci(ratios[1])}, C {_sci(control_ratio)}."
    )


def _stability_rows(tables: dict) -> list[dict]:
    rows = []
    for group, key in [*STABILITY_KEYS, *[(f"grid:{grid}", "strong_form_rmse") for grid in GRID_NAMES]]:
        rows.append(
            {
                "name": f"{group}:{key}",
                "left_std": float(tables[group][key]["A"]["std"]),
                "right_std": float(tables[group][key]["B"]["std"]),
            }
        )
    return rows


def _stability_sentence(stability: dict, rows: list[dict]) -> str:
    counts = stability["counts"]
    names = {"left": "A", "right": "B"}
    if counts["comparable"] > counts["left"] and counts["comparable"] > counts["right"]:
        lead = "На большинстве метрик разброс A и B сопоставим."
    else:
        lead = f"Меньший разброс у {names[stability['winner']]}."
    separated = []
    for row in rows:
        left_std = float(row["left_std"])
        right_std = float(row["right_std"])
        smaller = min(left_std, right_std)
        larger = max(left_std, right_std)
        if left_std != right_std and (smaller == 0.0 or larger / smaller >= STABILITY_RATIO):
            winner = "A" if left_std < right_std else "B"
            separated.append(f"{row['name']} в пользу {winner}")
    detail = "Порог не превышен ни на одной метрике." if not separated else "Порог превышен: " + "; ".join(separated) + "."
    return (
        f"{lead} Меньший std у A на {counts['left']} метриках, у B на {counts['right']}, сопоставимы на {counts['comparable']}. "
        f"Порог отношения стандартных отклонений {STABILITY_RATIO:.2f}. Всего метрик {stability['n_metrics']}. {detail}"
    )


def _checkpoint_path(checkpoint: dict) -> str:
    if checkpoint["variant"] == "control":
        return "control/checkpoint.pt"
    return f"{checkpoint['variant']}/seed_{checkpoint['seed']}/checkpoint.pt"


def _run_row(run: dict) -> dict:
    return {
        "letter": run["letter"],
        "seed": "—" if run["seed"] is None else int(run["seed"]),
        "source": run["source"],
        "best_index": run["best_index"],
        "best_stage": run["best_stage"],
        "train_seconds": run["train_seconds"],
        "finite": bool(run["finite"]),
    }


def _state_pair_fingerprint(state: dict) -> str:
    return state_fingerprint(state["model_layer_1"]) + ":" + state_fingerprint(state["model_layer_2"])


def _assert_problem(problem: TwoLayerTransient) -> None:
    expected = {
        "conductivity_1": 1.0,
        "conductivity_2": 5.0,
        "density_1": 1.0,
        "density_2": 1.0,
        "specific_heat_1": 1.0,
        "specific_heat_2": 1.0,
        "interface": 0.5,
        "t_final": 0.1,
        "x_left": 0.0,
        "x_right": 1.0,
    }
    for name, value in expected.items():
        if getattr(problem, name) != value:
            raise RuntimeError(f"физика {name} изменилась: {getattr(problem, name)}")


def _assert_trainer_has_no_reference() -> None:
    if "reference" in inspect.signature(train_interface_recovery).parameters:
        raise RuntimeError("в обучении появился аргумент эталона")
    source = inspect.getsource(train_interface_recovery)
    if "fd_reference" in source or "FiniteDifference" in source:
        raise RuntimeError("в обучение попал FD-эталон")
    if "optimizer.load_state_dict" in source:
        raise RuntimeError("обучение загружает моменты оптимизатора")


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.12 требует CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _require_mapping_finite(value, label: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require_mapping_finite(item, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_mapping_finite(item, f"{label}[{index}]")
        return
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise RuntimeError(f"{label} не конечен")


def _sci(value: object) -> str:
    return f"{float(value):.4e}"


def _output_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_12_interface_robustness"


def _e411_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_11_interface_recovery"


def _e410_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_10_local_physics_loss"


def _e410_checkpoint() -> Path:
    return _e410_dir() / "target" / "checkpoint.pt"


def _require(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError(f"нет файла {path}")


def _read_json(path: Path) -> dict:
    _require(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


if __name__ == "__main__":
    main()
