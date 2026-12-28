"""Эксперимент 4.13: расширенная устойчивость температурного и совместного сопряжения.

A повторяет E4.11 B, D повторяет E4.11 D. Seed 0–2 не переобучаются.
Новые seed 3–7 стартуют с checkpoint E4.10 B, каждый со своим Adam.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import math
import shutil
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
from thermal_protection.collocation.time_sampling import TimeSampling
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.extended_robustness import (
    PAIRED_INTERVAL_METHOD,
    SPREAD_RULE,
    absolute_values,
    capture_new_adam,
    choose_extended_baseline,
    expected_best_checkpoint,
    find_optimizer_state,
    interpret_historical_adam_flag,
    moments_were_loaded,
    paired_summary,
    shared_coordinate_flux_sign,
)
from thermal_protection.evaluation.interface_robustness import (
    STABILITY_RATIO,
    compare_means,
    nonlinear_conductivity_ready,
    representative_seed,
    require_single_grid,
    strong_form_status,
    summarize_values,
    tighter_variant,
)
from thermal_protection.evaluation.local_physics import CONTROL_CELL, TARGET_CELL
from thermal_protection.experiments.exp4_10_local_physics import N_LOCAL, _fresh_pair, _load_points
from thermal_protection.experiments.exp4_11_interface_recovery import (
    FULL_ADAM_STEPS,
    FULL_LBFGS_STEPS,
    FULL_LOG_EVERY,
    _checkpoint_state,
    _pair_fingerprint,
    _tensor_hash,
)
from thermal_protection.experiments.exp4_12_interface_robustness import (
    ENERGY_KEYS,
    GRID_NAMES,
    _assert_problem,
    _assert_trainer_has_no_reference,
    _axes,
    _batch_checksums,
    _energy_row,
    _evaluate_checkpoint,
    _frozen_config,
    _interval_key,
    _published_tables,
    _read_json,
    _reference_numbers,
    _require_cuda,
    _write_json,
)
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
from thermal_protection.experiments.exp4_13_report import write_report
from thermal_protection.experiments.exp4_9_residual_localization import (
    BATCH_FIELDS,
    _e48_dir,
    _load_batch,
    _load_reference,
    _save_batch,
)
from thermal_protection.experiments.exp4_two_layer_transient import N_BOUNDARY, N_INITIAL, N_INTERFACE, N_INTERIOR
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.interface_recovery import train_interface_recovery
from thermal_protection.training.local_physics import state_fingerprint
from thermal_protection.visualization.extended_robustness import save_paired_intervals
from thermal_protection.visualization.interface_robustness import save_history_overlay, save_seed_spread

SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
IMPORTED_SEEDS = (0, 1, 2)
NEW_SEEDS = (3, 4, 5, 6, 7)
VARIANTS = ("temperature", "both")
LETTERS = {"temperature": "A", "both": "D", "control": "C"}
DISPLAYED = {
    "temperature": {"lambda_temperature": "8.6466e+00", "lambda_flux": "0.0000e+00"},
    "both": {"lambda_temperature": "1.7293e+00", "lambda_flux": "3.3121e-01"},
    "lambda_local": "2.0567e-08",
}
FIELD_KEYS = [key for key, _label in (*FIELD_LABELS, *FLUX_LABELS, *DIAGNOSTIC_JUMP_LABELS)]
UNIFORM_KEYS = [key for key, _label in UNIFORM_LABELS]
WINDOW_KEYS = [key for key, _label in WINDOW_METRIC_LABELS]
GRID_KEYS = [key for key, _label in GRID_LABELS]
REGION_KEYS = ("strong_form_rmse", "pooled_rmse")
JUMP_KEYS = ("temperature_jump_max", "temperature_jump_rmse")
FLUX_JUMP_KEYS = ("flux_mismatch_max", "flux_mismatch_rmse")
FIELD_ERROR_KEYS = ("relative_l2", "rmse", "mae")
PAIRED_FIGURE_KEYS = (
    ("field", "relative_l2", "относительная L2"),
    ("field", "rmse", "RMSE поля"),
    ("field", "temperature_jump_max", "max |ΔT|, поле"),
    ("field", "temperature_jump_rmse", "RMSE ΔT, поле"),
    ("field", "flux_mismatch_rmse", "RMSE Δq, поле"),
    ("uniform_interface", "temperature_jump_max", "max |ΔT|, 8001"),
    ("uniform_interface", "temperature_jump_rmse", "RMSE ΔT, 8001"),
    ("uniform_interface", "flux_mismatch_max", "max |Δq|, 8001"),
    ("uniform_interface", "flux_mismatch_rmse", "RMSE Δq, 8001"),
    ("grid:800x4001", "strong_form_rmse", "strong-form 800x4001"),
    ("grid:1600x8001", "strong_form_rmse", "strong-form 1600x8001"),
    ("grid:interface_refined", "strong_form_rmse", "strong-form interface_refined"),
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
    parser = argparse.ArgumentParser(description="Эксперимент 4.13")
    parser.add_argument("--phase", default="all", choices=("all", "prepare", "train", "evaluate", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _prepare(problem: TwoLayerTransient, output_dir: Path) -> None:
    _assert_problem(problem)
    _assert_trainer_has_no_reference()
    _assert_loss_has_no_fd()
    config = _frozen_config()
    _assert_displayed_coefficients(config)
    flux = shared_coordinate_flux_sign(problem)
    audit = _historical_optimizer_audit()
    if audit["e410_optimizer_paths"]:
        raise RuntimeError(f"в checkpoint E4.10 есть состояние оптимизатора: {audit['e410_optimizer_paths']}")
    batches = {}
    checksums = {}
    for seed in SEEDS:
        batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, seed, torch.device("cpu"))
        batches[seed] = batch
        checksums[seed] = _batch_checksums(batch)
    explicit = sample_transient_two_layer(
        problem,
        N_INTERIOR,
        N_BOUNDARY,
        N_INITIAL,
        N_INTERFACE,
        NEW_SEEDS[0],
        torch.device("cpu"),
        time_sampling=TimeSampling("uniform"),
    )
    if not torch.equal(explicit.t_interior_1.detach(), batches[NEW_SEEDS[0]].t_interior_1.detach()):
        raise RuntimeError("время внутренних точек не совпало с равномерной схемой")
    _assert_collocation(batches, checksums)
    interface = sample_interface_times(problem, N_EARLY, N_LATE, device=torch.device("cpu"))
    stored_interface = load_interface_sample(_e411_dir() / "points_interface.pt", torch.device("cpu"), problem)
    if not torch.equal(interface.t.detach(), stored_interface.t.detach()) or not torch.equal(interface.x.detach(), stored_interface.x.detach()):
        raise RuntimeError("дополнительная интерфейсная сетка не совпала с файлом E4.11")
    if _tensor_hash(interface.t) != config["interface_time_hash"] or _tensor_hash(interface.x) != config["interface_x_hash"]:
        raise RuntimeError("хеш интерфейсной сетки не совпал с config E4.11")
    local = sample_local_band(problem, TARGET_BAND, N_LOCAL, 0, torch.device("cpu"))
    stored_local = _load_points(_e410_dir() / "points_target.pt", torch.device("cpu"), TARGET_BAND)
    if not all(torch.equal(getattr(local, name).detach(), getattr(stored_local, name).detach()) for name in ("x_1", "t_1", "x_2", "t_2")):
        raise RuntimeError("локальные точки не совпали с файлом E4.10")
    if _tensor_hash(stored_local.x_1) != config["local_x_hash"]:
        raise RuntimeError("хеш локальных точек не совпал с прогоном E4.11")
    frozen = {
        "local_x": _tensor_hash(stored_local.x_1),
        "interface_t": _tensor_hash(interface.t),
        "interface_x": _tensor_hash(interface.x),
    }
    for seed in SEEDS:
        checksums[seed].update(frozen)
    published = _read_json(_e412_dir() / "samples.json")["per_seed"]
    for seed in IMPORTED_SEEDS:
        for key in ("base_x", "base_t", "base_x_2", "base_t_2", "interface_t", "local_x"):
            if checksums[seed][key] != published[str(seed)][key]:
                raise RuntimeError(f"seed {seed}: коллокация не совпала с E4.12, ключ {key}")
    points_dir = output_dir / "points"
    points_dir.mkdir(parents=True, exist_ok=True)
    for seed in NEW_SEEDS:
        seed_dir = points_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        _save_batch(batches[seed], seed_dir / "collocation.pt")
    shutil.copy2(_e411_dir() / "points_interface.pt", points_dir / "interface.pt")
    shutil.copy2(_e410_dir() / "points_target.pt", points_dir / "local_target.pt")
    start = state_fingerprint(_checkpoint_state()["model_layer_1"]) + ":" + state_fingerprint(_checkpoint_state()["model_layer_2"])
    if start != config["start_fingerprint"]:
        raise RuntimeError("fingerprint E4.10 B не совпал со стартом E4.11")
    _write_json(
        output_dir / "samples.json",
        {
            "seeds": list(SEEDS),
            "imported_seeds": list(IMPORTED_SEEDS),
            "new_seeds": list(NEW_SEEDS),
            "uniform_time": True,
            "linspace_identical": True,
            "interior_depends_on_seed": True,
            "per_seed": {str(seed): checksums[seed] for seed in SEEDS},
            "flux_sign": flux,
            "what_changes": "внутренние x и t обоих слоёв и их порядок",
            "what_stays": "linspace торцов, начального слоя и базового стыка; локальные точки E4.10; дополнительная интерфейсная сетка E4.11",
        },
    )
    config["letters"] = LETTERS
    config["imported_seeds"] = list(IMPORTED_SEEDS)
    config["new_seeds"] = list(NEW_SEEDS)
    _write_json(output_dir / "config.json", config)
    _write_json(output_dir / "optimizer_audit.json", audit)
    _import_published(output_dir, start)
    print("подготовка 4.13 записана", flush=True)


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
    init_path = _e410_checkpoint()
    for seed in NEW_SEEDS:
        batch = _load_batch(output_dir / "points" / f"seed_{seed}" / "collocation.pt", device)
        expected = _read_json(output_dir / "samples.json")["per_seed"][str(seed)]
        current = _batch_checksums(batch)
        if current["base_x"] != expected["base_x"] or current["base_t"] != expected["base_t"]:
            raise RuntimeError(f"выборка seed {seed} не совпала с подготовленным файлом")
        if current["base_x_2"] != expected["base_x_2"] or current["base_t_2"] != expected["base_t_2"]:
            raise RuntimeError(f"второй слой seed {seed} не совпал с подготовленным файлом")
        for variant in VARIANTS:
            directory = output_dir / variant / f"seed_{seed}"
            if (directory / "train.json").is_file() and (directory / "checkpoint.pt").is_file() and not force:
                print(f"{variant} seed {seed} уже обучен", flush=True)
                continue
            _run_one(
                problem,
                device,
                batch,
                points,
                sample,
                weights,
                config,
                seed,
                variant,
                directory,
                init_path,
                expected,
            )
            torch.cuda.empty_cache()


def _run_one(problem, device, batch, points, sample, weights, config, seed: int, variant: str, directory: Path, init_path: Path, expected: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    checksums = {
        **_batch_checksums(batch),
        "local_x": _tensor_hash(points.x_1),
        "interface_t": _tensor_hash(sample.t),
        "interface_x": _tensor_hash(sample.x),
    }
    if checksums != {key: expected[key] for key in checksums}:
        raise RuntimeError(f"seed {seed}: точки прогона не совпали с подготовленной выборкой")
    if checksums["interface_t"] != config["interface_time_hash"] or checksums["local_x"] != config["local_x_hash"]:
        raise RuntimeError("замороженные точки стыка или локальной области изменились")
    state = torch.load(init_path, map_location="cpu", weights_only=False)
    optimizer_paths = find_optimizer_state(state)
    if optimizer_paths:
        raise RuntimeError(f"стартовый checkpoint содержит состояние оптимизатора: {optimizer_paths}")
    model_1, model_2 = _fresh_pair(problem, device, state)
    start = _pair_fingerprint(model_1, model_2)
    if start != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с E4.10 B")
    set_seed(seed)
    if _pair_fingerprint(model_1, model_2) != start:
        raise RuntimeError("set_seed изменил стартовые веса")
    coefficients = config[variant]
    print(f"старт {LETTERS[variant]} seed {seed}, Adam {FULL_ADAM_STEPS}, LBFGS {FULL_LBFGS_STEPS}", flush=True)
    started = time.perf_counter()
    with capture_new_adam() as probe:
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
    created = probe["created"]
    load_calls = probe["load_state_dict_calls"]
    if len(created) != 1:
        raise RuntimeError(f"{variant} seed {seed}: ожидался один новый Adam, создано {len(created)}")
    snapshot = created[0]
    loaded = moments_were_loaded(snapshot, load_calls)
    if loaded or snapshot["class_name"] != "Adam" or float(snapshot["learning_rate"]) != float(config["adam_lr"]):
        _write_json(directory / "optimizer_failure.json", {"snapshot": snapshot, "load_state_dict_calls": load_calls})
        raise RuntimeError(f"{variant} seed {seed}: моменты Adam перенесены или оптимизатор не новый")
    if int(snapshot["state_slots"]) != 0 or snapshot["moment_keys"]:
        raise RuntimeError(f"{variant} seed {seed}: у нового Adam уже есть моменты")
    if trained.lbfgs_error:
        raise RuntimeError(f"{variant} seed {seed}: LBFGS остановился: {trained.lbfgs_error}")
    if len(trained.history.total) != FULL_ADAM_STEPS + FULL_LBFGS_STEPS:
        raise RuntimeError(f"{variant} seed {seed}: история короче бюджета {FULL_ADAM_STEPS}+{FULL_LBFGS_STEPS}")
    _assert_history_finite(trained.history)
    best = expected_best_checkpoint(trained.history.total, float(trained.opening["total"]), FULL_ADAM_STEPS)
    if int(best["best_index"]) != int(trained.best_index) or best["best_stage"] != trained.best_stage:
        raise RuntimeError(f"{variant} seed {seed}: выбранный checkpoint не совпал с минимумом истории")
    if float(best["best_total"]) != float(trained.best_total):
        raise RuntimeError(f"{variant} seed {seed}: best_total не совпал с историей")
    if _tensor_hash(batch.x_interior_1) != checksums["base_x"] or _tensor_hash(sample.t) != checksums["interface_t"]:
        raise RuntimeError("обучение изменило координаты")
    if not trained.finite:
        raise RuntimeError(f"{variant} seed {seed} получил неконечную историю")
    final = state_fingerprint(trained.best_state[0]) + ":" + state_fingerprint(trained.best_state[1])
    probe_record = {
        "measured_live": True,
        "adam_constructed": True,
        "adam_count": 1,
        "class_name": snapshot["class_name"],
        "learning_rate": float(snapshot["learning_rate"]),
        "betas": snapshot["betas"],
        "n_parameters": int(snapshot["n_parameters"]),
        "state_slots_at_init": int(snapshot["state_slots"]),
        "moment_keys_at_init": snapshot["moment_keys"],
        "load_state_dict_calls": list(load_calls),
        "moments_loaded": False,
        "init_checkpoint": str(init_path),
        "init_optimizer_paths": optimizer_paths,
    }
    payload = {
        "variant": variant,
        "letter": LETTERS[variant],
        "seed": seed,
        "source": "новый прогон E4.13",
        "start_fingerprint": start,
        "final_fingerprint": final,
        "adam_moments_loaded": False,
        "optimizer_probe": probe_record,
        "init_source": str(init_path),
        "best_check": {
            "matches": True,
            "best_index": int(trained.best_index),
            "best_stage": trained.best_stage,
            "best_total": float(trained.best_total),
            "opening": float(trained.opening["total"]),
            "history_length": len(trained.history.total),
        },
        "train_seconds": seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "best_total": trained.best_total,
        "opening": trained.opening,
        "finite": True,
        "lbfgs_error": None,
        "checksums": checksums,
        "coefficients": coefficients,
    }
    _write_json(directory / "train.json", payload)
    _write_json(directory / "config.json", {"variant": variant, "seed": seed, "letter": LETTERS[variant], **coefficients, "adam_moments_loaded": False})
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
    print(f"{LETTERS[variant]} seed {seed}: лучший {trained.best_stage} {trained.best_index}, {seconds:.1f} с", flush=True)


def _evaluate(problem: TwoLayerTransient, output_dir: Path, force: bool) -> None:
    _require(output_dir / "config.json")
    device = torch.device("cuda")
    reference = _load_reference(problem)
    published = _published_tables()
    control_cells = published["grids"]["interface_refined"]["models"]["A"]["cells"]
    axes = _axes(problem)
    for seed in NEW_SEEDS:
        for variant in VARIANTS:
            directory = output_dir / variant / f"seed_{seed}"
            target = directory / "metrics.json"
            if target.is_file() and not force:
                print(f"оценка {variant} seed {seed} уже есть", flush=True)
                continue
            _require(directory / "checkpoint.pt")
            train = _read_json(directory / "train.json")
            print(f"оценка {LETTERS[variant]} seed {seed}", flush=True)
            bundle = _evaluate_checkpoint(problem, device, reference, directory / "checkpoint.pt", train, axes, control_cells)
            bundle["optimizer_probe"] = train["optimizer_probe"]
            bundle["best_check"] = train["best_check"]
            bundle["init_source"] = train["init_source"]
            bundle["final_fingerprint"] = train["final_fingerprint"]
            _reject_nonfinite_metrics(bundle)
            saved = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
            if find_optimizer_state(saved):
                raise RuntimeError(f"{variant} seed {seed}: в сохранённом checkpoint появилось состояние оптимизатора")
            _write_json(target, bundle)
            torch.cuda.empty_cache()


def _report(output_dir: Path) -> None:
    runs = [_read_json(output_dir / variant / f"seed_{seed}" / "metrics.json") for variant in VARIANTS for seed in SEEDS]
    control = _read_json(output_dir / "control" / "metrics.json")
    samples = _read_json(output_dir / "samples.json")
    config = _read_json(output_dir / "config.json")
    audit = _read_json(output_dir / "optimizer_audit.json")
    summary = _build_summary(runs, control, samples, config, audit, output_dir)
    _write_json(output_dir / "summary.json", summary)
    _write_metric_csv(output_dir / "metrics.csv", summary)
    _write_paired_csv(output_dir / "paired_differences.csv", summary)
    _write_absolute_csv(output_dir / "absolute_residuals.csv", summary)
    _write_figures(output_dir, summary)
    write_report(output_dir)
    print(f"отчёт: {output_dir / 'README.md'}", flush=True)


def _build_summary(runs: list[dict], control: dict, samples: dict, config: dict, audit: dict, output_dir: Path) -> dict:
    grouped = {
        variant: sorted((run for run in runs if run["variant"] == variant), key=lambda run: int(run["seed"]))
        for variant in VARIANTS
    }
    checks = _assert_run_protocol(grouped, control, samples, config, audit, output_dir)
    energy_order = [_interval_key(float(row["t_a"]), float(row["t_b"])) for row in control["energy"]]
    if "[0, 0.1]" not in energy_order:
        raise RuntimeError(f"нет полного интервала энергии: {energy_order}")
    catalog = _catalog(energy_order)
    tables: dict[str, dict] = {}
    paired: dict[str, dict] = {}
    for group, key, better, extract in catalog:
        tables.setdefault(group, {})
        paired.setdefault(group, {})
        left_values = [float(extract(run, key)) for run in grouped["temperature"]]
        right_values = [float(extract(run, key)) for run in grouped["both"]]
        seeds = [int(run["seed"]) for run in grouped["temperature"]]
        left = summarize_values(left_values, seeds)
        right = summarize_values(right_values, seeds)
        tables[group][key] = {
            "A": left,
            "D": right,
            "C": float(extract(control, key)),
            "comparison": compare_means(left, right),
        }
        paired[group][key] = paired_summary(left_values, right_values, seeds, better=better)
    absolute_energy = {}
    for interval in energy_order:
        absolute_energy[interval] = {}
        for key in ENERGY_KEYS:
            left_signed = [float(_energy_row(run["energy"], interval)[key]) for run in grouped["temperature"]]
            right_signed = [float(_energy_row(run["energy"], interval)[key]) for run in grouped["both"]]
            seeds = [int(run["seed"]) for run in grouped["temperature"]]
            left_abs = absolute_values(left_signed, seeds)
            right_abs = absolute_values(right_signed, seeds)
            left_summary = summarize_values(left_abs["absolute_values"], seeds)
            right_summary = summarize_values(right_abs["absolute_values"], seeds)
            absolute_energy[interval][key] = {
                "A": left_abs,
                "D": right_abs,
                "C_signed": float(_energy_row(control["energy"], interval)[key]),
                "C_absolute": abs(float(_energy_row(control["energy"], interval)[key])),
                "comparison": compare_means(left_summary, right_summary),
            }
            paired.setdefault(f"absolute:{interval}", {})
            paired[f"absolute:{interval}"][key] = paired_summary(
                left_abs["absolute_values"],
                right_abs["absolute_values"],
                seeds,
                better="lower",
            )
    decision = _decision(tables, absolute_energy)
    stability = tighter_variant(_stability_rows(tables))
    return {
        "seeds": list(SEEDS),
        "spread_rule": SPREAD_RULE,
        "interval_method": PAIRED_INTERVAL_METHOD,
        "checks": checks,
        "optimizer_audit": audit,
        "new_probes": [run["optimizer_probe"] for run in runs if run.get("optimizer_probe", {}).get("measured_live")],
        "grid_order": list(GRID_NAMES),
        "energy_order": energy_order,
        "tables": tables,
        "paired": paired,
        "absolute_energy": absolute_energy,
        "window_counts": {
            variant: [{"seed": int(run["seed"]), **run["window_counts"]} for run in grouped[variant]]
            for variant in VARIANTS
        },
        "runs": [_run_row(run) for run in runs] + [_run_row(control)],
        "decision": decision,
        "stability": stability,
        "references": _reference_numbers(),
        "regions": {
            "target": {"time": list(TARGET_CELL[0]), "distance": TARGET_CELL[1]},
            "control": {"time": list(CONTROL_CELL[0]), "distance": CONTROL_CELL[1]},
        },
    }


def _decision(tables: dict, absolute_energy: dict) -> dict:
    temperature_coupling = all(_shown_lower(tables[group][key], "A") for group in ("field", "uniform_interface") for key in JUMP_KEYS)
    flux_coupling = all(_shown_lower(tables[group][key], "D") for group in ("field", "uniform_interface") for key in FLUX_JUMP_KEYS)
    field_for_d = any(_shown_lower(tables["field"][key], "D") for key in FIELD_ERROR_KEYS)
    relative = tables["field"]["relative_l2"]["comparison"]
    if relative["shown"] and relative["lower"] == "left":
        relative_winner = "A"
    elif relative["shown"] and relative["lower"] == "right":
        relative_winner = "D"
    else:
        relative_winner = None
    strong = {
        grid: {
            "A": strong_form_status(tables[f"grid:{grid}"]["strong_form_rmse"]["A"], float(tables[f"grid:{grid}"]["strong_form_rmse"]["C"])),
            "D": strong_form_status(tables[f"grid:{grid}"]["strong_form_rmse"]["D"], float(tables[f"grid:{grid}"]["strong_form_rmse"]["C"])),
        }
        for grid in GRID_NAMES
    }
    temperature_strong_ok = all(not strong[grid]["A"]["worsened"] and bool(strong[grid]["A"]["within_tolerance"]) for grid in GRID_NAMES)
    flux_strong_ok = all(not strong[grid]["D"]["worsened"] and bool(strong[grid]["D"]["within_tolerance"]) for grid in GRID_NAMES)
    full = "[0, 0.1]"
    energy_comparison = absolute_energy[full]["global_raw"]["comparison"]
    if energy_comparison["shown"] and energy_comparison["lower"] == "left":
        energy_winner = "A"
    elif energy_comparison["shown"] and energy_comparison["lower"] == "right":
        energy_winner = "D"
    else:
        energy_winner = None
    choice = choose_extended_baseline(
        temperature_coupling,
        flux_coupling,
        field_for_d,
        temperature_strong_ok,
        flux_strong_ok,
        energy_winner,
    )
    if choice["variant"] == "temperature":
        choice["seed"] = representative_seed(tables["field"]["temperature_jump_rmse"]["A"])
    elif choice["variant"] == "both":
        choice["seed"] = representative_seed(tables["uniform_interface"]["flux_mismatch_rmse"]["D"])
    else:
        choice["seed"] = None
    references = _reference_numbers()
    nonlinear = nonlinear_conductivity_ready(
        bool(choice["variant"] == "temperature"),
        temperature_strong_ok,
        float(tables["field"]["temperature_jump_max"]["A"]["mean"]),
        float(references["e48_field"]["temperature_jump_max"]),
    )
    return {
        "temperature_coupling_shown": temperature_coupling,
        "flux_coupling_shown": flux_coupling,
        "field_shown_for_d": field_for_d,
        "relative_l2_winner": relative_winner,
        "temperature_strong_ok": temperature_strong_ok,
        "flux_strong_ok": flux_strong_ok,
        "energy_abs_winner": energy_winner,
        "strong_form": strong,
        "checkpoint": choice,
        "nonlinear": nonlinear,
    }


def _catalog(energy_order: list[str]) -> list[tuple[str, str, str, object]]:
    entries: list[tuple[str, str, str, object]] = []
    for key in FIELD_KEYS:
        better = "none" if key == "flux_scale" else "lower"
        entries.append(("field", key, better, lambda run, metric: run["field"][metric]))
    for key in UNIFORM_KEYS:
        better = "none" if key == "flux_scale" else "lower"
        entries.append(("uniform_interface", key, better, lambda run, metric: run["uniform_interface"][metric]))
    for window, _label in WINDOW_LABELS:
        for key in WINDOW_KEYS:
            entries.append((f"window:{window}", key, "lower", lambda run, metric, name=window: run["uniform_interface"][name][metric]))
    for grid in GRID_NAMES:
        require_single_grid([grid])
        for key in GRID_KEYS:
            entries.append((f"grid:{grid}", key, "lower", lambda run, metric, name=grid: run["grids"][name][metric]))
    for region in ("target", "control"):
        for key in REGION_KEYS:
            entries.append((f"region:{region}", key, "lower", lambda run, metric, name=region: run["regions"][name][metric]))
    for interval in energy_order:
        for key in ENERGY_KEYS:
            entries.append(
                (
                    f"energy:{interval}",
                    key,
                    "closer_to_zero",
                    lambda run, metric, name=interval: _energy_row(run["energy"], name)[metric],
                )
            )
    return entries


def _assert_run_protocol(grouped, control, samples, config, audit, output_dir: Path) -> dict:
    fingerprints = {run["start_fingerprint"] for group in grouped.values() for run in group}
    fingerprints.add(control["start_fingerprint"])
    if fingerprints != {config["start_fingerprint"]}:
        raise RuntimeError(f"стартовые веса различаются: {fingerprints}")
    for seed in SEEDS:
        pair = [run for group in grouped.values() for run in group if int(run["seed"]) == seed]
        if len(pair) != 2:
            raise RuntimeError(f"seed {seed}: нет пары A/D")
        if pair[0]["checksums"]["base_x"] != pair[1]["checksums"]["base_x"] or pair[0]["checksums"]["base_t"] != pair[1]["checksums"]["base_t"]:
            raise RuntimeError(f"seed {seed}: A и D получили разные внутренние точки")
        if pair[0]["checksums"]["base_x_2"] != pair[1]["checksums"]["base_x_2"] or pair[0]["checksums"]["interface_t"] != pair[1]["checksums"]["interface_t"]:
            raise RuntimeError(f"seed {seed}: замороженная или вторая сетка разошлась внутри пары")
        if pair[0]["checksums"]["base_x"] != samples["per_seed"][str(seed)]["base_x"]:
            raise RuntimeError(f"seed {seed}: checksum прогона не совпал с samples.json")
        if pair[0]["final_fingerprint"] == pair[1]["final_fingerprint"]:
            raise RuntimeError(f"seed {seed}: конечные веса A и D совпали")
        for run in pair:
            if run["coefficients"] != config[run["variant"]]:
                raise RuntimeError(f"seed {seed}: коэффициенты отличаются от E4.11")
            if run["letter"] != LETTERS[run["variant"]]:
                raise RuntimeError(f"seed {seed}: буква варианта {run['letter']}")
            if not bool(run["finite"]):
                raise RuntimeError(f"seed {seed}: неконечные потери")
            _reject_nonfinite_metrics(run)
    interior = [samples["per_seed"][str(seed)]["base_x"] for seed in SEEDS]
    if len(set(interior)) != len(SEEDS):
        raise RuntimeError("внутренние точки seed совпали")
    if len({samples["per_seed"][str(seed)]["interface_t"] for seed in SEEDS}) != 1:
        raise RuntimeError("интерфейсная сетка разошлась между seed")
    if len({samples["per_seed"][str(seed)]["local_x"] for seed in SEEDS}) != 1:
        raise RuntimeError("локальные точки разошлись между seed")
    for run in (item for group in grouped.values() for item in group):
        saved = torch.load(output_dir / run["variant"] / f"seed_{run['seed']}" / "checkpoint.pt", map_location="cpu", weights_only=False)
        paths = find_optimizer_state(saved)
        if paths:
            raise RuntimeError(f"checkpoint {run['variant']} seed {run['seed']} хранит состояние оптимизатора")
        if int(run["seed"]) in NEW_SEEDS:
            probe = run["optimizer_probe"]
            if not probe["measured_live"] or probe["moments_loaded"] or probe["load_state_dict_calls"] or probe["moment_keys_at_init"]:
                raise RuntimeError(f"seed {run['seed']}: проверка Adam не подтвердила пустое начальное состояние")
            if probe["init_checkpoint"] != str(_e410_checkpoint()):
                raise RuntimeError(f"seed {run['seed']}: инициализация взята не из E4.10 B")
            history = np.load(output_dir / run["variant"] / f"seed_{run['seed']}" / "history.npz")
            best = expected_best_checkpoint(history["total"], float(run["best_check"]["opening"]), FULL_ADAM_STEPS)
            if int(best["best_index"]) != int(run["best_index"]) or best["best_stage"] != run["best_stage"]:
                raise RuntimeError(f"seed {run['seed']}: checkpoint не совпал с повторным чтением истории")
        else:
            if run["source"] == "новый прогон E4.13":
                raise RuntimeError(f"seed {run['seed']} помечен как новый, хотя должен быть импортирован")
            _assert_imported_best(output_dir, run)
    if not audit["trainer_creates_new_adam"] or audit["trainer_loads_optimizer_state"]:
        raise RuntimeError("исходник обучения не соответствует новому Adam без загрузки моментов")
    return {
        "single_start_fingerprint": True,
        "shared_points_within_seed": True,
        "interior_differs_across_seeds": True,
        "linspace_and_frozen_points_match": True,
        "new_adam_state_empty_at_init": True,
        "imported_seeds_not_retrained": True,
        "losses_finite": True,
        "best_checkpoint_matches_history": True,
        "fd_not_in_training": True,
        "flux_sign_follows_global_x": True,
        "physics_unchanged": True,
        "coefficients_not_recomputed": True,
        "final_weights_differ_within_seed": True,
        "variants_do_not_initialize_each_other": True,
    }


def _assert_imported_best(output_dir: Path, run: dict) -> None:
    history = np.load(output_dir / run["variant"] / f"seed_{run['seed']}" / "history.npz")
    totals = [float(value) for value in history["total"]]
    index = int(run["best_index"])
    if index < 0 or index >= len(totals):
        raise RuntimeError(f"импортированный seed {run['seed']}: индекс лучшей точки вне истории")
    if index != totals.index(min(totals)):
        raise RuntimeError(f"импортированный seed {run['seed']}: лучший шаг не является первым минимумом истории")


def _assert_collocation(batches, checksums) -> None:
    saved = torch.load(_e48_dir() / "collocation.pt", map_location="cpu", weights_only=False)
    for name in BATCH_FIELDS:
        if not torch.equal(getattr(batches[0], name).detach().cpu(), saved[name]):
            raise RuntimeError(f"seed 0 не воспроизвёл {name} из E4.8")
    published = _read_json(_e411_dir() / "temperature" / "metrics.json")["checksums"]
    if checksums[0]["base_x"] != published["base_x"] or checksums[0]["base_t"] != published["base_t"]:
        raise RuntimeError("хеш seed 0 не совпал с E4.11")
    for seed in SEEDS:
        batch = batches[seed]
        if int(batch.x_interior_1.shape[0]) != N_INTERIOR or int(batch.t_left.shape[0]) != N_BOUNDARY:
            raise RuntimeError(f"seed {seed}: размер коллокации изменился")
        if int(batch.x_initial_1.shape[0]) != N_INITIAL or int(batch.t_interface.shape[0]) != N_INTERFACE:
            raise RuntimeError(f"seed {seed}: размер начального слоя или стыка изменился")
    for left in SEEDS:
        for right in SEEDS:
            if right <= left:
                continue
            if torch.equal(batches[left].x_interior_1.detach(), batches[right].x_interior_1.detach()):
                raise RuntimeError(f"seed {left} и {right} повторили внутренние x слоя 1")
            if torch.equal(batches[left].t_interior_1.detach(), batches[right].t_interior_1.detach()):
                raise RuntimeError(f"seed {left} и {right} повторили внутренние t слоя 1")
            if torch.equal(batches[left].x_interior_2.detach(), batches[right].x_interior_2.detach()):
                raise RuntimeError(f"seed {left} и {right} повторили внутренние x слоя 2")
            if not torch.equal(batches[left].t_interface.detach(), batches[right].t_interface.detach()):
                raise RuntimeError("базовая сетка стыка зависит от seed")
            if not torch.equal(batches[left].t_left.detach(), batches[right].t_left.detach()):
                raise RuntimeError("сетка левого торца зависит от seed")


def _import_published(output_dir: Path, start: str) -> None:
    source_root = _e412_dir()
    control_dir = output_dir / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "control" / "checkpoint.pt", control_dir / "checkpoint.pt")
    control = _read_json(source_root / "control" / "metrics.json")
    control["optimizer_probe"] = {
        "measured_live": False,
        "reason": "контроль E4.10 B не дообучался в E4.13",
        "checkpoint_optimizer_paths": find_optimizer_state(torch.load(control_dir / "checkpoint.pt", map_location="cpu", weights_only=False)),
    }
    if control["optimizer_probe"]["checkpoint_optimizer_paths"]:
        raise RuntimeError("контрольный checkpoint содержит состояние оптимизатора")
    _write_json(control_dir / "metrics.json", control)
    for variant in VARIANTS:
        for seed in IMPORTED_SEEDS:
            source = source_root / variant / f"seed_{seed}"
            destination = output_dir / variant / f"seed_{seed}"
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("checkpoint.pt", "history.npz", "config.json"):
                shutil.copy2(source / name, destination / name)
            metrics = _read_json(source / "metrics.json")
            train = _read_json(source / "train.json")
            original_letter = metrics["letter"]
            metrics["letter"] = LETTERS[variant]
            metrics["e412_letter"] = original_letter
            metrics["imported_from"] = "exp4_12_interface_robustness"
            saved = torch.load(destination / "checkpoint.pt", map_location="cpu", weights_only=False)
            paths = find_optimizer_state(saved)
            if paths:
                raise RuntimeError(f"импортированный checkpoint {variant} seed {seed} содержит состояние оптимизатора")
            if metrics["start_fingerprint"] != start:
                raise RuntimeError(f"E4.12 {variant} seed {seed} стартовал не с E4.10 B")
            probe = {
                "measured_live": False,
                "reason": "seed не переобучался; живое состояние Adam этого прогона уже недоступно",
                "historical_adam_moments_loaded": bool(train["adam_moments_loaded"]),
                "historical_flag_is_source_constant": True,
                "checkpoint_optimizer_paths": paths,
            }
            metrics["optimizer_probe"] = probe
            train["letter"] = LETTERS[variant]
            train["e412_letter"] = original_letter
            train["imported_from"] = "exp4_12_interface_robustness"
            train["optimizer_probe"] = probe
            train["init_source"] = str(_e410_checkpoint())
            _write_json(destination / "metrics.json", metrics)
            _write_json(destination / "train.json", train)
            _assert_imported_best(output_dir, metrics)


def _historical_optimizer_audit() -> dict:
    checkpoint = torch.load(_e410_checkpoint(), map_location="cpu", weights_only=False)
    trainer_source = inspect.getsource(train_interface_recovery)
    from thermal_protection.experiments import exp4_12_interface_robustness as published_experiment

    run_source = inspect.getsource(published_experiment._run_one)
    summary = _read_json(_e412_dir() / "summary.json")
    readme = (_e412_dir() / "README.md").read_text(encoding="utf-8")
    sentence = next(line.strip() for line in readme.splitlines() if "adam_moments_loaded" in line)
    e411 = _read_json(_e411_dir() / "config.json")
    flag = interpret_historical_adam_flag(
        bool(summary["adam_moments_loaded_all_false"]),
        '"adam_moments_loaded": False' in run_source,
    )
    return {
        "e410_checkpoint_keys": sorted(str(key) for key in checkpoint),
        "e410_optimizer_paths": find_optimizer_state(checkpoint),
        "trainer_creates_new_adam": "torch.optim.Adam(" in trainer_source,
        "trainer_loads_optimizer_state": "optimizer.load_state_dict" in trainer_source,
        "trainer_mentions_fd": "FiniteDifference" in trainer_source or "fd_reference" in trainer_source,
        "e412_writes_constant_false": '"adam_moments_loaded": False' in run_source,
        "e412_summary_key": "adam_moments_loaded_all_false",
        "e412_summary_value": bool(summary["adam_moments_loaded_all_false"]),
        "e412_readme_sentence": sentence,
        "e412_flag_interpretation": flag,
        "e410_final_adam_lr": float(e411["e410_final_adam_lr"]),
        "new_adam_lr": float(e411["adam_lr"]),
        "what_e412_checked": (
            "Константа False в train.json, отсутствие ключа optimizer в checkpoint E4.10 "
            "и отсутствие optimizer.load_state_dict в исходнике обучения. "
            "optimizer.state в момент создания Adam не снимался."
        ),
    }


def _assert_displayed_coefficients(config: dict) -> None:
    for variant, expected in DISPLAYED.items():
        if variant == "lambda_local":
            continue
        for key, text in expected.items():
            if f"{float(config[variant][key]):.4e}" != text:
                raise RuntimeError(f"{variant}.{key} отображается не как {text}")
    if f"{float(config['lambda_local']):.4e}" != DISPLAYED["lambda_local"]:
        raise RuntimeError("lambda_local отображается не как 2.0567e-08")
    if int(config["adam_steps"]) != 1500 or int(config["lbfgs_steps"]) != 10:
        raise RuntimeError("бюджет обучения отличается от E4.11")
    if float(config["adam_lr"]) != 6.25e-5 or float(config["clip_norm"]) != 1.0:
        raise RuntimeError("скорость Adam или обрезка градиента изменились")


def _assert_loss_has_no_fd() -> None:
    from thermal_protection.losses import interface_recovery as recovery_loss

    source = inspect.getsource(recovery_loss)
    if "FiniteDifference" in source or "fd_reference" in source:
        raise RuntimeError("интерфейсная потеря ссылается на FD")


def _assert_history_finite(history) -> None:
    for name, values in history.as_arrays().items():
        if name == "stage":
            continue
        if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
            raise RuntimeError(f"неконечная история: {name}")


def _reject_nonfinite_metrics(bundle: dict) -> None:
    def walk(value, label: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{label}.{key}")
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{label}[{index}]")
            return
        if isinstance(value, (float, int)) and not isinstance(value, bool) and not math.isfinite(float(value)):
            raise RuntimeError(f"{label} не конечен")

    for key in ("field", "grids", "regions", "uniform_interface", "energy"):
        walk(bundle[key], key)


def _stability_rows(tables: dict) -> list[dict]:
    rows = []
    keys = (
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
    for group, key in [*keys, *[(f"grid:{grid}", "strong_form_rmse") for grid in GRID_NAMES]]:
        rows.append({"name": f"{group}:{key}", "left_std": float(tables[group][key]["A"]["std"]), "right_std": float(tables[group][key]["D"]["std"])})
    return rows


def _shown_lower(row: dict, letter: str) -> bool:
    side = {"A": "left", "D": "right"}[letter]
    return bool(row["comparison"]["shown"]) and row["comparison"]["lower"] == side


def _write_metric_csv(path: Path, summary: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "metric", "letter", "seed", "value", "mean", "std"])
        for group, metrics in summary["tables"].items():
            for metric, row in metrics.items():
                for letter in ("A", "D"):
                    for seed, value in zip(row[letter]["seeds"], row[letter]["values"], strict=True):
                        writer.writerow([group, metric, letter, seed, value, row[letter]["mean"], row[letter]["std"]])
                writer.writerow([group, metric, "C", "", row["C"], row["C"], ""])


def _write_paired_csv(path: Path, summary: dict) -> None:
    seeds = summary["seeds"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "group",
                "metric",
                "better_rule",
                *[f"d_seed_{seed}" for seed in seeds],
                "mean",
                "std",
                "median",
                "a_better",
                "d_better",
                "ties",
                "ci_low",
                "ci_high",
                "t_critical",
                "df",
                "alpha",
                "interval_method",
            ]
        )
        for group, metrics in summary["paired"].items():
            for metric, row in metrics.items():
                interval = row["interval"]
                writer.writerow(
                    [
                        group,
                        metric,
                        row["better_rule"],
                        *row["differences"],
                        row["mean"],
                        row["std"],
                        row["median"],
                        "" if row["a_better"] is None else row["a_better"],
                        "" if row["d_better"] is None else row["d_better"],
                        "" if row["ties"] is None else row["ties"],
                        interval["low"],
                        interval["high"],
                        interval["t_critical"],
                        interval["df"],
                        interval["alpha"],
                        interval["method"],
                    ]
                )


def _write_absolute_csv(path: Path, summary: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["interval", "metric", "letter", "seed", "signed", "absolute", "mean_absolute", "std_absolute", "signed_mean"])
        for interval, metrics in summary["absolute_energy"].items():
            for metric, row in metrics.items():
                for letter in ("A", "D"):
                    side = row[letter]
                    for seed, signed, absolute in zip(side["seeds"], side["signed_values"], side["absolute_values"], strict=True):
                        writer.writerow([interval, metric, letter, seed, signed, absolute, side["mean_absolute"], side["std_absolute"], side["signed_mean"]])
                writer.writerow([interval, metric, "C", "", row["C_signed"], row["C_absolute"], row["C_absolute"], "", row["C_signed"]])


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
        strong_panels.extend(_panels(tables[f"grid:{grid}"], tuple((key, f"{label}, {grid}") for key, label in GRID_LABELS if key in {"strong_form_rmse", "layer_1_rmse", "layer_2_rmse"})))
    save_seed_spread(strong_panels, figures / "strong_form_spread.png", "Strong-form по сеткам")
    full = "[0, 0.1]"
    save_seed_spread(_panels(tables[f"energy:{full}"], ENERGY_LABELS), figures / "energy_spread.png", f"Энергия {full}")
    paired_rows = []
    for group, key, label in PAIRED_FIGURE_KEYS:
        interval = summary["paired"][group][key]["interval"]
        paired_rows.append({"label": label, "mean": interval["mean"], "low": interval["low"], "high": interval["high"]})
    full_abs = summary["paired"][f"absolute:{full}"]["global_raw"]["interval"]
    paired_rows.append({"label": "|глобальный raw| [0, 0.1]", "mean": full_abs["mean"], "low": full_abs["low"], "high": full_abs["high"]})
    save_paired_intervals(paired_rows, figures / "paired_intervals.png", "Средняя парная разность, 95% интервал Стьюдента")
    histories = {}
    for variant, title in (("temperature", "A, температура"), ("both", "D, температура и поток")):
        series = {}
        for seed in SEEDS:
            path = output_dir / variant / f"seed_{seed}" / "history.npz"
            history = np.load(path, allow_pickle=True)
            series[f"seed {seed}"] = np.asarray(history["total"], dtype=np.float64)
        histories[title] = series
    save_history_overlay(histories, figures / "history_total.png")


def _panels(table: dict, labels: tuple[tuple[str, str], ...]) -> list[dict[str, object]]:
    return [{"title": label, "series": {"A": table[key]["A"], "D": table[key]["D"]}, "control": table[key]["C"]} for key, label in labels]


def _run_row(run: dict) -> dict:
    return {
        "letter": run["letter"],
        "variant": run["variant"],
        "seed": None if run["seed"] is None else int(run["seed"]),
        "source": run["source"],
        "best_index": run["best_index"],
        "best_stage": run["best_stage"],
        "train_seconds": run["train_seconds"],
        "finite": bool(run["finite"]),
        "start_fingerprint": run["start_fingerprint"],
        "final_fingerprint": run.get("final_fingerprint"),
        "optimizer_probe": run.get("optimizer_probe"),
    }


def _output_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_13_extended_robustness"


def _e412_dir() -> Path:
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


if __name__ == "__main__":
    main()
