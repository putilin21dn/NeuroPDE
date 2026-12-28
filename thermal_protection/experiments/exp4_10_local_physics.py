"""Эксперимент 4.10: локальная strong-form добавка к E4.8 seed 0.

A — checkpoint без дообучения. B — та же сеть с потерей в окне
``0.0001 <= t < 0.001``, ``|x-ξ| < 0.005``. C — тот же бюджет и тот же λ,
но окно ``0.01 <= t < 0.02``. B и C стартуют с одного checkpoint и не
продолжают друг друга. FD-эталон в обучение не входит.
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

from thermal_protection.collocation.local_band import (
    CONTROL_BAND,
    TARGET_BAND,
    LocalBand,
    LocalPoints,
    local_audit,
    sample_local_band,
    validate_local_points,
)
from thermal_protection.evaluation.local_physics import (
    assess_outcome,
    choose_diagnostic,
    held_out_strong_form,
    is_promising,
    region_stats,
)
from thermal_protection.evaluation.residual_localization import (
    RATIO_FLOOR,
    compare_cells,
    interface_coupling,
    interface_refined_axes,
    layer_balance_rows,
    residual_field,
    scan_models,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.experiments.exp4_8_multichannel_time import RELOAD_TOLERANCE
from thermal_protection.experiments.exp4_9_residual_localization import (
    EXTRA_TOLERANCE,
    _e43_checkpoint,
    _e48_checkpoint,
    _e48_dir,
    _load_batch,
    _load_models,
    _load_reference,
    _published_score,
    _published_weights,
    _score_pair,
)
from thermal_protection.experiments.exp4_10_report import write_report
from thermal_protection.experiments.exp4_two_layer_transient import HIDDEN_DIM, NUM_HIDDEN_LAYERS
from thermal_protection.losses.local_physics import lambda_from_physics_fraction, local_physics_loss, weighted_physics
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.models.multichannel_time import build_multichannel_pair
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.local_physics import (
    CLIP_NORM,
    max_state_gap,
    parameter_grad_norm,
    state_fingerprint,
    train_local_continuation,
)
from thermal_protection.visualization.local_physics import (
    save_continuation_history,
    save_energy_groups,
    save_labeled_bars,
    save_region_bars,
)
from thermal_protection.visualization.residual_localization import (
    save_difference_and_ratio,
    save_interface_flux,
    save_residual_maps,
)

DIAGNOSTIC_ADAM_STEPS = 300
FULL_ADAM_STEPS = 1500
FULL_LBFGS_STEPS = 10
N_LOCAL = 1024
LOCAL_SEED = 0
ALPHAS = (0.1, 0.3)
DIAGNOSTIC_LOG_EVERY = 50
FULL_LOG_EVERY = 250
SANITY_RELATIVE_TOLERANCE = 5e-3
MODEL_ORDER = ("E4.3 B", "A", "B", "C")


def main() -> None:
    arguments = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.10 требует CUDA-интерпретатор предыдущих прогонов")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_10_local_physics_loss"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}, gpu: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)
    print(f"executable: {sys.executable}", flush=True)
    if arguments.phase in {"all", "probe"}:
        _probe(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "reproduce"}:
        _reproduce(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "diagnose"}:
        _require(output_dir / "probe.json")
        _require(output_dir / "reproduction.json")
        _diagnose(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "train"}:
        _require(output_dir / "diagnostic.json")
        _train(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "evaluate"}:
        _require(output_dir / "target" / "checkpoint.pt")
        _require(output_dir / "control" / "checkpoint.pt")
        _evaluate(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "report"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.10")
    parser.add_argument(
        "--phase",
        default="all",
        choices=("all", "probe", "reproduce", "diagnose", "train", "evaluate", "report"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _probe(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "probe.json"
    if target.is_file() and (output_dir / "config.json").is_file() and not force:
        print("масштаб локальной потери уже записан", flush=True)
        return
    weights = _published_weights()
    batch = _load_batch(_e48_dir() / "collocation.pt", device)
    points_target = sample_local_band(problem, TARGET_BAND, N_LOCAL, LOCAL_SEED, device)
    points_control = sample_local_band(problem, CONTROL_BAND, N_LOCAL, LOCAL_SEED, device)
    _save_points(points_target, output_dir / "points_target.pt")
    _save_points(points_control, output_dir / "points_control.pt")
    audit_target = local_audit(points_target, problem)
    audit_control = local_audit(points_control, problem)
    if not audit_target["counts_equal"] or not audit_control["counts_equal"]:
        raise RuntimeError("local layers do not have equal counts")
    if audit_target["count_layer_1"] != audit_control["count_layer_1"]:
        raise RuntimeError("target and control do not have the same number of points")
    model_1, model_2 = _fresh_pair(problem, device, _checkpoint_state())
    start_fingerprint = _pair_fingerprint(model_1, model_2)
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    local_target = local_physics_loss(model_1, model_2, points_target, problem)
    local_control = local_physics_loss(model_1, model_2, points_control, problem)
    physics = weighted_physics(components, weights)
    target_mse = float(local_target.detach())
    control_mse = float(local_control.detach())
    base_total = float(components.weighted(weights).detach())
    del components, local_target, local_control
    alphas: dict[str, dict[str, float]] = {}
    for alpha in ALPHAS:
        factor = lambda_from_physics_fraction(alpha, physics, target_mse)
        fraction_target = factor * target_mse / physics
        fraction_control = factor * control_mse / physics
        fresh_components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
        grad_base = parameter_grad_norm(model_1, model_2, fresh_components.weighted(weights))
        fresh_local = local_physics_loss(model_1, model_2, points_target, problem)
        grad_local = parameter_grad_norm(model_1, model_2, fresh_local * factor)
        if _pair_fingerprint(model_1, model_2) != start_fingerprint:
            raise RuntimeError("gradient probe changed the checkpoint weights")
        alphas[f"{alpha:.1f}"] = {
            "lambda_local": factor,
            "target_fraction": fraction_target,
            "control_fraction": fraction_control,
            "grad_norm_base": grad_base,
            "grad_norm_local_term": grad_local,
            "grad_ratio": grad_local / max(grad_base, 1e-12),
        }
        print(
            f"α={alpha:.1f}: λ={factor:.6e}, доля цели {fraction_target:.3f}, "
            f"доля контроля {fraction_control:.3f}, градиенты base {grad_base:.3e} local {grad_local:.3e}",
            flush=True,
        )
    learning_rate = _continuation_learning_rate()
    config = {
        "n_local": N_LOCAL,
        "local_seed": LOCAL_SEED,
        "alphas": list(ALPHAS),
        "diagnostic_adam_steps": DIAGNOSTIC_ADAM_STEPS,
        "full_adam_steps": FULL_ADAM_STEPS,
        "full_lbfgs_steps": FULL_LBFGS_STEPS,
        "adam_lr": learning_rate,
        "adam_lr_source": "последний Adam-шаг history.npz E4.8; моменты Adam в checkpoint не хранятся",
        "clip_norm": CLIP_NORM,
        "weights": weights,
        "include_initial": False,
        "target_band": TARGET_BAND.as_dict(),
        "control_band": CONTROL_BAND.as_dict(),
        "lambda_formula": "alpha * (w1 L1 + w2 L2) / (MSE(R1_local) + MSE(R2_local)), заморожено на checkpoint",
        "same_lambda_for_control": True,
        "start_fingerprint": start_fingerprint,
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "tf32": False,
        "hidden_dim": HIDDEN_DIM,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "open_inset": 1e-6,
    }
    _write_json(output_dir / "config.json", config)
    _write_json(
        target,
        {
            "weighted_physics": physics,
            "base_total": base_total,
            "local_target": target_mse,
            "local_control": control_mse,
            "alphas": alphas,
            "audit_target": audit_target,
            "audit_control": audit_control,
            "base_interior_checksum": _checksum(batch.x_interior_1),
            "base_time_checksum": _checksum(batch.t_interior_1),
            "start_fingerprint": start_fingerprint,
            "fingerprint_unchanged_by_probe": True,
            "trainer_has_no_reference_argument": "reference" not in inspect.signature(train_local_continuation).parameters,
        },
    )


def _reproduce(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "reproduction.json"
    if target.is_file() and not force:
        print("повторная оценка checkpoint уже записана", flush=True)
        return
    reference = _load_reference(problem)
    tolerances = {**RELOAD_TOLERANCE, **EXTRA_TOLERANCE}
    rows = {}
    for name, kind, checkpoint, published_name in (
        ("e4_3_b", "hard", _e43_checkpoint(), "e4_3_b"),
        ("e4_8", "multichannel", _e48_checkpoint(), "e4_8"),
    ):
        print(f"оценка {name}", flush=True)
        model_1, model_2 = _load_models(kind, problem, device, checkpoint)
        score = _score_pair(model_1, model_2, problem, reference, device)
        published = _published_score(published_name)
        gaps = {key: abs(float(score[key]) - float(published[key])) for key in tolerances}
        mismatches = {key: gaps[key] for key, tolerance in tolerances.items() if gaps[key] > tolerance}
        rows[name] = {"score": score, "gaps": gaps, "mismatches": mismatches, "checkpoint": str(checkpoint)}
        del model_1, model_2
        torch.cuda.empty_cache()
        if mismatches:
            _write_json(target, {"accepted": False, "models": rows})
            raise RuntimeError(f"повторная оценка {name} разошлась с опубликованной: {mismatches}")
        print(name + ": " + ", ".join(f"{key} Δ={gaps[key]:.3e}" for key in gaps), flush=True)
    _write_json(
        target,
        {
            "accepted": True,
            "device": device.type,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "models": rows,
        },
    )


def _diagnose(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "diagnostic.json"
    if target.is_file() and not force and all((_alpha_dir(output_dir, alpha) / "metrics.json").is_file() for alpha in ALPHAS):
        if not (output_dir / "decision.json").is_file():
            payload = _read_json(target)
            decision = choose_diagnostic(payload["rows"])
            decision["adam_steps"] = FULL_ADAM_STEPS if decision["full_budget"] else DIAGNOSTIC_ADAM_STEPS
            decision["lbfgs_steps"] = FULL_LBFGS_STEPS if decision["full_budget"] else 0
            _write_json(output_dir / "decision.json", decision)
        print("короткие прогоны уже записаны", flush=True)
        return
    config = _read_json(output_dir / "config.json")
    probe = _read_json(output_dir / "probe.json")
    reproduction = _read_json(output_dir / "reproduction.json")
    if not reproduction.get("accepted"):
        raise RuntimeError("диагностика не начинается: checkpoint не воспроизвели опубликованные метрики")
    reference = _load_reference(problem)
    batch = _load_batch(_e48_dir() / "collocation.pt", device)
    points = _load_points(output_dir / "points_target.pt", device, TARGET_BAND)
    validate_local_points(points, problem)
    baseline_1, baseline_2 = _fresh_pair(problem, device, _checkpoint_state())
    _assert_start(baseline_1, baseline_2, config)
    before_target = held_out_strong_form(baseline_1, baseline_2, problem, TARGET_BAND, device)
    before_control = held_out_strong_form(baseline_1, baseline_2, problem, CONTROL_BAND, device)
    before_score = reproduction["models"]["e4_8"]["score"]
    del baseline_1, baseline_2
    torch.cuda.empty_cache()
    rows = []
    for alpha in ALPHAS:
        directory = _alpha_dir(output_dir, alpha)
        key = f"{alpha:.1f}"
        factor = float(probe["alphas"][key]["lambda_local"])
        if (directory / "metrics.json").is_file() and not force:
            rows.append(_read_json(directory / "metrics.json")["diagnostic_row"])
            continue
        print(f"диагностика α={alpha:.1f}, Adam {DIAGNOSTIC_ADAM_STEPS}", flush=True)
        row = _run_continuation(
            problem,
            device,
            batch,
            points,
            TARGET_BAND,
            alpha,
            factor,
            DIAGNOSTIC_ADAM_STEPS,
            0,
            float(config["adam_lr"]),
            config,
            directory,
            reference,
            before_target,
            before_control,
            before_score,
        )
        rows.append(row)
        torch.cuda.empty_cache()
    payload = {
        "adam_steps": DIAGNOSTIC_ADAM_STEPS,
        "lbfgs_steps": 0,
        "target_rmse_before": before_target,
        "control_rmse_before": before_control,
        "relative_l2_before": float(before_score["relative_l2"]),
        "flux_rmse_0_001_before": float(before_score["flux_rmse_0_001"]),
        "rows": rows,
    }
    _write_json(target, payload)
    decision = choose_diagnostic(rows)
    decision["adam_steps"] = FULL_ADAM_STEPS if decision["full_budget"] else DIAGNOSTIC_ADAM_STEPS
    decision["lbfgs_steps"] = FULL_LBFGS_STEPS if decision["full_budget"] else 0
    _write_json(output_dir / "decision.json", decision)
    print(
        f"выбран α={decision['alpha']}, полный бюджет={decision['full_budget']}, причина={decision['reason']}",
        flush=True,
    )


def _train(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target_metrics = output_dir / "target" / "metrics.json"
    control_metrics = output_dir / "control" / "metrics.json"
    if target_metrics.is_file() and control_metrics.is_file() and not force:
        print("официальные прогоны B и C уже записаны", flush=True)
        return
    decision = _read_json(output_dir / "decision.json")
    config = _read_json(output_dir / "config.json")
    diagnostic = _read_json(output_dir / "diagnostic.json")
    alpha = float(decision["alpha"])
    factor = float(decision["lambda_local"])
    adam_steps = int(decision["adam_steps"])
    lbfgs_steps = int(decision["lbfgs_steps"])
    if decision["full_budget"]:
        reference = _load_reference(problem)
        batch = _load_batch(_e48_dir() / "collocation.pt", device)
        before_score = _read_json(output_dir / "reproduction.json")["models"]["e4_8"]["score"]
        points_target = _load_points(output_dir / "points_target.pt", device, TARGET_BAND)
        print(f"полный прогон B, α={alpha}, Adam {adam_steps}, LBFGS {lbfgs_steps}", flush=True)
        _run_continuation(
            problem,
            device,
            batch,
            points_target,
            TARGET_BAND,
            alpha,
            factor,
            adam_steps,
            lbfgs_steps,
            float(config["adam_lr"]),
            config,
            output_dir / "target",
            reference,
            float(diagnostic["target_rmse_before"]),
            float(diagnostic["control_rmse_before"]),
            before_score,
        )
        torch.cuda.empty_cache()
        points_control = _load_points(output_dir / "points_control.pt", device, CONTROL_BAND)
        print(f"полный прогон C, тот же λ, Adam {adam_steps}, LBFGS {lbfgs_steps}", flush=True)
        _run_continuation(
            problem,
            device,
            batch,
            points_control,
            CONTROL_BAND,
            alpha,
            factor,
            adam_steps,
            lbfgs_steps,
            float(config["adam_lr"]),
            config,
            output_dir / "control",
            reference,
            float(diagnostic["target_rmse_before"]),
            float(diagnostic["control_rmse_before"]),
            before_score,
        )
    else:
        source = _alpha_dir(output_dir, alpha)
        _require(source / "checkpoint.pt")
        _copy_run(source, output_dir / "target")
        print("полный бюджет не запущен: B — выбранный короткий прогон", flush=True)
        reference = _load_reference(problem)
        batch = _load_batch(_e48_dir() / "collocation.pt", device)
        before_score = _read_json(output_dir / "reproduction.json")["models"]["e4_8"]["score"]
        points_control = _load_points(output_dir / "points_control.pt", device, CONTROL_BAND)
        print(f"контрольный прогон C на том же коротком бюджете, Adam {adam_steps}", flush=True)
        _run_continuation(
            problem,
            device,
            batch,
            points_control,
            CONTROL_BAND,
            alpha,
            factor,
            adam_steps,
            lbfgs_steps,
            float(config["adam_lr"]),
            config,
            output_dir / "control",
            reference,
            float(diagnostic["target_rmse_before"]),
            float(diagnostic["control_rmse_before"]),
            before_score,
        )
    fingerprints = {
        "target": _read_json(output_dir / "target" / "metrics.json")["start_fingerprint"],
        "control": _read_json(output_dir / "control" / "metrics.json")["start_fingerprint"],
        "checkpoint": config["start_fingerprint"],
    }
    if len(set(fingerprints.values())) != 1:
        raise RuntimeError(f"B и C стартовали с разных весов: {fingerprints}")


def _run_continuation(
    problem: TwoLayerTransient,
    device: torch.device,
    batch,
    points: LocalPoints,
    band: LocalBand,
    alpha: float,
    factor: float,
    adam_steps: int,
    lbfgs_steps: int,
    learning_rate: float,
    config: dict,
    directory: Path,
    reference,
    before_target: float,
    before_control: float,
    before_score: dict,
) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    weights = {key: float(value) for key, value in config["weights"].items()}
    checksums = {
        "base_x": _checksum(batch.x_interior_1),
        "base_t": _checksum(batch.t_interior_1),
        "local_x1": _checksum(points.x_1),
        "local_t1": _checksum(points.t_1),
    }
    model_1, model_2 = _fresh_pair(problem, device, _checkpoint_state())
    _assert_start(model_1, model_2, config)
    start_fingerprint = _pair_fingerprint(model_1, model_2)
    set_seed(LOCAL_SEED)
    started = time.perf_counter()
    trained = train_local_continuation(
        model_1,
        model_2,
        batch,
        points,
        problem,
        weights,
        factor,
        adam_epochs=adam_steps,
        adam_lr=learning_rate,
        lbfgs_steps=lbfgs_steps,
        log_every=DIAGNOSTIC_LOG_EVERY if lbfgs_steps == 0 and adam_steps <= DIAGNOSTIC_ADAM_STEPS else FULL_LOG_EVERY,
        include_initial=False,
    )
    train_seconds = time.perf_counter() - started
    if _checksum(batch.x_interior_1) != checksums["base_x"] or _checksum(points.x_1) != checksums["local_x1"]:
        raise RuntimeError("training changed collocation coordinates")
    if _checksum(batch.t_interior_1) != checksums["base_t"] or _checksum(points.t_1) != checksums["local_t1"]:
        raise RuntimeError("training changed collocation times")
    model_1.eval()
    model_2.eval()
    after_target = held_out_strong_form(model_1, model_2, problem, TARGET_BAND, device)
    after_control = held_out_strong_form(model_1, model_2, problem, CONTROL_BAND, device)
    model_1.load_state_dict(trained.final_state[0])
    model_2.load_state_dict(trained.final_state[1])
    final_target = held_out_strong_form(model_1, model_2, problem, TARGET_BAND, device)
    model_1.load_state_dict(trained.best_state[0])
    model_2.load_state_dict(trained.best_state[1])
    score = _score_pair(model_1, model_2, problem, reference, device)
    finite = bool(trained.finite) and all(math.isfinite(float(value)) for value in score.values() if isinstance(value, (int, float)))
    promising = is_promising(
        before_target,
        after_target,
        float(before_score["relative_l2"]),
        float(score["relative_l2"]),
        finite,
    )
    history = trained.history
    grad_norms = np.asarray(history.parameter_grad_norm, dtype=np.float64)
    best_training_local = float(history.local[trained.best_index]) if trained.best_index >= 0 else float(trained.opening["local"])
    row = {
        "alpha": alpha,
        "lambda_local": factor,
        "band": band.name,
        "directory": str(directory),
        "finite": finite,
        "promising": promising,
        "target_rmse_before": before_target,
        "target_rmse_after": after_target,
        "target_rmse_final": final_target,
        "control_rmse_before": before_control,
        "control_rmse_after": after_control,
        "relative_l2_before": float(before_score["relative_l2"]),
        "relative_l2_after": float(score["relative_l2"]),
        "flux_rmse_0_001_before": float(before_score["flux_rmse_0_001"]),
        "flux_rmse_0_001_after": float(score["flux_rmse_0_001"]),
        "late_relative_l2_after": float(score["late_relative_l2"]),
        "train_seconds": train_seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "best_total": trained.best_total,
        "opening_total": trained.opening["total"],
        "opening_local": trained.opening["local"],
        "opening_base": trained.opening["base"],
        "final_training_local": float(history.local[-1]),
        "best_training_local": best_training_local,
        "grad_norm_max": float(np.max(grad_norms)),
        "grad_fraction_above_clip": float(np.mean(grad_norms > 1.0)),
        "lbfgs_error": trained.lbfgs_error,
        "adam_steps": adam_steps,
        "lbfgs_steps": lbfgs_steps,
    }
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    local = local_physics_loss(model_1, model_2, points, problem)
    grad_after = {
        "base": parameter_grad_norm(model_1, model_2, components.weighted(weights)),
        "local_term": parameter_grad_norm(model_1, model_2, local * factor),
    }
    metrics = {
        "diagnostic_row": row,
        "start_fingerprint": start_fingerprint,
        "weights": weights,
        "lambda_local": factor,
        "alpha": alpha,
        "band": band.as_dict(),
        "adam_steps": adam_steps,
        "lbfgs_steps": lbfgs_steps,
        "adam_lr": learning_rate,
        "train_seconds": train_seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "opening": trained.opening,
        "lbfgs_error": trained.lbfgs_error,
        "grad_after_best": grad_after,
        "score_after_best": score,
        "checksums": checksums,
    }
    _write_json(directory / "metrics.json", metrics)
    _write_json(directory / "config.json", {"alpha": alpha, "lambda_local": factor, "band": band.as_dict(), "adam_steps": adam_steps, "lbfgs_steps": lbfgs_steps})
    np.savez_compressed(directory / "history.npz", **trained.history.as_arrays())
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "final_model_layer_1": trained.final_state[0],
            "final_model_layer_2": trained.final_state[1],
            "alpha": alpha,
            "lambda_local": factor,
            "band": band.as_dict(),
            "best_index": trained.best_index,
            "best_stage": trained.best_stage,
            "start_fingerprint": start_fingerprint,
            "seed": LOCAL_SEED,
            "n_local": N_LOCAL,
        },
        directory / "checkpoint.pt",
    )
    print(
        f"{band.name} α={alpha:.1f}: held-out цель {before_target:.6e} -> {after_target:.6e}, "
        f"L2 {float(before_score['relative_l2']):.6e} -> {float(score['relative_l2']):.6e}, promising={promising}",
        flush=True,
    )
    return row


def _evaluate(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "comparison.json"
    if target.is_file() and (output_dir / "grids.json").is_file() and not force:
        print("сравнение уже записано", flush=True)
        return
    reference = _load_reference(problem)
    models = {
        "E4.3 B": _load_models("hard", problem, device, _e43_checkpoint()),
        "A": _load_models("multichannel", problem, device, _e48_checkpoint()),
        "B": _load_saved_pair(problem, device, output_dir / "target" / "checkpoint.pt"),
        "C": _load_saved_pair(problem, device, output_dir / "control" / "checkpoint.pt"),
    }
    scores = {}
    for name in MODEL_ORDER:
        print(f"полевая оценка {name}", flush=True)
        model_1, model_2 = models[name]
        scores[name] = _score_pair(model_1, model_2, problem, reference, device)
    target_metrics = _read_json(output_dir / "target" / "metrics.json")
    control_metrics = _read_json(output_dir / "control" / "metrics.json")
    if target_metrics["start_fingerprint"] != control_metrics["start_fingerprint"]:
        raise RuntimeError("B и C записаны со стартов с разным fingerprint")
    published_a = _read_json(output_dir / "reproduction.json")["models"]["e4_8"]["score"]
    score_gap = abs(float(scores["A"]["relative_l2"]) - float(published_a["relative_l2"]))
    if score_gap > RELOAD_TOLERANCE["relative_l2"]:
        raise RuntimeError(f"оценка A в общей сетке разошлась с reproduction: {score_gap}")
    axes = {
        "800x4001": (uniform_cell_centers(800, problem.x_left, problem.x_right), uniform_times(4001, problem.t_min, problem.t_final)),
        "1600x8001": (uniform_cell_centers(1600, problem.x_left, problem.x_right), uniform_times(8001, problem.t_min, problem.t_final)),
        "interface_refined": interface_refined_axes(problem),
    }
    grids: dict[str, dict[str, object]] = {}
    for grid_name, (x_axis, time_axis) in axes.items():
        grids[grid_name] = {"n_x": int(x_axis.size), "n_t": int(time_axis.size), "models": {}}
        print(f"сетка {grid_name}: {x_axis.size} x {time_axis.size}", flush=True)
        for name in MODEL_ORDER:
            started = time.perf_counter()
            summary = scan_models(models[name][0], models[name][1], problem, x_axis, time_axis, device)
            summary["seconds"] = time.perf_counter() - started
            grids[grid_name]["models"][name] = summary
            print(f"  {name}: strong-form {summary['strong_form_rmse']:.6e}, {summary['seconds']:.1f} с", flush=True)
    _sanity_check_published_window(grids)
    regions = {
        grid_name: {
            name: {
                "target": region_stats(summary, *("[0.0001, 0.001)", "|x-ξ| < 0.005")),
                "control": region_stats(summary, *("[0.01, 0.02)", "|x-ξ| < 0.005")),
            }
            for name, summary in payload["models"].items()
        }
        for grid_name, payload in grids.items()
    }
    energy = {name: layer_balance_rows(pair[0], pair[1], problem, device, order=8) for name, pair in models.items()}
    interface_time = uniform_times(8001, problem.t_min, problem.t_final)
    interface = {}
    interface_series = {}
    for name, pair in models.items():
        coupling = interface_coupling(pair[0], pair[1], problem, interface_time, device)
        interface[name] = coupling["summary"]
        interface_series[name] = coupling["series"]
    refined_cells = {name: grids["interface_refined"]["models"][name]["cells"] for name in MODEL_ORDER}
    localization = {
        "grid": "interface_refined",
        "definition": "pooled RMSE окна, как в таблицах E4.9; strong-form успеха — полусумма RMSE слоёв того же окна",
        "A_vs_E43": compare_cells(refined_cells["E4.3 B"], refined_cells["A"]),
        "B_vs_A": compare_cells(refined_cells["A"], refined_cells["B"]),
        "C_vs_A": compare_cells(refined_cells["A"], refined_cells["C"]),
    }
    official = regions["interface_refined"]
    assessment = assess_outcome(
        float(official["A"]["target"]["strong_form_rmse"]),
        float(official["B"]["target"]["strong_form_rmse"]),
        float(official["C"]["target"]["strong_form_rmse"]),
        float(scores["A"]["relative_l2"]),
        float(scores["B"]["relative_l2"]),
        float(scores["A"]["flux_rmse_0_001"]),
        float(scores["B"]["flux_rmse_0_001"]),
        float(scores["A"]["late_relative_l2"]),
        float(scores["B"]["late_relative_l2"]),
        float(scores["A"]["temperature_jump_max"]),
        float(scores["B"]["temperature_jump_max"]),
        float(scores["A"]["flux_mismatch_rmse"]),
        float(scores["B"]["flux_mismatch_rmse"]),
    )
    decision = _read_json(output_dir / "decision.json")
    global_strong = {
        grid_name: {
            name: {
                "strong_form_rmse": float(summary["strong_form_rmse"]),
                "layer_1_rmse": float(summary["layer_1"]["rmse"]),
                "layer_2_rmse": float(summary["layer_2"]["rmse"]),
                "mae": float(summary["mae"]),
                "max_abs": float(summary["max_abs"]),
                "pooled_rmse": float(summary["pooled_rmse"]),
            }
            for name, summary in payload["models"].items()
        }
        for grid_name, payload in grids.items()
    }
    _write_json(output_dir / "grids.json", {"grids": grids})
    _write_json(output_dir / "localization.json", localization)
    _write_json(output_dir / "energy.json", {"quadrature_order": 8, "models": energy})
    _write_json(output_dir / "interface.json", {"uniform_8001": interface})
    _write_json(
        target,
        {
            "scores": scores,
            "regions": regions,
            "global_strong_form": global_strong,
            "assessment": assessment,
            "budget": decision,
            "start_fingerprints_match": _read_json(output_dir / "target" / "metrics.json")["start_fingerprint"]
            == _read_json(output_dir / "control" / "metrics.json")["start_fingerprint"],
        },
    )
    _write_figures(problem, device, output_dir, models, reference, grids, energy, interface_series, official)
    for pair in models.values():
        del pair
    torch.cuda.empty_cache()


def _write_figures(problem, device, output_dir: Path, models, reference, grids, energy, interface_series, official) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_region_bars(
        {name: {"target": float(official[name]["target"]["strong_form_rmse"]), "control": float(official[name]["control"]["strong_form_rmse"])} for name in MODEL_ORDER},
        figures / "local_region_rmse.png",
    )
    time_rows = {
        name: [(str(item["label"]), float(item["rmse"])) for item in grids["interface_refined"]["models"][name]["time_bins"]]
        for name in MODEL_ORDER
    }
    distance_rows = {
        name: [(str(item["label"]), float(item["rmse"])) for item in grids["interface_refined"]["models"][name]["distance_bins"]]
        for name in MODEL_ORDER
    }
    save_labeled_bars(time_rows, figures / "residual_time_windows.png", "RMSE невязки")
    save_labeled_bars(distance_rows, figures / "residual_distance.png", "RMSE невязки")
    save_energy_groups(energy, figures / "energy_balance.png")
    save_interface_flux(
        {name: interface_series[name] for name in ("A", "B", "C")},
        np.asarray(reference.t, dtype=np.float64),
        np.asarray(reference.interface_flux, dtype=np.float64),
        figures / "interface_flux.png",
    )
    x_plot, t_plot = _plot_axes(problem)
    fields = {}
    for name in MODEL_ORDER:
        _x, residual_1, residual_2 = residual_field(models[name][0], models[name][1], problem, x_plot, t_plot, device)
        fields[name] = (residual_1, residual_2)
    save_residual_maps(x_plot, t_plot, problem.interface, fields, figures / "residual_maps.png")
    save_difference_and_ratio(x_plot, t_plot, problem.interface, fields["A"], fields["B"], figures / "residual_B_minus_A.png", RATIO_FLOOR)
    save_difference_and_ratio(x_plot, t_plot, problem.interface, fields["A"], fields["C"], figures / "residual_C_minus_A.png", RATIO_FLOOR)
    for folder, title in (("target", "B, целевое окно"), ("control", "C, контрольное окно")):
        history_path = output_dir / folder / "history.npz"
        if history_path.is_file():
            history = np.load(history_path, allow_pickle=True)
            save_continuation_history({key: np.asarray(history[key]) for key in history.files}, figures / f"history_{folder}.png", title)


def _sanity_check_published_window(grids: dict[str, dict[str, object]]) -> None:
    published_path = Path(__file__).resolve().parents[1] / "outputs" / "exp4_9_residual_localization" / "localization.json"
    published = json.loads(published_path.read_text(encoding="utf-8"))
    cell = None
    for row in published["grids"]["interface_refined"]:
        if row["time"] == "[0.0001, 0.001)" and row["distance"] == "|x-ξ| < 0.005":
            cell = row
            break
    if cell is None:
        raise RuntimeError("в E4.9 нет целевого окна")
    current = grids["interface_refined"]["models"]
    got_e43 = float(region_stats(current["E4.3 B"], "[0.0001, 0.001)", "|x-ξ| < 0.005")["pooled_rmse"])
    got_e48 = float(region_stats(current["A"], "[0.0001, 0.001)", "|x-ξ| < 0.005")["pooled_rmse"])
    gap_e43 = abs(got_e43 - float(cell["rmse_reference"])) / float(cell["rmse_reference"])
    gap_e48 = abs(got_e48 - float(cell["rmse_candidate"])) / float(cell["rmse_candidate"])
    print(f"сверка окна E4.9: E4.3 B относительный зазор {gap_e43:.3e}, E4.8 {gap_e48:.3e}", flush=True)
    if gap_e43 > SANITY_RELATIVE_TOLERANCE or gap_e48 > SANITY_RELATIVE_TOLERANCE:
        raise RuntimeError(f"окно E4.9 не воспроизвелось: E4.3 B {gap_e43:.3e}, E4.8 {gap_e48:.3e}")


def _plot_axes(problem: TwoLayerTransient) -> tuple[np.ndarray, np.ndarray]:
    xi = float(problem.interface)
    x_axis = np.linspace(xi - 0.02, xi + 0.02, 81)
    x_axis = x_axis[np.abs(x_axis - xi) > 1e-12]
    time = np.unique(np.concatenate((np.linspace(0.0, 0.001, 41), np.linspace(0.001, 0.02, 41)[1:])))
    return x_axis, time


def _fresh_pair(problem: TwoLayerTransient, device: torch.device, state: dict):
    model_1, model_2 = build_multichannel_pair(
        problem,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    model_1.load_state_dict(state["model_layer_1"])
    model_2.load_state_dict(state["model_layer_2"])
    return model_1, model_2


def _load_saved_pair(problem: TwoLayerTransient, device: torch.device, path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    return _fresh_pair(problem, device, state)


def _checkpoint_state() -> dict:
    return torch.load(_e48_checkpoint(), map_location="cpu", weights_only=False)


def _pair_fingerprint(model_1, model_2) -> str:
    return state_fingerprint(model_1.state_dict()) + ":" + state_fingerprint(model_2.state_dict())


def _assert_start(model_1, model_2, config: dict) -> None:
    if _pair_fingerprint(model_1, model_2) != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с fingerprint checkpoint E4.8")
    state = _checkpoint_state()
    gap = max(
        max_state_gap(model_1.state_dict(), state["model_layer_1"]),
        max_state_gap(model_2.state_dict(), state["model_layer_2"]),
    )
    if gap != 0.0:
        raise RuntimeError(f"старт отличается от checkpoint на {gap}")


def _continuation_learning_rate() -> float:
    history = np.load(_e48_dir() / "full" / "multichannel" / "history.npz", allow_pickle=True)
    stages = np.asarray(history["stage"]).astype(str)
    rates = np.asarray(history["learning_rate"], dtype=np.float64)
    adam = stages == "adam"
    if not np.any(adam):
        raise RuntimeError("в истории E4.8 нет шагов Adam")
    value = float(rates[adam][-1])
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError("последний Adam learning rate E4.8 не годится")
    return value


def _save_points(points: LocalPoints, path: Path) -> None:
    torch.save(
        {
            "x_1": points.x_1.detach().cpu(),
            "t_1": points.t_1.detach().cpu(),
            "x_2": points.x_2.detach().cpu(),
            "t_2": points.t_2.detach().cpu(),
            "band": points.band.as_dict(),
            "seed": points.seed,
        },
        path,
    )


def _load_points(path: Path, device: torch.device, expected: LocalBand) -> LocalPoints:
    data = torch.load(path, map_location="cpu", weights_only=False)
    band = LocalBand(
        name=str(data["band"]["name"]),
        t_start=float(data["band"]["t_start"]),
        t_stop=float(data["band"]["t_stop"]),
        distance=float(data["band"]["distance"]),
    )
    if band != expected:
        raise RuntimeError(f"сохранённая область {band} не равна {expected}")
    points = LocalPoints(
        x_1=data["x_1"].to(device).requires_grad_(True),
        t_1=data["t_1"].to(device).requires_grad_(True),
        x_2=data["x_2"].to(device).requires_grad_(True),
        t_2=data["t_2"].to(device).requires_grad_(True),
        band=band,
        seed=int(data["seed"]),
    )
    return points


def _alpha_dir(output_dir: Path, alpha: float) -> Path:
    return output_dir / "diagnose" / f"alpha_{alpha:.1f}".replace(".", "p")


def _copy_run(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoint.pt", "history.npz", "metrics.json", "config.json"):
        shutil.copy2(source / name, dest / name)


def _checksum(tensor: torch.Tensor) -> float:
    return float(tensor.detach().sum())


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
    if isinstance(value, np.bool_):
        return bool(value)
    return value


if __name__ == "__main__":
    main()
