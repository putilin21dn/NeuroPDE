"""Эксперимент 4.11: восстановление интерфейсного сопряжения после E4.10 B.

A — checkpoint E4.10 B без дообучения. B добавляет только температурный член,
C — только член потока, D — оба. Все три стартуют с одного checkpoint и не
продолжают друг друга. Базовая потеря E4.10 не заменяется. FD-эталон в
обучение не входит.
"""

from __future__ import annotations

import argparse
import hashlib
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
    interface_audit,
    load_interface_sample,
    sample_interface_times,
    save_interface_sample,
)
from thermal_protection.collocation.local_band import TARGET_BAND
from thermal_protection.evaluation.interface_recovery import (
    VARIANTS,
    assess_variant,
    choose_variant,
    is_promising,
    select_candidate,
)
from thermal_protection.evaluation.local_physics import region_stats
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
    _score_pair,
)
from thermal_protection.experiments.exp4_10_local_physics import _fresh_pair, _load_points
from thermal_protection.experiments.exp4_11_report import write_report
from thermal_protection.experiments.exp4_two_layer_transient import HIDDEN_DIM, NUM_HIDDEN_LAYERS
from thermal_protection.losses.interface_recovery import interface_mse, interface_penalties, lambda_from_gradient_fraction
from thermal_protection.losses.local_physics import local_physics_loss, total_loss, weighted_physics
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.interface_recovery import CLIP_NORM, train_interface_recovery
from thermal_protection.training.local_physics import parameter_grad_norm, state_fingerprint
from thermal_protection.visualization.interface_recovery import save_interface_jumps, save_recovery_history
from thermal_protection.visualization.local_physics import save_energy_groups, save_labeled_bars, save_region_bars
from thermal_protection.visualization.residual_localization import save_difference_and_ratio, save_interface_flux, save_residual_maps

DIAGNOSTIC_ADAM_STEPS = 300
FULL_ADAM_STEPS = 1500
FULL_LBFGS_STEPS = 10
FRACTIONS = (0.1, 0.3, 0.5)
DIAGNOSTIC_LOG_EVERY = 50
FULL_LOG_EVERY = 250
GRADIENT_RATIO_TOLERANCE = 1e-2
SANITY_RELATIVE_TOLERANCE = 5e-3
MODEL_ORDER = ("E4.3 B", "E4.8", "A", "B", "C", "D")
VARIANT_OF = {"B": "temperature", "C": "flux", "D": "both"}
INITIAL_ADAM_LR = 6.25e-5


def main() -> None:
    arguments = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.11 требует CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_11_interface_recovery"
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
        _require(output_dir / "decision.json")
        _train(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "evaluate"}:
        for variant in VARIANTS:
            _require(output_dir / variant / "checkpoint.pt")
        _evaluate(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "report"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.11")
    parser.add_argument(
        "--phase",
        default="all",
        choices=("all", "probe", "reproduce", "diagnose", "train", "evaluate", "report"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _probe(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "probe.json"
    if target.is_file() and (output_dir / "config.json").is_file() and (output_dir / "points_interface.pt").is_file() and not force:
        print("масштаб интерфейсных членов уже записан", flush=True)
        return
    previous = _read_json(_e410_dir() / "config.json")
    chosen = _read_json(_e410_dir() / "target" / "config.json")
    weights = {key: float(value) for key, value in previous["weights"].items()}
    lambda_local = float(chosen["lambda_local"])
    batch = _load_batch(_e48_dir() / "collocation.pt", device)
    points = _load_points(_e410_dir() / "points_target.pt", device, TARGET_BAND)
    sample = sample_interface_times(problem, N_EARLY, N_LATE, device=device)
    save_interface_sample(sample, output_dir / "points_interface.pt")
    audit = interface_audit(sample, problem)
    model_1, model_2 = _fresh_pair(problem, device, _checkpoint_state())
    start_fingerprint = _pair_fingerprint(model_1, model_2)
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    local = local_physics_loss(model_1, model_2, points, problem)
    base = total_loss(components, weights, local, lambda_local)
    base_total = float(base.detach())
    physics = weighted_physics(components, weights)
    base_temperature = float(components.interface_temperature.detach())
    base_flux = float(components.interface_flux.detach())
    penalty = interface_penalties(model_1, model_2, sample, problem)
    sample_values = {
        "temperature": float(penalty.temperature.detach()),
        "flux": float(penalty.flux.detach()),
        "temperature_early": float(penalty.temperature_early.detach()),
        "temperature_late": float(penalty.temperature_late.detach()),
        "flux_early": float(penalty.flux_early.detach()),
        "flux_late": float(penalty.flux_late.detach()),
    }
    del components, local, base, penalty
    gradients = _component_gradients(model_1, model_2, batch, points, sample, problem, weights, lambda_local)
    fractions: dict[str, dict[str, float]] = {}
    for fraction in FRACTIONS:
        lambda_temperature = lambda_from_gradient_fraction(fraction, gradients["base"], gradients["sample_temperature"])
        lambda_flux = lambda_from_gradient_fraction(fraction, gradients["base"], gradients["sample_flux"])
        realized = _realized_ratios(
            model_1,
            model_2,
            sample,
            problem,
            gradients["base"],
            fraction,
            lambda_temperature,
            lambda_flux,
        )
        fractions[f"{fraction:.1f}"] = {
            "lambda_temperature": lambda_temperature,
            "lambda_flux": lambda_flux,
            **realized,
        }
        print(
            f"доля {fraction:.1f}: λ_T={lambda_temperature:.6e}, λ_q={lambda_flux:.6e}, "
            f"отношения T {realized['temperature_ratio']:.4f}, q {realized['flux_ratio']:.4f}, "
            f"вместе {realized['joint_ratio']:.4f}",
            flush=True,
        )
    corner = _corner_probe(model_1, model_2, problem, device)
    if _pair_fingerprint(model_1, model_2) != start_fingerprint:
        raise RuntimeError("gradient probe changed the checkpoint weights")
    interface_time = batch.t_interface.detach().reshape(-1)
    learning_rate = _continuation_learning_rate()
    config = {
        "n_early": N_EARLY,
        "n_late": N_LATE,
        "fractions": list(FRACTIONS),
        "diagnostic_adam_steps": DIAGNOSTIC_ADAM_STEPS,
        "full_adam_steps": FULL_ADAM_STEPS,
        "full_lbfgs_steps": FULL_LBFGS_STEPS,
        "adam_lr": learning_rate,
        "adam_lr_source": (
            "начальная скорость Adam эксперимента 4.10; последний шаг истории E4.10 меньше, "
            "потому что ReduceLROnPlateau уменьшил его у оптимизатора с моментами. "
            "Моменты в checkpoint не хранятся, новый Adam их не получает и не стартует с уже уменьшенного шага"
        ),
        "e410_final_adam_lr": _final_adam_learning_rate(),
        "clip_norm": CLIP_NORM,
        "weights": weights,
        "lambda_local": lambda_local,
        "include_initial": False,
        "target_band": TARGET_BAND.as_dict(),
        "lambda_formula": "fraction * ||grad L_base|| / ||grad L_component||, заморожено на checkpoint",
        "start_fingerprint": start_fingerprint,
        "interface_time_hash": _tensor_hash(sample.t),
        "interface_x_hash": _tensor_hash(sample.x),
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "tf32": False,
        "hidden_dim": HIDDEN_DIM,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "trainer_has_no_reference_argument": "reference" not in inspect.signature(train_interface_recovery).parameters,
    }
    _write_json(output_dir / "config.json", config)
    _write_json(
        target,
        {
            "base_total": base_total,
            "weighted_physics": physics,
            "base_interface_temperature": base_temperature,
            "base_interface_flux": base_flux,
            "sample": sample_values,
            "gradients": gradients,
            "fractions": fractions,
            "corner_t0": corner,
            "audit": audit,
            "base_interface_count": int(interface_time.numel()),
            "base_interface_includes_t0": bool(torch.any(interface_time <= 0)),
            "base_interface_min_t": float(interface_time.min()),
            "start_fingerprint": start_fingerprint,
            "fingerprint_unchanged_by_probe": True,
            "trainer_has_no_reference_argument": config["trainer_has_no_reference_argument"],
        },
    )


def _component_gradients(model_1, model_2, batch, points, sample, problem, weights, lambda_local) -> dict[str, float]:
    def base_loss():
        components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
        local = local_physics_loss(model_1, model_2, points, problem)
        return total_loss(components, weights, local, lambda_local)

    def transient_weighted():
        components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
        return components.weighted(weights)

    def local_term():
        local = local_physics_loss(model_1, model_2, points, problem)
        return local * float(lambda_local)

    def named(name: str):
        components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
        return getattr(components, name)

    def sample_term(kind: str):
        penalty = interface_penalties(model_1, model_2, sample, problem)
        return penalty.temperature if kind == "temperature" else penalty.flux

    names = {
        "base": base_loss,
        "transient_weighted": transient_weighted,
        "local_term": local_term,
        "base_interface_temperature": lambda: named("interface_temperature"),
        "base_interface_flux": lambda: named("interface_flux"),
        "weighted_base_interface_temperature": lambda: float(weights["interface_temperature"]) * named("interface_temperature"),
        "weighted_base_interface_flux": lambda: float(weights["interface_flux"]) * named("interface_flux"),
        "sample_temperature": lambda: sample_term("temperature"),
        "sample_flux": lambda: sample_term("flux"),
    }
    gradients = {name: parameter_grad_norm(model_1, model_2, builder()) for name, builder in names.items()}
    for key in gradients:
        if not math.isfinite(gradients[key]) or gradients[key] < 0.0:
            raise RuntimeError(f"gradient norm {key} is not finite and non-negative")
    if gradients["base"] <= 0.0 or gradients["sample_temperature"] <= 0.0 or gradients["sample_flux"] <= 0.0:
        raise RuntimeError("base or interface gradient norm is zero, lambda is undefined")
    return gradients


def _realized_ratios(
    model_1,
    model_2,
    sample,
    problem,
    grad_base: float,
    fraction: float,
    lambda_temperature: float,
    lambda_flux: float,
) -> dict[str, float]:
    penalty = interface_penalties(model_1, model_2, sample, problem)
    grad_temperature = parameter_grad_norm(model_1, model_2, penalty.temperature * float(lambda_temperature))
    penalty = interface_penalties(model_1, model_2, sample, problem)
    grad_flux = parameter_grad_norm(model_1, model_2, penalty.flux * float(lambda_flux))
    penalty = interface_penalties(model_1, model_2, sample, problem)
    joint = penalty.temperature * float(lambda_temperature) + penalty.flux * float(lambda_flux)
    grad_joint = parameter_grad_norm(model_1, model_2, joint)
    temperature_ratio = grad_temperature / grad_base
    flux_ratio = grad_flux / grad_base
    if abs(temperature_ratio - fraction) > GRADIENT_RATIO_TOLERANCE:
        raise RuntimeError(f"temperature gradient ratio {temperature_ratio} left the requested fraction {fraction}")
    if abs(flux_ratio - fraction) > GRADIENT_RATIO_TOLERANCE:
        raise RuntimeError(f"flux gradient ratio {flux_ratio} left the requested fraction {fraction}")
    return {
        "grad_temperature_term": grad_temperature,
        "grad_flux_term": grad_flux,
        "grad_joint_term": grad_joint,
        "temperature_ratio": temperature_ratio,
        "flux_ratio": flux_ratio,
        "joint_ratio": grad_joint / grad_base,
    }


def _corner_probe(model_1, model_2, problem: TwoLayerTransient, device: torch.device) -> dict[str, float | bool | str]:
    x = torch.full((1, 1), float(problem.interface), device=device, dtype=torch.float32, requires_grad=True)
    t = torch.zeros((1, 1), device=device, dtype=torch.float32)
    temperature, flux = interface_mse(model_1, model_2, x, t, problem)
    temperature_value = float(temperature.detach())
    flux_value = float(flux.detach())
    grad_temperature = parameter_grad_norm(model_1, model_2, temperature)
    temperature, flux = interface_mse(model_1, model_2, x, t, problem)
    grad_flux = parameter_grad_norm(model_1, model_2, flux)
    if grad_temperature > 1e-6 or grad_flux > 1e-6:
        raise RuntimeError(
            f"t = 0 всё ещё даёт градиент по весам: температура {grad_temperature}, поток {grad_flux}"
        )
    reason = (
        "при жёстком условии T = sin(πx) + t N параметр сети умножается на t, поэтому на t = 0 "
        "градиент обоих скачков по весам нулевой. Начальный наклон в ξ = 0.5 аналитически равен нулю, "
        "так что конфликт k1 и k2 в этой точке не возникает; остаток потока в float32 — константа от cos(π/2), "
        "она не обучается. Точка в дополнительную выборку не входит"
    )
    return {
        "temperature_mse": temperature_value,
        "flux_mse": flux_value,
        "grad_temperature": grad_temperature,
        "grad_flux": grad_flux,
        "excluded": True,
        "reason": reason,
    }


def _reproduce(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "reproduction.json"
    if target.is_file() and not force:
        print("повторная оценка checkpoint E4.10 B уже записана", flush=True)
        return
    reference = _load_reference(problem)
    published = _read_json(_e410_dir() / "comparison.json")["scores"]["B"]
    model_1, model_2 = _fresh_pair(problem, device, _checkpoint_state())
    model_1.eval()
    model_2.eval()
    score = _score_pair(model_1, model_2, problem, reference, device)
    tolerances = {**RELOAD_TOLERANCE, **EXTRA_TOLERANCE}
    gaps = {}
    mismatches = {}
    for key, tolerance in tolerances.items():
        if key not in published or key not in score:
            continue
        gaps[key] = abs(float(score[key]) - float(published[key]))
        if gaps[key] > tolerance:
            mismatches[key] = gaps[key]
    payload = {
        "accepted": not mismatches,
        "score": score,
        "published": {key: float(published[key]) for key in gaps},
        "gaps": gaps,
        "mismatches": mismatches,
        "checkpoint": str(_e410_checkpoint()),
    }
    _write_json(target, payload)
    if mismatches:
        raise RuntimeError(f"checkpoint E4.10 B не воспроизвёл опубликованные метрики: {mismatches}")
    print("E4.10 B: " + ", ".join(f"{key} Δ={gaps[key]:.3e}" for key in gaps), flush=True)


def _diagnose(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "diagnostic.json"
    expected = [_diagnose_dir(output_dir, variant, fraction) / "metrics.json" for variant in VARIANTS for fraction in FRACTIONS]
    if target.is_file() and all(path.is_file() for path in expected) and not force:
        if not (output_dir / "decision.json").is_file():
            _write_decision(output_dir, _read_json(target)["rows"])
        print("короткие прогоны уже записаны", flush=True)
        return
    reproduction = _read_json(output_dir / "reproduction.json")
    if not reproduction.get("accepted"):
        raise RuntimeError("диагностика не начинается: checkpoint E4.10 B не воспроизведён")
    config = _read_json(output_dir / "config.json")
    probe = _read_json(output_dir / "probe.json")
    reference = _load_reference(problem)
    batch = _load_batch(_e48_dir() / "collocation.pt", device)
    points = _load_points(_e410_dir() / "points_target.pt", device, TARGET_BAND)
    sample = load_interface_sample(output_dir / "points_interface.pt", device, problem)
    _assert_sample_hash(sample, config)
    before = reproduction["score"]
    rows = []
    for variant in VARIANTS:
        for fraction in FRACTIONS:
            directory = _diagnose_dir(output_dir, variant, fraction)
            if (directory / "metrics.json").is_file() and not force:
                rows.append(_read_json(directory / "metrics.json")["diagnostic_row"])
                continue
            lambda_temperature, lambda_flux = _coefficients(probe, variant, fraction)
            print(f"диагностика {variant}, доля {fraction:.1f}, Adam {DIAGNOSTIC_ADAM_STEPS}", flush=True)
            row = _run_recovery(
                problem,
                device,
                batch,
                points,
                sample,
                variant,
                fraction,
                lambda_temperature,
                lambda_flux,
                DIAGNOSTIC_ADAM_STEPS,
                0,
                float(config["adam_lr"]),
                config,
                directory,
                reference,
                before,
                full_budget=False,
            )
            rows.append(row)
            torch.cuda.empty_cache()
    payload = {
        "adam_steps": DIAGNOSTIC_ADAM_STEPS,
        "lbfgs_steps": 0,
        "relative_l2_before": float(before["relative_l2"]),
        "temperature_jump_before": float(before["temperature_jump_max"]),
        "flux_mismatch_before": float(before["flux_mismatch_rmse"]),
        "rows": rows,
    }
    _write_json(target, payload)
    _write_decision(output_dir, rows)


def _train(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    decision = _read_json(output_dir / "decision.json")
    config = _read_json(output_dir / "config.json")
    pending = [variant for variant in VARIANTS if force or not (output_dir / variant / "metrics.json").is_file()]
    if not pending:
        print("официальные прогоны B, C и D уже записаны", flush=True)
        _assert_official_starts(output_dir, config)
        return
    reproduction = _read_json(output_dir / "reproduction.json")
    reference = _load_reference(problem)
    batch = _load_batch(_e48_dir() / "collocation.pt", device)
    points = _load_points(_e410_dir() / "points_target.pt", device, TARGET_BAND)
    sample = load_interface_sample(output_dir / "points_interface.pt", device, problem)
    _assert_sample_hash(sample, config)
    before = reproduction["score"]
    for variant in VARIANTS:
        if variant not in pending:
            continue
        choice = decision[variant]
        directory = output_dir / variant
        if choice["full_budget"]:
            print(
                f"полный прогон {variant}, доля {float(choice['fraction']):.1f}, "
                f"Adam {FULL_ADAM_STEPS}, LBFGS {FULL_LBFGS_STEPS}",
                flush=True,
            )
            _run_recovery(
                problem,
                device,
                batch,
                points,
                sample,
                variant,
                float(choice["fraction"]),
                float(choice["lambda_temperature"]),
                float(choice["lambda_flux"]),
                FULL_ADAM_STEPS,
                FULL_LBFGS_STEPS,
                float(config["adam_lr"]),
                config,
                directory,
                reference,
                before,
                full_budget=True,
            )
            torch.cuda.empty_cache()
        else:
            source = _diagnose_dir(output_dir, variant, float(choice["fraction"]))
            _require(source / "checkpoint.pt")
            _copy_run(source, directory)
            print(f"полный бюджет не запущен: {variant} остаётся коротким прогоном", flush=True)
    _assert_official_starts(output_dir, config)


def _run_recovery(
    problem,
    device,
    batch,
    points,
    sample,
    variant: str,
    fraction: float,
    lambda_temperature: float,
    lambda_flux: float,
    adam_steps: int,
    lbfgs_steps: int,
    learning_rate: float,
    config: dict,
    directory: Path,
    reference,
    before: dict,
    full_budget: bool,
) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    weights = {key: float(value) for key, value in config["weights"].items()}
    lambda_local = float(config["lambda_local"])
    checksums = {
        "base_x": _tensor_hash(batch.x_interior_1),
        "base_t": _tensor_hash(batch.t_interior_1),
        "local_x": _tensor_hash(points.x_1),
        "interface_t": _tensor_hash(sample.t),
        "interface_x": _tensor_hash(sample.x),
    }
    if checksums["interface_t"] != config["interface_time_hash"] or checksums["interface_x"] != config["interface_x_hash"]:
        raise RuntimeError("обучающая выборка стыка не совпала с probe")
    model_1, model_2 = _fresh_pair(problem, device, _checkpoint_state())
    start_fingerprint = _pair_fingerprint(model_1, model_2)
    if start_fingerprint != config["start_fingerprint"]:
        raise RuntimeError("старт не совпал с fingerprint checkpoint E4.10 B")
    set_seed(0)
    started = time.perf_counter()
    trained = train_interface_recovery(
        model_1,
        model_2,
        batch,
        points,
        sample,
        problem,
        weights,
        lambda_local,
        lambda_temperature,
        lambda_flux,
        adam_epochs=adam_steps,
        adam_lr=learning_rate,
        lbfgs_steps=lbfgs_steps,
        log_every=DIAGNOSTIC_LOG_EVERY if lbfgs_steps == 0 and adam_steps <= DIAGNOSTIC_ADAM_STEPS else FULL_LOG_EVERY,
        include_initial=False,
    )
    train_seconds = time.perf_counter() - started
    if _tensor_hash(batch.x_interior_1) != checksums["base_x"] or _tensor_hash(sample.t) != checksums["interface_t"]:
        raise RuntimeError("обучение изменило координаты коллокации или стыка")
    if _tensor_hash(sample.x) != checksums["interface_x"]:
        raise RuntimeError("обучение изменило координату стыка")
    model_1.eval()
    model_2.eval()
    score = _score_pair(model_1, model_2, problem, reference, device)
    finite = bool(trained.finite) and all(math.isfinite(float(value)) for value in score.values())
    row: dict[str, object] = {
        "variant": variant,
        "fraction": fraction,
        "lambda_temperature": lambda_temperature,
        "lambda_flux": lambda_flux,
        "finite": finite,
        "directory": str(directory),
        "train_seconds": train_seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "best_total": trained.best_total,
        "opening_total": trained.opening["total"],
        "opening_base": trained.opening["base"],
        "opening_temperature": trained.opening["temperature"],
        "opening_flux": trained.opening["flux"],
        "adam_steps": adam_steps,
        "lbfgs_steps": lbfgs_steps,
        "full_budget": full_budget,
        "lbfgs_error": trained.lbfgs_error,
    }
    row.update(_metric_pair(before, score))
    row["promising"] = is_promising(row)
    metrics = {
        "diagnostic_row": row,
        "start_fingerprint": start_fingerprint,
        "variant": variant,
        "fraction": fraction,
        "lambda_temperature": lambda_temperature,
        "lambda_flux": lambda_flux,
        "lambda_local": lambda_local,
        "full_budget": full_budget,
        "weights": weights,
        "adam_steps": adam_steps,
        "lbfgs_steps": lbfgs_steps,
        "adam_lr": learning_rate,
        "train_seconds": train_seconds,
        "best_index": trained.best_index,
        "best_stage": trained.best_stage,
        "opening": trained.opening,
        "lbfgs_error": trained.lbfgs_error,
        "score_after_best": score,
        "checksums": checksums,
        "adam_moments_loaded": False,
    }
    _write_json(directory / "metrics.json", metrics)
    _write_json(
        directory / "config.json",
        {
            "variant": variant,
            "fraction": fraction,
            "lambda_temperature": lambda_temperature,
            "lambda_flux": lambda_flux,
            "lambda_local": lambda_local,
            "adam_steps": adam_steps,
            "lbfgs_steps": lbfgs_steps,
            "full_budget": full_budget,
        },
    )
    np.savez_compressed(directory / "history.npz", **trained.history.as_arrays())
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "final_model_layer_1": trained.final_state[0],
            "final_model_layer_2": trained.final_state[1],
            "variant": variant,
            "fraction": fraction,
            "lambda_temperature": lambda_temperature,
            "lambda_flux": lambda_flux,
            "best_index": trained.best_index,
            "best_stage": trained.best_stage,
            "start_fingerprint": start_fingerprint,
        },
        directory / "checkpoint.pt",
    )
    print(
        f"{variant} доля {fraction:.1f}: ΔT {float(before['temperature_jump_max']):.6e} -> {float(score['temperature_jump_max']):.6e}, "
        f"Δq {float(before['flux_mismatch_rmse']):.6e} -> {float(score['flux_mismatch_rmse']):.6e}, "
        f"L2 {float(score['relative_l2']):.6e}, promising={row['promising']}",
        flush=True,
    )
    return row


def _evaluate(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "comparison.json"
    if target.is_file() and (output_dir / "grids.json").is_file() and not force:
        print("сравнение уже записано", flush=True)
        return
    reference = _load_reference(problem)
    config = _read_json(output_dir / "config.json")
    models = {
        "E4.3 B": _load_models("hard", problem, device, _e43_checkpoint()),
        "E4.8": _load_models("multichannel", problem, device, _e48_checkpoint()),
        "A": _fresh_pair(problem, device, _checkpoint_state()),
        "B": _load_saved_pair(problem, device, output_dir / "temperature" / "checkpoint.pt"),
        "C": _load_saved_pair(problem, device, output_dir / "flux" / "checkpoint.pt"),
        "D": _load_saved_pair(problem, device, output_dir / "both" / "checkpoint.pt"),
    }
    for name in ("A", "B", "C", "D"):
        models[name][0].eval()
        models[name][1].eval()
    if _pair_fingerprint(*models["A"]) != config["start_fingerprint"]:
        raise RuntimeError("контрольный checkpoint A не совпал с E4.10 B")
    scores = {}
    for name in MODEL_ORDER:
        print(f"полевая оценка {name}", flush=True)
        scores[name] = _score_pair(models[name][0], models[name][1], problem, reference, device)
    _check_published_fields(scores)
    reproduction = _read_json(output_dir / "reproduction.json")["score"]
    gap = abs(float(scores["A"]["relative_l2"]) - float(reproduction["relative_l2"]))
    if gap > RELOAD_TOLERANCE["relative_l2"]:
        raise RuntimeError(f"оценка A разошлась с reproduction: {gap}")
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
    _sanity_check_e410_window(grids)
    regions = {
        grid_name: {
            name: {
                "target": region_stats(summary, "[0.0001, 0.001)", "|x-ξ| < 0.005"),
                "control": region_stats(summary, "[0.01, 0.02)", "|x-ξ| < 0.005"),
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
    refined = {name: grids["interface_refined"]["models"][name]["cells"] for name in MODEL_ORDER}
    localization = {
        "grid": "interface_refined",
        "B_vs_A": compare_cells(refined["A"], refined["B"]),
        "C_vs_A": compare_cells(refined["A"], refined["C"]),
        "D_vs_A": compare_cells(refined["A"], refined["D"]),
        "A_vs_E48": compare_cells(refined["E4.8"], refined["A"]),
    }
    strong = {name: float(grids["800x4001"]["models"][name]["strong_form_rmse"]) for name in MODEL_ORDER}
    assessments = {}
    for letter, variant in VARIANT_OF.items():
        assessments[letter] = assess_variant(
            scores["A"],
            scores[letter],
            strong["A"],
            strong[letter],
            float(scores["E4.8"]["temperature_jump_max"]),
            strong["E4.8"],
        )
        assessments[letter]["variant"] = variant
        assessments[letter]["full_budget"] = bool(_read_json(output_dir / variant / "metrics.json")["full_budget"])
        assessments[letter]["fraction"] = float(_read_json(output_dir / variant / "metrics.json")["fraction"])
    candidate = select_candidate(assessments)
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
    series_payload = {}
    for name, series in interface_series.items():
        slug = name.lower().replace(" ", "_").replace(".", "")
        for key, value in series.items():
            series_payload[f"{slug}_{key}"] = np.asarray(value)
    np.savez_compressed(output_dir / "interface_series.npz", **series_payload)
    _write_json(
        target,
        {
            "scores": scores,
            "regions": regions,
            "global_strong_form": global_strong,
            "assessments": assessments,
            "candidate": candidate,
            "start_fingerprint": config["start_fingerprint"],
        },
    )
    _write_figures(problem, device, output_dir, models, reference, grids, energy, interface_series, regions)
    for pair in models.values():
        del pair
    torch.cuda.empty_cache()


def _write_figures(problem, device, output_dir: Path, models, reference, grids, energy, interface_series, regions) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_interface_jumps(interface_series, figures / "interface_jumps.png")
    save_interface_flux(
        {name: interface_series[name] for name in ("E4.8", "A", "B", "C", "D")},
        np.asarray(reference.t, dtype=np.float64),
        np.asarray(reference.interface_flux, dtype=np.float64),
        figures / "interface_flux.png",
    )
    save_energy_groups(energy, figures / "energy_balance.png")
    official = regions["interface_refined"]
    save_region_bars(
        {
            name: {
                "target": float(official[name]["target"]["strong_form_rmse"]),
                "control": float(official[name]["control"]["strong_form_rmse"]),
            }
            for name in MODEL_ORDER
        },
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
    x_plot, t_plot = _plot_axes(problem)
    fields = {}
    for name in MODEL_ORDER:
        _x, residual_1, residual_2 = residual_field(models[name][0], models[name][1], problem, x_plot, t_plot, device)
        fields[name] = (residual_1, residual_2)
    save_residual_maps(x_plot, t_plot, problem.interface, fields, figures / "residual_maps.png")
    for letter in ("B", "C", "D"):
        save_difference_and_ratio(
            x_plot,
            t_plot,
            problem.interface,
            fields["A"],
            fields[letter],
            figures / f"residual_{letter}_minus_A.png",
            RATIO_FLOOR,
        )
    for variant, title in (("temperature", "B, температура"), ("flux", "C, поток"), ("both", "D, оба члена")):
        history_path = output_dir / variant / "history.npz"
        if history_path.is_file():
            history = np.load(history_path, allow_pickle=True)
            save_recovery_history(
                {key: np.asarray(history[key]) for key in history.files},
                figures / f"history_{variant}.png",
                title,
            )


def _check_published_fields(scores: dict[str, dict[str, float]]) -> None:
    published = _read_json(_e410_dir() / "comparison.json")["scores"]
    tolerances = {**RELOAD_TOLERANCE, **EXTRA_TOLERANCE}
    mapping = {"E4.3 B": "E4.3 B", "E4.8": "A", "A": "B"}
    for name, source in mapping.items():
        mismatches = {}
        for key, tolerance in tolerances.items():
            if key not in published[source] or key not in scores[name]:
                continue
            gap = abs(float(scores[name][key]) - float(published[source][key]))
            if gap > tolerance:
                mismatches[key] = gap
        if mismatches:
            raise RuntimeError(f"поле {name} разошлось с таблицей E4.10: {mismatches}")
        print(f"сверка поля {name} с E4.10 прошла", flush=True)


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
    got_e48 = float(region_stats(current["E4.8"], "[0.0001, 0.001)", "|x-ξ| < 0.005")["pooled_rmse"])
    gap_e43 = abs(got_e43 - float(cell["rmse_reference"])) / float(cell["rmse_reference"])
    gap_e48 = abs(got_e48 - float(cell["rmse_candidate"])) / float(cell["rmse_candidate"])
    print(f"сверка окна E4.9: E4.3 B относительный зазор {gap_e43:.3e}, E4.8 {gap_e48:.3e}", flush=True)
    if gap_e43 > SANITY_RELATIVE_TOLERANCE or gap_e48 > SANITY_RELATIVE_TOLERANCE:
        raise RuntimeError(f"окно E4.9 не воспроизвелось: E4.3 B {gap_e43:.3e}, E4.8 {gap_e48:.3e}")


def _sanity_check_e410_window(grids: dict[str, dict[str, object]]) -> None:
    published = _read_json(_e410_dir() / "localization.json")["B_vs_A"]
    cell = None
    for row in published:
        if row["time"] == "[0.0001, 0.001)" and row["distance"] == "|x-ξ| < 0.005":
            cell = row
            break
    if cell is None:
        raise RuntimeError("в E4.10 нет целевого окна")
    got = float(region_stats(grids["interface_refined"]["models"]["A"], "[0.0001, 0.001)", "|x-ξ| < 0.005")["pooled_rmse"])
    gap = abs(got - float(cell["rmse_candidate"])) / float(cell["rmse_candidate"])
    print(f"сверка окна E4.10 B: относительный зазор {gap:.3e}", flush=True)
    if gap > SANITY_RELATIVE_TOLERANCE:
        raise RuntimeError(f"окно E4.10 B не воспроизвелось: {gap:.3e}")


def _plot_axes(problem: TwoLayerTransient) -> tuple[np.ndarray, np.ndarray]:
    xi = float(problem.interface)
    x_axis = np.linspace(xi - 0.02, xi + 0.02, 81)
    x_axis = x_axis[np.abs(x_axis - xi) > 1e-12]
    time = np.unique(np.concatenate((np.linspace(0.0, 0.001, 41), np.linspace(0.001, 0.02, 41)[1:])))
    return x_axis, time


def _write_decision(output_dir: Path, rows: list[dict[str, object]]) -> None:
    decision = {variant: choose_variant(rows, variant) for variant in VARIANTS}
    decision["adam_moments"] = "новый Adam создаётся без моментов E4.10 и E4.8"
    _write_json(output_dir / "decision.json", decision)
    for variant in VARIANTS:
        choice = decision[variant]
        print(
            f"выбор {variant}: доля {choice['fraction']}, полный бюджет={choice['full_budget']}, причина={choice['reason']}",
            flush=True,
        )


def _coefficients(probe: dict, variant: str, fraction: float) -> tuple[float, float]:
    row = probe["fractions"][f"{fraction:.1f}"]
    lambda_temperature = float(row["lambda_temperature"])
    lambda_flux = float(row["lambda_flux"])
    if variant == "temperature":
        return lambda_temperature, 0.0
    if variant == "flux":
        return 0.0, lambda_flux
    if variant == "both":
        return lambda_temperature, lambda_flux
    raise ValueError(variant)


def _metric_pair(before: dict, after: dict) -> dict[str, float]:
    keys = (
        "relative_l2",
        "temperature_jump_max",
        "flux_mismatch_rmse",
        "flux_rmse_0_001",
        "mean_residual_rmse",
        "late_relative_l2",
    )
    payload = {}
    for key in keys:
        payload[f"{key}_before"] = float(before[key])
        payload[f"{key}_after"] = float(after[key])
    return payload


def _assert_sample_hash(sample, config: dict) -> None:
    if _tensor_hash(sample.t) != config["interface_time_hash"] or _tensor_hash(sample.x) != config["interface_x_hash"]:
        raise RuntimeError("сохранённая выборка стыка не совпала с probe")


def _assert_official_starts(output_dir: Path, config: dict) -> None:
    fingerprints = {variant: _read_json(output_dir / variant / "metrics.json")["start_fingerprint"] for variant in VARIANTS}
    fingerprints["checkpoint"] = config["start_fingerprint"]
    if len(set(fingerprints.values())) != 1:
        raise RuntimeError(f"варианты стартовали с разных весов: {fingerprints}")


def _continuation_learning_rate() -> float:
    if not math.isfinite(INITIAL_ADAM_LR) or INITIAL_ADAM_LR <= 0.0:
        raise RuntimeError("начальная скорость Adam не задана")
    return float(INITIAL_ADAM_LR)


def _final_adam_learning_rate() -> float:
    history = np.load(_e410_dir() / "target" / "history.npz", allow_pickle=True)
    stages = np.asarray(history["stage"]).astype(str)
    rates = np.asarray(history["learning_rate"], dtype=np.float64)
    adam = stages == "adam"
    if not np.any(adam):
        raise RuntimeError("в истории E4.10 нет шагов Adam")
    value = float(rates[adam][-1])
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError("последний Adam learning rate E4.10 не годится")
    return value


def _load_saved_pair(problem: TwoLayerTransient, device: torch.device, path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_1, model_2 = _fresh_pair(problem, device, state)
    model_1.eval()
    model_2.eval()
    return model_1, model_2


def _checkpoint_state() -> dict:
    return torch.load(_e410_checkpoint(), map_location="cpu", weights_only=False)


def _pair_fingerprint(model_1, model_2) -> str:
    return state_fingerprint(model_1.state_dict()) + ":" + state_fingerprint(model_2.state_dict())


def _diagnose_dir(output_dir: Path, variant: str, fraction: float) -> Path:
    return output_dir / "diagnose" / f"{variant}_{fraction:.1f}".replace(".", "p")


def _copy_run(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoint.pt", "history.npz", "metrics.json", "config.json"):
        shutil.copy2(source / name, dest / name)


def _tensor_hash(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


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
    if isinstance(value, np.bool_):
        return bool(value)
    return value


if __name__ == "__main__":
    main()

