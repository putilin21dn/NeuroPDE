"""Эксперимент 4.5: интегральный баланс двухслойной теплопроводности.

Вариант A — checkpoint B эксперимента 4.3, без нового обучения.
Короткий отбор сравнивает чистую интегральную потерю и три заранее
заданные доли гибрида. В полное обучение идут не больше двух вариантов.
Порядок квадратуры и веса фиксируются до этого обучения.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.control_volumes import VOLUMES_PER_DX, sample_training_volumes
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.conservative import evaluate_conservation, quadrature_model_study
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import (
    collect_metrics,
    flux_profiles,
    initial_probe,
)
from thermal_protection.evaluation.local_residual import compact_diagnostics, diagnose_residual_fields, exact_corner_residual
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_2_temporal_decomposition import _finer_grid
from thermal_protection.experiments.exp4_3_hard_initial import DENSE_SNAPSHOTS
from thermal_protection.experiments.exp4_5_report import write_report
from thermal_protection.experiments.exp4_5_selection import (
    QUADRATURE_ORDERS,
    acceptance_flags,
    score_screen,
    select_full_runs,
)
from thermal_protection.experiments.exp4_two_layer_transient import (
    ADAM_EPOCHS,
    ADAM_LR,
    EVAL_STRIDE,
    HIDDEN_DIM,
    LBFGS_STEPS,
    N_BOUNDARY,
    N_INITIAL,
    N_INTERFACE,
    N_INTERIOR,
    NUM_HIDDEN_LAYERS,
    SEED,
    SNAPSHOT_FRACTIONS,
    _json_ready,
    _solve,
    _synchronize,
)
from thermal_protection.losses.conservative import quadrature_rule
from thermal_protection.models.hard_initial import GATE_LINEAR, build_hard_pair
from thermal_protection.numerics.quadrature import analytic_quadrature_errors
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.conservative import ConservativeHistory, history_arrays, train_conservative
from thermal_protection.training.transient_two_layer import TransientHistory
from thermal_protection.visualization.conservative import save_conservation_figures
from thermal_protection.visualization.hard_initial import save_run_figures

SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
SCREEN_LOG_EVERY = 200
FULL_LOG_EVERY = 500
HEADLINE_L2_TOLERANCE = 5e-4
INTERFACE_TIMES = (0.0, 1.0e-5, 1.0e-4, 5.0e-4, 1.0e-3, 5.0e-3, 1.0e-2, 0.1)


@dataclass(frozen=True)
class RunSpec:
    name: str
    label: str
    family: str
    weak_fraction: float
    adam_epochs: int
    lbfgs_steps: int
    phase: str

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "family": self.family,
            "weak_fraction": self.weak_fraction,
            "strong_fraction": 0.0 if self.weak_fraction == 1.0 else 1.0 - self.weak_fraction,
            "adam_epochs": self.adam_epochs,
            "lbfgs_steps": self.lbfgs_steps,
            "phase": self.phase,
            "seed": SEED,
            "adam_lr": ADAM_LR,
            "hidden_dim": HIDDEN_DIM,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "gate": GATE_LINEAR,
            "n_interior": N_INTERIOR,
            "n_boundary": N_BOUNDARY,
            "n_initial": N_INITIAL,
            "n_interface": N_INTERFACE,
            "volumes_per_dx": VOLUMES_PER_DX,
            "include_initial": False,
        }


def main() -> None:
    arguments = _parse_args()
    _configure_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.5 требует CUDA")
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_5_conservative_weak_form"
    exp4_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_two_layer_transient"
    exp4_3_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_3_hard_initial_condition"
    checkpoint = exp4_3_dir / "hard_initial" / "hard_linear"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)

    if arguments.phase in {"all", "check"}:
        reference, _seconds = _load_reference(problem, exp4_dir, output_dir, arguments.force)
    else:
        reference = _read_cached_reference(problem, exp4_dir)
    if arguments.phase in {"all", "quadrature"}:
        _run_quadrature(problem, checkpoint, device, output_dir, arguments.force)
    order = _read_order(output_dir)
    print(f"порядок квадратуры зафиксирован: {order}", flush=True)
    if arguments.phase in {"all", "baseline"}:
        _run_baseline(problem, reference, checkpoint, device, output_dir, order, arguments.force)
    if arguments.phase in {"all", "screen"}:
        _run_screen(problem, reference, device, output_dir, order, arguments.force)
    if arguments.phase in {"all", "full"}:
        _run_full(problem, reference, device, output_dir, order, arguments.force)
    if arguments.phase in {"all", "report", "baseline", "screen", "full", "quadrature"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.5")
    parser.add_argument(
        "--phase",
        default="all",
        choices=("all", "check", "quadrature", "baseline", "screen", "full", "report"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _configure_cuda() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_reference(problem: TwoLayerTransient, exp4_dir: Path, output_dir: Path, force: bool):
    path = output_dir / "fd_check.json"
    published = np.load(exp4_dir / "fd_reference.npz")
    reference, seconds = _solve(problem, int(published["x"].shape[0]), int(published["t"].shape[0]))
    temperature_gap = float(np.max(np.abs(published["temperature"] - reference.temperature)))
    flux_gap = float(np.max(np.abs(published["interface_flux"] - reference.interface_flux)))
    if temperature_gap > 1e-8 or flux_gap > 1e-8:
        raise RuntimeError(f"FD reference differs from experiment 4: temperature {temperature_gap}, flux {flux_gap}")
    if path.is_file() and not force:
        print(f"FD reference совпал с экспериментом 4, решение {seconds:.3f} с", flush=True)
        return reference, seconds
    convergence = _finer_grid(problem, reference)
    payload = {
        "reference_seconds": seconds,
        "temperature_gap_vs_exp4": temperature_gap,
        "flux_gap_vs_exp4": flux_gap,
        "cells": int(reference.x.size),
        "times": int(reference.t.size),
        "convergence": convergence,
    }
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    print(
        f"FD {reference.x.size}×{reference.t.size} за {seconds:.3f} с; "
        f"1600×8001 RMSE {convergence['rmse']:.3e}",
        flush=True,
    )
    return reference, seconds


def _read_cached_reference(problem: TwoLayerTransient, exp4_dir: Path):
    published = np.load(exp4_dir / "fd_reference.npz")
    reference, _seconds = _solve(problem, int(published["x"].shape[0]), int(published["t"].shape[0]))
    return reference


def _run_quadrature(problem, checkpoint: Path, device, output_dir: Path, force: bool) -> None:
    path = output_dir / "quadrature.json"
    if path.is_file() and not force:
        print("квадратура уже выбрана", flush=True)
        return
    analytic = analytic_quadrature_errors(QUADRATURE_ORDERS)
    model_1, model_2 = _load_checkpoint(problem, checkpoint, device)
    started = time.perf_counter()
    model_report = quadrature_model_study(model_1, model_2, problem, QUADRATURE_ORDERS, device)
    _synchronize(device)
    from thermal_protection.experiments.exp4_5_selection import choose_quadrature_order

    study = {"analytic": analytic, "model": model_report}
    order = choose_quadrature_order(study)
    payload = {
        "orders": list(QUADRATURE_ORDERS),
        "analytic": analytic,
        "model": model_report,
        "selected_order": order,
        "seconds": time.perf_counter() - started,
        "rule": "lowest order within 1% mean and 2% max of order 16, analytic error <= 1e-4",
    }
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    print(f"квадратура: выбран порядок {order}", flush=True)
    del model_1, model_2
    torch.cuda.empty_cache()


def _read_order(output_dir: Path) -> int:
    path = output_dir / "quadrature.json"
    if not path.is_file():
        raise RuntimeError("сначала нужна фаза quadrature")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return int(payload["selected_order"])


def _run_baseline(problem, reference, checkpoint: Path, device, output_dir: Path, order: int, force: bool) -> None:
    directory = output_dir / "baseline"
    if (directory / "metrics.json").is_file() and not force:
        print("baseline уже оценён", flush=True)
        return
    published = json.loads((checkpoint / "metrics.json").read_text(encoding="utf-8"))
    model_1, model_2 = _load_checkpoint(problem, checkpoint, device)
    spec = RunSpec("baseline", "A E4.3 B", "baseline", 1.0, 0, 0, "baseline")
    payload, headline, dense, profiles, conservation = _evaluate_and_pack(
        spec,
        model_1,
        model_2,
        problem,
        reference,
        device,
        order,
        train_seconds=published.get("train_seconds"),
        weights=published.get("weights"),
        weight_report=published.get("weight_report"),
        opening_losses=published.get("opening_losses"),
        final_losses=published.get("final_losses"),
        best_stage=str(torch.load(checkpoint / "checkpoint.pt", map_location="cpu", weights_only=False).get("best_stage", "lbfgs")),
        best_index=None,
        reused_checkpoint=True,
        loss_evaluations=None,
        history=None,
    )
    expected = float(published["score_inputs"]["relative_l2"])
    actual = float(payload["score_inputs"]["relative_l2"])
    payload["published_relative_l2"] = expected
    payload["headline_relative_l2_gap"] = abs(actual - expected)
    if abs(actual - expected) > HEADLINE_L2_TOLERANCE:
        raise RuntimeError(f"baseline relative L2 {actual:.6e} differs from published {expected:.6e}")
    payload["training_objective"] = "published_e4_3_b_strong_form"
    history = _history_from_npz(checkpoint / "history.npz")
    _store(directory, payload, headline, dense, history, profiles, conservation, (model_1, model_2), problem, output_dir)
    print(
        f"baseline: L2 {actual:.6e}, strong {payload['score_inputs']['mean_residual_rmse']:.6e}, "
        f"weak {payload['score_inputs']['weak_rmse']:.6e}",
        flush=True,
    )
    del model_1, model_2
    torch.cuda.empty_cache()


def _run_screen(problem, reference, device, output_dir: Path, order: int, force: bool) -> None:
    directory = output_dir / "screen"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in _screen_specs():
        payload = _run_spec(spec, problem, reference, device, directory / spec.name, output_dir, order, force)
        if payload.get("failure") is None:
            rows.append(_selection_row(payload))
    baseline = json.loads((output_dir / "baseline" / "metrics.json").read_text(encoding="utf-8"))
    reference_metrics = {key: float(baseline["score_inputs"][key]) for key in _score_keys()}
    scored = score_screen(rows, reference_metrics)
    selected = select_full_runs(scored)
    payload = {
        "reference": "baseline",
        "quadrature_order": order,
        "rows": scored,
        "selected": [{"name": row["name"], "label": row["label"], "family": row["family"], "score": row["score"], "used_fallback_without_gates": row["used_fallback_without_gates"]} for row in selected],
    }
    (directory / "selection.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    print(f"в полное обучение: {[row['label'] for row in selected]}", flush=True)


def _run_full(problem, reference, device, output_dir: Path, order: int, force: bool) -> None:
    selection_path = output_dir / "screen" / "selection.json"
    if not selection_path.is_file():
        raise RuntimeError("полное обучение требует selection.json")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    chosen = {row["name"] for row in selection["selected"]}
    for spec in _full_specs():
        if spec.name not in chosen:
            continue
        family_dir = output_dir / ("weak_form" if spec.family == "weak" else "hybrid")
        _run_spec(spec, problem, reference, device, family_dir / spec.name, output_dir, order, force)


def _run_spec(spec: RunSpec, problem, reference, device, directory: Path, output_dir: Path, order: int, force: bool) -> dict[str, object]:
    if (directory / "metrics.json").is_file() and not force:
        print(f"{spec.label} уже посчитан", flush=True)
        return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    print(f"старт {spec.label}, Adam {spec.adam_epochs}, LBFGS {spec.lbfgs_steps}", flush=True)
    try:
        set_seed(SEED)
        model_1, model_2 = build_hard_pair(
            problem,
            gate=GATE_LINEAR,
            hidden_dim=HIDDEN_DIM,
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            device=device,
        )
        batch = sample_transient_two_layer(
            problem,
            N_INTERIOR,
            N_BOUNDARY,
            N_INITIAL,
            N_INTERFACE,
            SEED,
            device,
        )
        volumes = sample_training_volumes(problem, per_dx=VOLUMES_PER_DX, seed=SEED, device=device)
        nodes, weights = quadrature_rule(order, device, torch.float32)
        _synchronize(device)
        started = time.perf_counter()
        trained = train_conservative(
            model_1,
            model_2,
            batch,
            volumes,
            problem,
            nodes,
            weights,
            weak_fraction=spec.weak_fraction,
            adam_epochs=spec.adam_epochs,
            adam_lr=ADAM_LR,
            lbfgs_steps=spec.lbfgs_steps,
            log_every=SCREEN_LOG_EVERY if spec.phase == "screen" else FULL_LOG_EVERY,
        )
        _synchronize(device)
        train_seconds = time.perf_counter() - started
        model_1.load_state_dict(trained.best_state[0])
        model_2.load_state_dict(trained.best_state[1])
        payload, headline, dense, profiles, conservation = _evaluate_and_pack(
            spec,
            model_1,
            model_2,
            problem,
            reference,
            device,
            order,
            train_seconds=train_seconds,
            weights=trained.weights_used,
            weight_report=trained.weight_report,
            opening_losses=trained.opening_losses,
            final_losses=trained.final_losses,
            best_stage=trained.best_stage,
            best_index=trained.best_index,
            reused_checkpoint=False,
            loss_evaluations=trained.loss_evaluations,
            history=trained.history,
        )
        payload["training_objective"] = "weak" if spec.weak_fraction == 1.0 else "hybrid"
        payload["n_training_volumes"] = len(volumes)
        payload["quadrature_points_per_evaluation"] = len(volumes) * 4 * order
        payload["strong_points_per_evaluation"] = 2 * N_INTERIOR
        _store(directory, payload, headline, dense, trained.history, profiles, conservation, (model_1, model_2), problem, output_dir)
        print(
            f"{spec.label}: L2 {payload['score_inputs']['relative_l2']:.6e}, "
            f"strong {payload['score_inputs']['mean_residual_rmse']:.6e}, "
            f"weak {payload['score_inputs']['weak_rmse']:.6e}, {train_seconds:.1f} с",
            flush=True,
        )
        del model_1, model_2, trained
        torch.cuda.empty_cache()
        return payload
    except Exception as error:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": spec.name,
            "label": spec.label,
            "family": spec.family,
            "phase": spec.phase,
            "failure": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "spec": spec.as_dict(),
        }
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
        print(f"{spec.label} остановился: {error}", flush=True)
        torch.cuda.empty_cache()
        return payload


def _evaluate_and_pack(
    spec: RunSpec,
    model_1,
    model_2,
    problem,
    reference,
    device,
    order: int,
    *,
    train_seconds,
    weights,
    weight_report,
    opening_losses,
    final_losses,
    best_stage,
    best_index,
    reused_checkpoint: bool,
    loss_evaluations,
    history,
):
    del history
    _synchronize(device)
    started = time.perf_counter()
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    metrics = collect_metrics(headline, dense, problem)
    profiles = flux_profiles(model_1, model_2, problem, reference, device, times=INTERFACE_TIMES)
    probe = initial_probe(model_1, model_2, problem, reference, device)
    conservation = evaluate_conservation(model_1, model_2, problem, quadrature_order=order, device=device)
    diagnosis = compact_diagnostics(
        diagnose_residual_fields(
            dense.x_1,
            dense.x_2,
            dense.t,
            dense.residual_1,
            dense.residual_2,
            problem.interface,
        )
    )
    corner = exact_corner_residual(model_1, model_2, problem, device)
    _synchronize(device)
    eval_seconds = time.perf_counter() - started
    score = dict(metrics["score_inputs"])
    summary = conservation["summary"]
    assert isinstance(summary, dict)
    score["global_energy_error"] = float(summary["global_energy_error"])
    score["layer_1_energy_error"] = float(summary["layer_1_energy_error"])
    score["layer_2_energy_error"] = float(summary["layer_2_energy_error"])
    score["weak_rmse"] = float(summary["weak_rmse"])
    score["weak_mae"] = float(summary["weak_mae"])
    score["weak_max"] = float(summary["weak_max"])
    score["masking_ratio_rmse"] = float(summary["masking_ratio_rmse"])
    score["volumes_where_strong_exceeds_weak_by_10"] = float(summary["volumes_where_strong_exceeds_weak_by_10"])
    payload = {
        "name": spec.name,
        "label": spec.label,
        "family": spec.family,
        "phase": spec.phase,
        "seed": SEED,
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "spec": spec.as_dict(),
        "quadrature_order": order,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "loss_evaluations": loss_evaluations,
        "reused_checkpoint": reused_checkpoint,
        "failure": None,
        "weights": weights,
        "weight_report": weight_report,
        "opening_losses": opening_losses,
        "final_losses": final_losses,
        "best_stage": best_stage,
        "best_index": best_index,
        "score_inputs": score,
        "time_ranges": metrics["time_ranges"],
        "flux_windows": metrics["flux_windows"],
        "residuals_dense": metrics["residuals_dense"],
        "residuals_headline": metrics["residuals_headline"],
        "field": metrics["field"],
        "conservation": summary,
        "energy": conservation["energy"],
        "interface_probe": conservation["interface_probe"],
        "initial_probe": probe,
        "residual_diagnosis": diagnosis,
        "exact_corner_residual": corner,
        "flux_profile_snapshots": profiles["snapshots"],
    }
    return payload, headline, dense, profiles, conservation


def _store(directory, payload, headline, dense, history, profiles, conservation, models, problem, output_dir: Path) -> None:
    del headline
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(_json_ready(payload["spec"]), indent=2), encoding="utf-8")
    if isinstance(history, ConservativeHistory):
        np.savez_compressed(directory / "history.npz", **history_arrays(history))
        legacy = _legacy_history(history)
    elif isinstance(history, TransientHistory):
        from thermal_protection.training.transient_two_layer import history_arrays as legacy_arrays

        np.savez_compressed(directory / "history.npz", **legacy_arrays(history))
        legacy = history
    else:
        legacy = TransientHistory()
    np.savez_compressed(
        directory / "comparison.npz",
        x=dense.x,
        t=dense.t,
        pinn=dense.pinn,
        finite_difference=dense.reference,
        residual_1=dense.residual_1,
        residual_2=dense.residual_2,
        x_1=dense.x_1,
        x_2=dense.x_2,
    )
    volumes = conservation["volumes"]
    assert isinstance(volumes, dict)
    np.savez_compressed(directory / "weak_volumes.npz", **volumes)
    np.savez_compressed(
        directory / "flux_profiles.npz",
        x_face=profiles["x_face"],
        layer=profiles["layer"],
        time=profiles["time"],
        flux_fd=profiles["flux_fd"],
        flux_1=profiles["flux_1"],
        flux_2=profiles["flux_2"],
    )
    torch.save(
        {
            "model_layer_1": models[0].state_dict(),
            "model_layer_2": models[1].state_dict(),
            "spec": payload["spec"],
            "weights": payload["weights"],
            "seed": SEED,
            "quadrature_order": payload["quadrature_order"],
            "best_stage": payload["best_stage"],
            "best_index": payload["best_index"],
        },
        directory / "checkpoint.pt",
    )
    save_run_figures(
        directory,
        dense,
        legacy,
        problem,
        profiles,
        payload["initial_probe"],
        payload["time_ranges"],
    )
    component_history = history if isinstance(history, ConservativeHistory) else None
    save_conservation_figures(directory, conservation, component_history)
    _copy_outputs(output_dir, directory, payload)


def _copy_outputs(output_dir: Path, directory: Path, payload: dict[str, object]) -> None:
    metrics_dir = output_dir / "metrics"
    checkpoints_dir = output_dir / "checkpoints"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{payload['phase']}_{payload['name']}"
    (metrics_dir / f"{stem}.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    source = directory / "checkpoint.pt"
    if source.is_file():
        shutil.copy2(source, checkpoints_dir / f"{stem}.pt")


def _evaluate_pair(model_1, model_2, problem, reference, device):
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    return headline, dense


def _load_checkpoint(problem, checkpoint: Path, device):
    set_seed(SEED)
    model_1, model_2 = build_hard_pair(
        problem,
        gate=GATE_LINEAR,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    state = torch.load(checkpoint / "checkpoint.pt", map_location=device, weights_only=False)
    model_1.load_state_dict(state["model_layer_1"])
    model_2.load_state_dict(state["model_layer_2"])
    model_1.eval()
    model_2.eval()
    return model_1, model_2


def _screen_specs() -> tuple[RunSpec, ...]:
    return (
        RunSpec("weak", "B", "weak", 1.0, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
        RunSpec("hybrid_75", "C 75/25", "hybrid", 0.75, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
        RunSpec("hybrid_50", "C 50/50", "hybrid", 0.5, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
        RunSpec("hybrid_25", "C 25/75", "hybrid", 0.25, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
    )


def _full_specs() -> tuple[RunSpec, ...]:
    return tuple(
        RunSpec(spec.name, spec.label, spec.family, spec.weak_fraction, ADAM_EPOCHS, LBFGS_STEPS, "full")
        for spec in _screen_specs()
    )


def _selection_row(payload: dict[str, object]) -> dict[str, object]:
    score = payload["score_inputs"]
    assert isinstance(score, dict)
    row = {
        "name": payload["name"],
        "label": payload["label"],
        "family": payload["family"],
        "initial_condition_max": float(score["initial_condition_max"]),
    }
    for key in _score_keys():
        row[key] = float(score[key])
    return row


def _score_keys():
    from thermal_protection.experiments.exp4_5_selection import SCORE_KEYS

    return SCORE_KEYS


def _legacy_history(history: ConservativeHistory) -> TransientHistory:
    legacy = TransientHistory()
    legacy.total = list(history.total)
    legacy.physics_1 = list(history.strong_1)
    legacy.physics_2 = list(history.strong_2)
    legacy.boundary = list(history.boundary)
    legacy.initial = [0.0 for _ in history.total]
    legacy.interface_temperature = list(history.interface_temperature)
    legacy.interface_flux = list(history.interface_flux)
    legacy.stage = list(history.stage)
    return legacy


def _history_from_npz(path: Path) -> TransientHistory:
    data = np.load(path, allow_pickle=True)
    history = TransientHistory()
    history.total = [float(item) for item in data["total"]]
    history.stage = [str(item) for item in data["stage"].tolist()]
    for name in ("physics_1", "physics_2", "boundary", "initial", "interface_temperature", "interface_flux"):
        if name in data.files:
            setattr(history, name, [float(item) for item in data[name]])
    return history


if __name__ == "__main__":
    main()
