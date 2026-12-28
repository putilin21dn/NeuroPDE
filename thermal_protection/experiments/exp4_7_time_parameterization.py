"""Эксперимент 4.7: только параметризация времени на архитектуре E4.3 B.

Checkpoint E4.3 B не переобучается. Новые прогоны делят одну выборку,
одни веса потерь и одни начальные веса сети. Меняется закон τ(t).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.transient_two_layer import (
    TransientTwoLayerCollocation,
    sample_transient_two_layer,
)
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import collect_metrics, flux_profiles, initial_probe
from thermal_protection.evaluation.time_parameterization import (
    derivative_scale,
    distance_rows,
    energy_rows,
    extend_score,
    zero_time_derivative_finite,
)
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_initial_layer import FULL_LOG_EVERY, SCREEN_LOG_EVERY
from thermal_protection.experiments.exp4_3_hard_initial import DENSE_SNAPSHOTS
from thermal_protection.experiments.exp4_7_report import write_report
from thermal_protection.experiments.exp4_7_selection import (
    POWER_GAMMAS,
    SCREEN_ADAM_EPOCHS,
    SCREEN_LBFGS_STEPS,
    select_power_gamma,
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
)
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.models.hard_initial import build_hard_pair
from thermal_protection.models.time_parameterization import (
    LOGARITHMIC,
    LINEAR,
    POWER,
    TimeMap,
    build_time_pair,
    linear_map,
    logarithmic_map,
    power_map,
)
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import TransientHistory, history_arrays, train_transient_two_layer
from thermal_protection.visualization.hard_initial import save_run_figures
from thermal_protection.visualization.time_parameterization import (
    save_collocation_figure,
    save_energy_figure,
    save_flux_zoom,
    save_metric_comparison,
    save_optimizer_figure,
    save_transform_figures,
)

PUBLISHED_TARGETS = {
    "relative_l2": 9.636e-4,
    "rmse": 2.044e-4,
    "max_abs": 3.966e-3,
    "initial_flux_error": 6.866e-7,
    "flux_rmse_0_01": 7.470e-2,
    "mean_residual_rmse": 3.820e-1,
}
RELOAD_TOLERANCE = {
    "relative_l2": 5e-5,
    "rmse": 1e-5,
    "max_abs": 1e-4,
    "initial_flux_error": 1e-6,
    "flux_rmse_0_01": 1e-3,
    "mean_residual_rmse": 1e-2,
}
WEIGHT_KEYS = ("physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux")
BATCH_FIELDS = (
    "x_interior_1",
    "t_interior_1",
    "x_interior_2",
    "t_interior_2",
    "x_left",
    "t_left",
    "x_right",
    "t_right",
    "x_initial_1",
    "t_initial_1",
    "x_initial_2",
    "t_initial_2",
    "x_interface",
    "t_interface",
)
GRAD_FIELDS = {"x_interior_1", "t_interior_1", "x_interior_2", "t_interior_2", "x_interface"}


@dataclass(frozen=True)
class RunSpec:
    name: str
    label: str
    kind: str
    gamma: float | None
    phase: str
    adam_epochs: int
    lbfgs_steps: int

    def as_dict(self) -> dict[str, object]:
        body = asdict(self)
        body["seed"] = SEED
        body["adam_lr"] = ADAM_LR
        body["hidden_dim"] = HIDDEN_DIM
        body["num_hidden_layers"] = NUM_HIDDEN_LAYERS
        body["n_interior"] = N_INTERIOR
        body["n_boundary"] = N_BOUNDARY
        body["n_initial"] = N_INITIAL
        body["n_interface"] = N_INTERFACE
        body["include_initial"] = False
        return body

    def time_map(self, problem: TwoLayerTransient) -> TimeMap:
        if self.kind == LINEAR:
            return linear_map(problem)
        if self.kind == LOGARITHMIC:
            return logarithmic_map(problem)
        if self.gamma is None:
            raise ValueError("power run requires gamma")
        return power_map(problem, self.gamma)


def main() -> None:
    arguments = _parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_7_time_parameterization"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)
    if arguments.phase in {"all", "checks"}:
        _run_checks(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "screen"}:
        _require_checks(output_dir)
        _run_screen(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "train"}:
        _require_checks(output_dir)
        failed = _run_full(problem, device, output_dir, arguments.force)
        write_report(output_dir)
        if failed:
            raise SystemExit(1)
    elif arguments.phase in {"report", "screen"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.7")
    parser.add_argument("--phase", default="all", choices=("all", "checks", "screen", "train", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _run_checks(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    reference = _load_reference(problem, output_dir, force)
    _evaluate_checkpoint(problem, reference, device, output_dir, force)
    if not (output_dir / "collocation.pt").is_file() or force:
        batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, SEED, torch.device("cpu"))
        _save_batch(batch, output_dir / "collocation.pt")
        (output_dir / "collocation.json").write_text(
            json.dumps({"seed": SEED, "fingerprint": _fingerprint(batch), "counts": _counts(batch)}, indent=2),
            encoding="utf-8",
        )
    batch = _load_batch(output_dir / "collocation.pt", torch.device("cpu"))
    curves = _curve_table(problem)
    np.savez_compressed(output_dir / "time_maps.npz", **{f"{name}_{key}": value for name, curve in curves.items() for key, value in curve.items()})
    save_transform_figures(curves, output_dir / "figures")
    mapped = {}
    scales = {}
    physical = batch.t_interior_1.detach().reshape(-1).numpy()
    for name, time_map in _named_maps(problem):
        tau = time_map.tau(batch.t_interior_1).detach().reshape(-1).numpy()
        mapped[name] = tau
        scales[name] = derivative_scale(time_map, batch.t_interior_1)
    save_collocation_figure(physical, mapped, output_dir / "figures" / "training_time.png")
    weights = _published_weights()
    preflight = {}
    for name, time_map in _named_maps(problem):
        preflight[name] = _preflight(problem, time_map, batch, weights, device)
        print(
            f"preflight {name}: loss finite {preflight[name]['loss_finite']}, grad {preflight[name]['grad_norm']}",
            flush=True,
        )
    payload = {
        "maps": {name: _map_summary(time_map) for name, time_map in _named_maps(problem)},
        "derivative_scale": scales,
        "preflight": preflight,
        "weights_source": str(_checkpoint_dir() / "metrics.json"),
        "weights": weights,
        "note": (
            "При gamma < 1 аналитическая dτ/dt в t = 0 бесконечна. "
            "Клиппинга нет. Потеря на этой выборке считается отдельно в preflight."
        ),
    }
    (output_dir / "parameterization.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    _weight_identity(problem)


def _run_screen(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    reference = _load_reference(problem, output_dir, False)
    rows = []
    for spec in _screen_specs():
        payload = _run_spec(spec, problem, reference, device, output_dir / "screen" / spec.name, output_dir, force)
        rows.append(
            {
                "name": spec.name,
                "label": spec.label,
                "gamma": spec.gamma,
                "failure": payload.get("failure"),
                "score": payload.get("score_inputs"),
            }
        )
    decision = select_power_gamma([row for row in rows if row["gamma"] is not None])
    decision["screen"] = rows
    (output_dir / "screen" / "selection.json").write_text(
        json.dumps(_json_ready(decision), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"отбор γ: {decision['winner_gamma']}, дубль: {decision['duplicate_of']}", flush=True)


def _run_full(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> bool:
    reference = _load_reference(problem, output_dir, False)
    failed = False
    for spec in _full_specs(output_dir):
        payload = _run_spec(spec, problem, reference, device, output_dir / "full" / spec.name, output_dir, force)
        failed = failed or payload.get("failure") is not None
    return failed


def _run_spec(
    spec: RunSpec,
    problem: TwoLayerTransient,
    reference,
    device: torch.device,
    directory: Path,
    output_dir: Path,
    force: bool,
) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file() and not force:
        print(f"{spec.label} уже посчитан", flush=True)
        return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    blocked = _preflight_block(output_dir, spec)
    if blocked is not None:
        payload = _failure_payload(spec, device, blocked)
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        return payload
    print(f"старт {spec.label}, Adam {spec.adam_epochs}, LBFGS {spec.lbfgs_steps}", flush=True)
    try:
        return _execute(spec, problem, reference, device, directory, output_dir)
    except Exception as exc:
        traceback.print_exc()
        payload = _failure_payload(spec, device, f"{type(exc).__name__}: {exc}")
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return payload


def _execute(
    spec: RunSpec,
    problem: TwoLayerTransient,
    reference,
    device: torch.device,
    directory: Path,
    output_dir: Path,
) -> dict[str, object]:
    weights = _published_weights()
    batch = _load_batch(output_dir / "collocation.pt", device)
    _assert_fingerprint(batch, output_dir)
    set_seed(SEED)
    model_1, model_2 = build_time_pair(
        problem,
        spec.time_map(problem),
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    started = time.perf_counter()
    trained = train_transient_two_layer(
        model_1,
        model_2,
        batch,
        problem,
        adam_epochs=spec.adam_epochs,
        adam_lr=ADAM_LR,
        lbfgs_steps=spec.lbfgs_steps,
        log_every=SCREEN_LOG_EVERY if spec.phase == "screen" else FULL_LOG_EVERY,
        weights=weights,
        include_initial=False,
        log_gradient_norms=True,
        record_optimizer=True,
    )
    train_seconds = time.perf_counter() - started
    model_1.load_state_dict(trained.best_state[0])
    model_2.load_state_dict(trained.best_state[1])
    payload = _measure(
        spec,
        model_1,
        model_2,
        problem,
        reference,
        device,
        train_seconds=train_seconds,
        weights=weights,
        weight_report=trained.weight_report.as_dict(),
        opening_losses=trained.opening_losses,
        final_losses=trained.final_losses,
        best_stage=trained.best_stage,
        best_index=trained.best_index,
        reused_checkpoint=False,
        history=trained.history,
        output_dir=output_dir,
    )
    payload["optimizer"] = _optimizer_summary(trained.history)
    payload["derivative_scale"] = derivative_scale(spec.time_map(problem).to(device), batch.t_interior_1)
    _store(directory, payload, payload.pop("_bundles"))
    _copy_outputs(output_dir, directory, f"{spec.phase}_{spec.name}")
    view = payload["score_inputs"]
    print(
        f"{spec.label}: L2 {view['relative_l2']:.3e}, поток [0, 0.01] {view['flux_rmse_0_01']:.3e}, "
        f"невязка {view['mean_residual_rmse']:.3e}, {train_seconds:.1f} с",
        flush=True,
    )
    del model_1, model_2, trained
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _evaluate_checkpoint(problem, reference, device: torch.device, output_dir: Path, force: bool) -> None:
    directory = output_dir / "baseline" / "e4_3_b"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file() and not force:
        print("checkpoint E4.3 B уже оценён", flush=True)
        return
    source = _checkpoint_dir()
    stored = json.loads((source / "metrics.json").read_text(encoding="utf-8"))["score_inputs"]
    for key, target in PUBLISHED_TARGETS.items():
        gap = abs(float(stored[key]) - target) / target
        if gap > 5e-3:
            raise RuntimeError(f"сохранённая метрика {key} = {stored[key]} не совпадает с опубликованной {target}")
    set_seed(SEED)
    model_1, model_2 = build_hard_pair(
        problem,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    checkpoint = torch.load(source / "checkpoint.pt", map_location=device, weights_only=False)
    model_1.load_state_dict(checkpoint["model_layer_1"])
    model_2.load_state_dict(checkpoint["model_layer_2"])
    spec = RunSpec("e4_3_b", "A E4.3 B", LINEAR, None, "baseline", ADAM_EPOCHS, LBFGS_STEPS)
    history = _history_from_npz(source / "history.npz")
    payload = _measure(
        spec,
        model_1,
        model_2,
        problem,
        reference,
        device,
        train_seconds=float(json.loads((source / "metrics.json").read_text(encoding="utf-8"))["train_seconds"]),
        weights=_published_weights(),
        weight_report=None,
        opening_losses=None,
        final_losses=None,
        best_stage=str(checkpoint.get("best_stage", "published")),
        best_index=checkpoint.get("best_index"),
        reused_checkpoint=True,
        history=history,
        output_dir=output_dir,
    )
    gaps = {key: abs(float(payload["score_inputs"][key]) - float(stored[key])) for key in RELOAD_TOLERANCE}
    payload["reload_gaps"] = gaps
    payload["published_targets"] = PUBLISHED_TARGETS
    mismatches = {key: gaps[key] for key, tolerance in RELOAD_TOLERANCE.items() if gaps[key] > tolerance}
    if mismatches:
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        raise RuntimeError(f"повторная оценка checkpoint расходится с публикацией: {mismatches}")
    _store(directory, payload, payload.pop("_bundles"))
    _copy_outputs(output_dir, directory, "baseline_e4_3_b")
    print("checkpoint E4.3 B воспроизведён: " + ", ".join(f"{key} Δ={gaps[key]:.3e}" for key in gaps), flush=True)


def _measure(
    spec: RunSpec,
    model_1,
    model_2,
    problem: TwoLayerTransient,
    reference,
    device: torch.device,
    *,
    train_seconds: float,
    weights: dict[str, float],
    weight_report: dict | None,
    opening_losses: dict | None,
    final_losses: dict | None,
    best_stage: str | None,
    best_index: int | None,
    reused_checkpoint: bool,
    history: TransientHistory | None,
    output_dir: Path,
) -> dict[str, object]:
    started = time.perf_counter()
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    metrics = collect_metrics(headline, dense, problem)
    metrics["score_inputs"] = extend_score(metrics["score_inputs"], dense, problem)
    probe = initial_probe(model_1, model_2, problem, reference, device)
    profiles = flux_profiles(model_1, model_2, problem, reference, device)
    if float(profiles["stored_interface_gap"]) > 1e-8:
        raise RuntimeError("reconstructed interface flux does not match the stored FD flux")
    energy = energy_rows(model_1, model_2, problem, device)
    zero_ok = zero_time_derivative_finite(model_1, problem, device) and zero_time_derivative_finite(model_2, problem, device)
    eval_seconds = time.perf_counter() - started
    baseline_score = _baseline_score(output_dir)
    payload: dict[str, object] = {
        "spec": spec.as_dict(),
        "name": spec.name,
        "label": spec.label,
        "kind": spec.kind,
        "gamma": spec.gamma,
        "phase": spec.phase,
        "seed": SEED,
        "device": device.type,
        "torch": torch.__version__,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "reused_checkpoint": reused_checkpoint,
        "failure": None,
        "include_initial": False,
        "weights": weights,
        "weight_report": weight_report,
        "opening_losses": opening_losses,
        "final_losses": final_losses,
        "best_stage": best_stage,
        "best_index": best_index,
        "time_derivative_at_zero_finite": zero_ok,
        "temperature_by_distance": distance_rows(dense, problem),
        "energy": energy,
        "initial_probe": probe,
        "flux_profile_snapshots": profiles["snapshots"],
        **metrics,
    }
    if baseline_score is not None and spec.name != "e4_3_b":
        from thermal_protection.experiments.exp4_7_selection import success_flags

        payload["success_flags"] = success_flags(payload["score_inputs"], baseline_score)
    bundles = {
        "headline": headline,
        "dense": dense,
        "history": history,
        "profiles": profiles,
        "problem": problem,
        "models": (model_1, model_2),
    }
    payload["_bundles"] = bundles
    return payload


def _store(directory: Path, payload: dict[str, object], bundles: dict[str, object]) -> None:
    dense = bundles["dense"]
    history = bundles["history"]
    profiles = bundles["profiles"]
    problem = bundles["problem"]
    models = bundles["models"]
    (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(_json_ready(payload["spec"]), indent=2), encoding="utf-8")
    if history is not None:
        np.savez_compressed(directory / "history.npz", **history_arrays(history))
    np.savez_compressed(
        directory / "comparison.npz",
        x=dense.x,
        t=dense.t,
        pinn=dense.pinn,
        finite_difference=dense.reference,
        residual_1=dense.residual_1,
        residual_2=dense.residual_2,
    )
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
            "best_stage": payload["best_stage"],
            "best_index": payload["best_index"],
            "kind": payload["kind"],
            "gamma": payload["gamma"],
        },
        directory / "checkpoint.pt",
    )
    save_run_figures(directory, dense, history, problem, profiles, payload["initial_probe"], payload["time_ranges"])
    if history is not None and (directory / "history.npz").is_file():
        save_optimizer_figure(directory / "history.npz", directory / "optimizer.png")
    save_energy_figure(payload["energy"], directory / "pinn_energy.png")
    layer = np.asarray(profiles["layer"])
    flux_error = np.where(layer == 1, profiles["flux_1"] - profiles["flux_fd"], profiles["flux_2"] - profiles["flux_fd"])
    save_flux_zoom(np.asarray(profiles["x_face"]), flux_error, np.asarray(profiles["time"]), problem.interface, directory / "flux_near_interface.png")


def _copy_outputs(output_dir: Path, directory: Path, stem: str) -> None:
    metrics = output_dir / "metrics"
    checkpoints = output_dir / "checkpoints"
    figures = output_dir / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    shutil.copy2(directory / "metrics.json", metrics / f"{stem}.json")
    if (directory / "checkpoint.pt").is_file():
        shutil.copy2(directory / "checkpoint.pt", checkpoints / f"{stem}.pt")
    for path in directory.glob("*.png"):
        shutil.copy2(path, figures / f"{stem}_{path.name}")


def _load_reference(problem: TwoLayerTransient, output_dir: Path, force: bool):
    marker = output_dir / "fd_reference_check.json"
    published_path = Path(__file__).resolve().parents[1] / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"
    published = np.load(published_path)
    reference, seconds = _solve(problem, int(published["x"].shape[0]), int(published["t"].shape[0]))
    temperature_gap = float(np.max(np.abs(published["temperature"] - reference.temperature)))
    flux_gap = float(np.max(np.abs(published["interface_flux"] - reference.interface_flux)))
    if temperature_gap > 1e-8 or flux_gap > 1e-8:
        raise RuntimeError(f"FD reference differs from experiment 4: temperature {temperature_gap}, flux {flux_gap}")
    if force or not marker.is_file():
        convergence_path = Path(__file__).resolve().parents[1] / "outputs" / "exp4_3_hard_initial_condition" / "fd_convergence.json"
        convergence = json.loads(convergence_path.read_text(encoding="utf-8"))
        marker.write_text(
            json.dumps(
                {
                    "seconds": seconds,
                    "temperature_gap": temperature_gap,
                    "flux_gap": flux_gap,
                    "cells": int(reference.x.size),
                    "times": int(reference.t.size),
                    "fine_grid_recomputed": False,
                    "fine_grid_source": str(convergence_path),
                    "fine_grid": convergence,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"FD 800×4001 совпал с экспериментом 4, {seconds:.2f} с", flush=True)
    return reference


def _evaluate_pair(model_1, model_2, problem, reference, device):
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    return headline, dense


def _screen_specs() -> list[RunSpec]:
    specs = [
        RunSpec("logarithmic", "C logarithmic", LOGARITHMIC, None, "screen", SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS),
    ]
    for gamma in POWER_GAMMAS:
        specs.append(
            RunSpec(
                _power_name(gamma),
                f"E γ={gamma:g}",
                POWER,
                gamma,
                "screen",
                SCREEN_ADAM_EPOCHS,
                SCREEN_LBFGS_STEPS,
            )
        )
    return specs


def _full_specs(output_dir: Path) -> list[RunSpec]:
    specs = [
        RunSpec("linear", "B linear", LINEAR, 1.0, "full", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("logarithmic", "C logarithmic", LOGARITHMIC, None, "full", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("power_0_50", "D power 0.5", POWER, 0.5, "full", ADAM_EPOCHS, LBFGS_STEPS),
    ]
    selection_path = output_dir / "screen" / "selection.json"
    if not selection_path.is_file():
        raise RuntimeError("полный прогон требует screen/selection.json")
    decision = json.loads(selection_path.read_text(encoding="utf-8"))
    winner = decision.get("winner_gamma")
    if winner is not None and decision.get("duplicate_of") is None:
        gamma = float(winner)
        specs.append(RunSpec(_power_name(gamma), f"E power {gamma:g}", POWER, gamma, "full", ADAM_EPOCHS, LBFGS_STEPS))
    return specs


def _named_maps(problem: TwoLayerTransient) -> list[tuple[str, TimeMap]]:
    maps = [("linear", linear_map(problem)), ("logarithmic", logarithmic_map(problem))]
    for gamma in POWER_GAMMAS:
        maps.append((_power_name(gamma), power_map(problem, gamma)))
    return maps


def _power_name(gamma: float) -> str:
    return f"power_{gamma:.2f}".replace(".", "_")


def _curve_table(problem: TwoLayerTransient) -> dict[str, dict[str, np.ndarray]]:
    positive = np.geomspace(1e-6, problem.t_final, 400)
    times = np.concatenate((np.asarray([0.0]), positive))
    curves = {}
    for name, time_map in _named_maps(problem):
        tensor = torch.tensor(times, dtype=torch.float64).view(-1, 1)
        curves[name] = {
            "t": times,
            "tau": time_map.double().tau(tensor).detach().reshape(-1).numpy(),
            "derivative": time_map.double().derivative(tensor).detach().reshape(-1).numpy(),
        }
    return curves


def _preflight(problem, time_map: TimeMap, batch: TransientTwoLayerCollocation, weights: dict[str, float], device: torch.device) -> dict[str, object]:
    set_seed(SEED)
    model_1, model_2 = build_time_pair(
        problem,
        time_map,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    local = _load_tensors(batch, device)
    components = compute_transient_losses(model_1, model_2, local, problem, include_initial=False)
    loss = components.weighted(weights)
    finite_loss = bool(torch.isfinite(loss).all())
    grad_norm = math.nan
    finite_grad = False
    if finite_loss:
        loss.backward()
        square = 0.0
        finite_grad = True
        for parameter in list(model_1.parameters()) + list(model_2.parameters()):
            if parameter.grad is None:
                continue
            if not torch.isfinite(parameter.grad).all():
                finite_grad = False
            square += float(parameter.grad.detach().square().sum())
        grad_norm = math.sqrt(square)
    result = {
        "loss_finite": finite_loss,
        "grad_finite": finite_grad,
        "grad_norm": grad_norm,
        "losses": components.values(),
        "time_derivative_at_zero_finite": zero_time_derivative_finite(model_1, problem, device),
    }
    del model_1, model_2
    return result


def _preflight_block(output_dir: Path, spec: RunSpec) -> str | None:
    path = output_dir / "parameterization.json"
    if not path.is_file():
        return None
    preflight = json.loads(path.read_text(encoding="utf-8")).get("preflight", {})
    row = preflight.get(spec.name)
    if row is None:
        return None
    if row.get("loss_finite") and row.get("grad_finite"):
        return None
    return f"preflight loss or gradient is not finite: {row}"


def _weight_identity(problem: TwoLayerTransient) -> None:
    fingerprints = []
    for _name, time_map in _named_maps(problem):
        set_seed(SEED)
        first, _second = build_time_pair(problem, time_map, hidden_dim=HIDDEN_DIM, num_hidden_layers=NUM_HIDDEN_LAYERS)
        fingerprints.append(torch.cat([parameter.detach().reshape(-1).cpu() for parameter in first.parameters()]))
    for later in fingerprints[1:]:
        if not torch.equal(fingerprints[0], later):
            raise RuntimeError("time maps do not share the initial network weights")


def _published_weights() -> dict[str, float]:
    stored = json.loads((_checkpoint_dir() / "metrics.json").read_text(encoding="utf-8"))["weights"]
    missing = [key for key in WEIGHT_KEYS if key not in stored]
    if missing:
        raise RuntimeError(f"E4.3 B weights are missing {missing}")
    return {key: float(stored[key]) for key in WEIGHT_KEYS}


def _checkpoint_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_3_hard_initial_condition" / "hard_initial" / "hard_linear"


def _require_checks(output_dir: Path) -> None:
    required = (
        output_dir / "baseline" / "e4_3_b" / "metrics.json",
        output_dir / "collocation.pt",
        output_dir / "parameterization.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("сначала нужна фаза checks, нет файлов: " + ", ".join(missing))


def _baseline_score(output_dir: Path) -> dict | None:
    path = output_dir / "baseline" / "e4_3_b" / "metrics.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    score = payload.get("score_inputs")
    return score if isinstance(score, dict) else None


def _save_batch(batch: TransientTwoLayerCollocation, path: Path) -> None:
    torch.save({name: getattr(batch, name).detach().cpu() for name in BATCH_FIELDS}, path)


def _load_batch(path: Path, device: torch.device) -> TransientTwoLayerCollocation:
    data = torch.load(path, map_location="cpu", weights_only=False)
    return _load_tensors(_batch_from_dict(data), device)


def _load_tensors(batch: TransientTwoLayerCollocation, device: torch.device) -> TransientTwoLayerCollocation:
    values = {}
    for name in BATCH_FIELDS:
        tensor = getattr(batch, name).detach().to(device)
        if name in GRAD_FIELDS:
            tensor = tensor.requires_grad_(True)
        values[name] = tensor
    return TransientTwoLayerCollocation(**values)


def _batch_from_dict(data: dict) -> TransientTwoLayerCollocation:
    return TransientTwoLayerCollocation(**{name: data[name] for name in BATCH_FIELDS})


def _fingerprint(batch: TransientTwoLayerCollocation) -> dict[str, float]:
    return {
        "interior_1": float((batch.x_interior_1 + batch.t_interior_1).detach().sum()),
        "interior_2": float((batch.x_interior_2 + batch.t_interior_2).detach().sum()),
        "interface": float(batch.t_interface.detach().sum()),
    }


def _counts(batch: TransientTwoLayerCollocation) -> dict[str, int]:
    return {name: int(getattr(batch, name).shape[0]) for name in BATCH_FIELDS}


def _assert_fingerprint(batch: TransientTwoLayerCollocation, output_dir: Path) -> None:
    stored = json.loads((output_dir / "collocation.json").read_text(encoding="utf-8"))["fingerprint"]
    current = _fingerprint(batch)
    for key, value in stored.items():
        if abs(current[key] - float(value)) > 1e-5:
            raise RuntimeError(f"collocation fingerprint {key} changed")


def _optimizer_summary(history: TransientHistory) -> dict[str, float]:
    if not history.parameter_grad_norm:
        return {}
    norms = np.asarray(history.parameter_grad_norm, dtype=np.float64)
    stages = np.asarray(history.stage)
    adam = norms[stages == "adam"] if stages.size == norms.size else norms
    return {
        "max_grad_norm": float(np.max(norms)),
        "median_grad_norm": float(np.median(norms)),
        "fraction_above_clip": float(np.mean(norms > 1.0)),
        "adam_max_grad_norm": float(np.max(adam)) if adam.size else float("nan"),
    }


def _history_from_npz(path: Path) -> TransientHistory | None:
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=True)
    history = TransientHistory()
    for name in ("total", "physics_1", "physics_2", "boundary", "initial", "interface_temperature", "interface_flux"):
        if name in data:
            setattr(history, name, np.asarray(data[name], dtype=np.float64).tolist())
    if "stage" in data:
        history.stage = [str(item) for item in data["stage"]]
    return history


def _map_summary(time_map: TimeMap) -> dict[str, float | str]:
    return {
        "kind": time_map.kind,
        "alpha": float(time_map.alpha),
        "gamma": float(time_map.gamma),
        "t_min": float(time_map.t_min),
        "t_max": float(time_map.t_max),
    }


def _failure_payload(spec: RunSpec, device: torch.device, message: str) -> dict[str, object]:
    return {
        "spec": spec.as_dict(),
        "name": spec.name,
        "label": spec.label,
        "kind": spec.kind,
        "gamma": spec.gamma,
        "phase": spec.phase,
        "seed": SEED,
        "device": device.type,
        "torch": torch.__version__,
        "failure": message,
        "reused_checkpoint": False,
    }


if __name__ == "__main__":
    main()
