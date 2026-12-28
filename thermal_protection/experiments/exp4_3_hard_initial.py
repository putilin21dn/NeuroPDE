"""Эксперимент 4.3: жёсткое начальное условие и начальный временной слой.

Вариант A — checkpoint эксперимента 4, без нового полного обучения.
Короткий A обучается только как опора отбора, на том же бюджете, что и
остальные короткие прогоны. В полное обучение идут не больше двух
архитектур, выбранных до просмотра полного бюджета.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import (
    collect_metrics,
    compatibility_numbers,
    flux_profiles,
    initial_probe,
    interface_series,
)
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_initial_layer import PUBLISHED_WEIGHTS
from thermal_protection.experiments.exp4_2_temporal_decomposition import _finer_grid
from thermal_protection.experiments.exp4_3_report import write_report
from thermal_protection.experiments.exp4_3_selection import SCORE_KEYS, acceptance_flags, score_screen, select_full_runs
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
    _build_models,
    _json_ready,
    _solve,
    _synchronize,
)
from thermal_protection.models.hard_initial import GATE_EXPONENTIAL, GATE_LINEAR, GATE_RATIONAL, build_hard_pair
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import TransientHistory, history_arrays, train_transient_two_layer
from thermal_protection.visualization.hard_initial import save_architecture_comparison, save_flux_overlay, save_run_figures

SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
SCREEN_LOG_EVERY = 400
FULL_LOG_EVERY = 500
TIME_SCALES = (0.001, 0.005, 0.01)
GATE_SCALES = (0.001, 0.005, 0.01)
DENSE_SNAPSHOTS = (0.0, 0.001, 0.005, 0.01, 0.05, 0.1)
HEADLINE_L2_TOLERANCE = 5e-4


@dataclass(frozen=True)
class RunSpec:
    name: str
    label: str
    family: str
    gate: str
    tau: float | None
    t_scale: float | None
    include_initial: bool
    adam_epochs: int
    lbfgs_steps: int
    phase: str

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "family": self.family,
            "gate": self.gate,
            "tau": self.tau,
            "t_scale": self.t_scale,
            "include_initial": self.include_initial,
            "adam_epochs": self.adam_epochs,
            "lbfgs_steps": self.lbfgs_steps,
            "phase": self.phase,
            "seed": SEED,
            "adam_lr": ADAM_LR,
            "hidden_dim": HIDDEN_DIM,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "n_interior": N_INTERIOR,
            "n_boundary": N_BOUNDARY,
            "n_initial": N_INITIAL,
            "n_interface": N_INTERFACE,
        }


def main() -> None:
    arguments = _parse_args()
    _configure_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.3 требует CUDA")
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_3_hard_initial_condition"
    exp4_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_two_layer_transient"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)

    reference, reference_seconds = _load_reference(problem, exp4_dir)
    print(f"FD reference совпал с экспериментом 4, решение {reference_seconds:.3f} с", flush=True)
    if arguments.phase in {"all", "check"}:
        _check(problem, reference, device, output_dir)
        if arguments.phase == "check":
            return
    if arguments.phase in {"all", "baseline"}:
        _run_published_baseline(problem, reference, device, exp4_dir, output_dir / "baseline", arguments.force)
    if arguments.phase in {"all", "screen"}:
        _run_equivalence(problem, device, output_dir / "screen")
        _run_screen(problem, reference, device, output_dir / "screen", arguments.force)
    if arguments.phase in {"all", "full"}:
        _run_full(problem, reference, device, output_dir, arguments.force)
    if arguments.phase in {"all", "report", "full", "screen", "baseline"}:
        _write_comparison(output_dir)
        write_report(output_dir, exp4_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.3")
    parser.add_argument(
        "--phase",
        default="all",
        choices=("all", "check", "baseline", "screen", "full", "report"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _configure_cuda() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_reference(problem: TwoLayerTransient, exp4_dir: Path):
    published = np.load(exp4_dir / "fd_reference.npz")
    reference, seconds = _solve(problem, int(published["x"].shape[0]), int(published["t"].shape[0]))
    temperature_gap = float(np.max(np.abs(published["temperature"] - reference.temperature)))
    flux_gap = float(np.max(np.abs(published["interface_flux"] - reference.interface_flux)))
    if temperature_gap > 1e-8 or flux_gap > 1e-8:
        raise RuntimeError(f"FD reference differs from experiment 4: temperature {temperature_gap}, flux {flux_gap}")
    return reference, seconds


def _check(problem: TwoLayerTransient, reference, device: torch.device, output_dir: Path) -> None:
    del device
    compatibility_path = output_dir / "compatibility.json"
    if not compatibility_path.is_file():
        payload = compatibility_numbers(problem, reference)
        compatibility_path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
        print(
            f"локальные T_t на стыке: {payload['local_time_derivative_layer_1']:.6e} и "
            f"{payload['local_time_derivative_layer_2']:.6e}",
            flush=True,
        )
    convergence_path = output_dir / "fd_convergence.json"
    if not convergence_path.is_file():
        convergence = _finer_grid(problem, reference)
        convergence_path.write_text(json.dumps(_json_ready(convergence), indent=2), encoding="utf-8")
        print(
            f"сетка 1600×8001 против 800×4001: RMSE {convergence['rmse']:.3e}, {convergence['seconds']:.1f} с",
            flush=True,
        )


def _run_equivalence(problem: TwoLayerTransient, device: torch.device, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "time_scale_0_1_equivalence.json"
    if path.is_file():
        return
    set_seed(SEED)
    plain_1, plain_2 = build_hard_pair(
        problem,
        gate=GATE_LINEAR,
        t_scale=None,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    set_seed(SEED)
    scaled_1, scaled_2 = build_hard_pair(
        problem,
        gate=GATE_LINEAR,
        t_scale=problem.t_final - problem.t_min,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    x = torch.linspace(0.05, 0.95, 8, device=device).view(-1, 1)
    t = torch.linspace(0.0, problem.t_final, 8, device=device).view(-1, 1)
    left = plain_1(x, t)
    right = scaled_1(x, t)
    x_left = x.detach().clone().requires_grad_(True)
    t_left = t.detach().clone().requires_grad_(True)
    x_right = x.detach().clone().requires_grad_(True)
    t_right = t.detach().clone().requires_grad_(True)
    rate_gap = float(torch.max(torch.abs(partial(plain_1(x_left, t_left), t_left) - partial(scaled_1(x_right, t_right), t_right))).detach())
    state_gap = _state_gap(plain_1.state_dict(), scaled_1.state_dict())
    state_gap = max(state_gap, _state_gap(plain_2.state_dict(), scaled_2.state_dict()))
    payload = {
        "t_scale": problem.t_final - problem.t_min,
        "max_abs_temperature": float(torch.max(torch.abs(left - right)).detach()),
        "max_abs_time_derivative": rate_gap,
        "max_abs_state": state_gap,
        "note": "t_scale equal to the physical duration uses the same network normalization as variant B",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"масштаб 0.1 совпал с B: ΔT {payload['max_abs_temperature']:.3e}, ΔT_t {rate_gap:.3e}",
        flush=True,
    )
    del plain_1, plain_2, scaled_1, scaled_2


def _run_screen(problem: TwoLayerTransient, reference, device: torch.device, directory: Path, force: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for spec in _screen_specs():
        payload = _run_spec(spec, problem, reference, device, directory / spec.name, force)
        rows.append(_selection_row(payload))
    reference_row = next(row for row in rows if row["family"] == "baseline")
    reference_metrics = {key: float(reference_row[key]) for key in SCORE_KEYS}
    scored = score_screen(rows, reference_metrics)
    selected = select_full_runs(scored)
    payload = {
        "reference": "baseline_short",
        "rule": {
            "score_keys": list(SCORE_KEYS),
            "initial_flux_max": 0.05,
            "relative_l2_factor": 2.0,
            "residual_factor": 2.0,
            "late_factor": 1.5,
            "flux_mismatch_factor": 1.5,
            "max_full_runs": 2,
        },
        "rows": scored,
        "selected": selected,
    }
    (directory / "selection.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    print("отбор: " + ", ".join(str(item["label"]) for item in selected), flush=True)


def _run_full(problem: TwoLayerTransient, reference, device: torch.device, output_dir: Path, force: bool) -> None:
    selection_path = output_dir / "screen" / "selection.json"
    if not selection_path.is_file():
        raise RuntimeError("полный прогон требует screen/selection.json")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    catalog = {spec.name: spec for spec in _screen_specs()}
    for item in selection["selected"]:
        source = catalog[str(item["name"])]
        spec = RunSpec(
            name=source.name,
            label=source.label,
            family=source.family,
            gate=source.gate,
            tau=source.tau,
            t_scale=source.t_scale,
            include_initial=source.include_initial,
            adam_epochs=ADAM_EPOCHS,
            lbfgs_steps=LBFGS_STEPS,
            phase="full",
        )
        _run_spec(spec, problem, reference, device, output_dir / spec.family / spec.name, force)


def _run_published_baseline(problem, reference, device: torch.device, exp4_dir: Path, directory: Path, force: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file() and not force:
        print("baseline checkpoint уже оценён", flush=True)
        return
    published = json.loads((exp4_dir / "metrics.json").read_text(encoding="utf-8"))
    set_seed(SEED)
    model_1, model_2 = _build_models(problem, device)
    checkpoint = torch.load(exp4_dir / "checkpoint.pt", map_location=device, weights_only=False)
    model_1.load_state_dict(checkpoint["model_layer_1"])
    model_2.load_state_dict(checkpoint["model_layer_2"])
    started = time.perf_counter()
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    _synchronize(device)
    eval_seconds = time.perf_counter() - started
    published_l2 = float(published["metrics_best"]["field"]["relative_l2"])
    actual_l2 = float(headline.metrics["field"]["relative_l2"])
    if abs(published_l2 - actual_l2) > HEADLINE_L2_TOLERANCE:
        raise RuntimeError(f"checkpoint relative L2 {actual_l2} differs from published {published_l2}")
    metrics = collect_metrics(headline, dense, problem)
    probe = initial_probe(model_1, model_2, problem, reference, device)
    profiles = flux_profiles(model_1, model_2, problem, reference, device)
    if float(profiles["stored_interface_gap"]) > 1e-8:
        raise RuntimeError("reconstructed initial interface flux does not match the stored FD flux")
    history = _history_from_npz(exp4_dir / "history.npz")
    spec = RunSpec("baseline", "A", "baseline", GATE_LINEAR, None, None, True, ADAM_EPOCHS, LBFGS_STEPS, "baseline")
    payload = _payload(
        spec,
        device,
        published["train_seconds"],
        eval_seconds,
        metrics,
        probe,
        profiles,
        weights=dict(PUBLISHED_WEIGHTS),
        weight_report=None,
        opening_losses=None,
        final_losses=None,
        best_stage=str(checkpoint.get("best_stage", "published")),
        best_index=checkpoint.get("best_index"),
        gate_at_zero=None,
        reused_checkpoint=True,
        failure=None,
    )
    payload["published_relative_l2"] = published_l2
    payload["headline_relative_l2_gap"] = abs(published_l2 - actual_l2)
    payload["acceptance"] = acceptance_flags(metrics["score_inputs"], metrics["score_inputs"])
    _store(directory, payload, headline, dense, history, profiles, (model_1, model_2), problem)
    _copy_outputs(directory, payload, output_name="baseline")
    print(
        f"checkpoint: L2 {actual_l2:.6e}, начальный поток {metrics['score_inputs']['initial_flux_error']:.6e}",
        flush=True,
    )


def _run_spec(spec: RunSpec, problem, reference, device: torch.device, directory: Path, force: bool) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file() and not force:
        print(f"{spec.label} уже посчитан", flush=True)
        return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    print(f"старт {spec.label}, Adam {spec.adam_epochs}, LBFGS {spec.lbfgs_steps}", flush=True)
    try:
        return _execute(spec, problem, reference, device, directory)
    except Exception as exc:
        traceback.print_exc()
        payload = _payload(
            spec,
            device,
            train_seconds=None,
            eval_seconds=None,
            metrics=None,
            probe=None,
            profiles=None,
            weights=None,
            weight_report=None,
            opening_losses=None,
            final_losses=None,
            best_stage=None,
            best_index=None,
            gate_at_zero=None,
            reused_checkpoint=False,
            failure=f"{type(exc).__name__}: {exc}",
        )
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return payload


def _execute(spec: RunSpec, problem, reference, device: torch.device, directory: Path) -> dict[str, object]:
    set_seed(SEED)
    model_1, model_2 = _build(spec, problem, device)
    batch = sample_transient_two_layer(
        problem,
        N_INTERIOR,
        N_BOUNDARY,
        N_INITIAL,
        N_INTERFACE,
        SEED,
        device,
    )
    weights = dict(PUBLISHED_WEIGHTS) if spec.include_initial else None
    _synchronize(device)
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
        include_initial=spec.include_initial,
    )
    _synchronize(device)
    train_seconds = time.perf_counter() - started
    model_1.load_state_dict(trained.best_state[0])
    model_2.load_state_dict(trained.best_state[1])
    eval_started = time.perf_counter()
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    metrics = collect_metrics(headline, dense, problem)
    probe = initial_probe(model_1, model_2, problem, reference, device)
    profiles = flux_profiles(model_1, model_2, problem, reference, device)
    _synchronize(device)
    eval_seconds = time.perf_counter() - eval_started
    payload = _payload(
        spec,
        device,
        train_seconds,
        eval_seconds,
        metrics,
        probe,
        profiles,
        weights=trained.weights_used,
        weight_report=trained.weight_report.as_dict(),
        opening_losses=trained.opening_losses,
        final_losses=trained.final_losses,
        best_stage=trained.best_stage,
        best_index=trained.best_index,
        gate_at_zero=_gate_at_zero(model_1) if spec.family != "baseline" else None,
        reused_checkpoint=False,
        failure=None,
    )
    if spec.phase == "full":
        baseline = json.loads((directory.parents[1] / "baseline" / "metrics.json").read_text(encoding="utf-8"))
        payload["acceptance"] = acceptance_flags(metrics["score_inputs"], baseline["score_inputs"])
    _store(directory, payload, headline, dense, trained.history, profiles, (model_1, model_2), problem)
    _copy_outputs(directory, payload, output_name=spec.name)
    view = metrics["score_inputs"]
    print(
        f"{spec.label}: L2 {view['relative_l2']:.3e}, q0 {view['initial_flux_error']:.3e}, "
        f"поток [0, 0.01] {view['flux_rmse_0_01']:.3e}, невязка {view['mean_residual_rmse']:.3e}, "
        f"{train_seconds:.1f} с",
        flush=True,
    )
    del model_1, model_2, trained
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _build(spec: RunSpec, problem: TwoLayerTransient, device: torch.device):
    if spec.family == "baseline":
        return _build_models(problem, device)
    return build_hard_pair(
        problem,
        gate=spec.gate,
        tau=spec.tau,
        t_scale=spec.t_scale,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )


def _evaluate_pair(model_1, model_2, problem: TwoLayerTransient, reference, device: torch.device):
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    return headline, dense


def _payload(
    spec: RunSpec,
    device: torch.device,
    train_seconds: float | None,
    eval_seconds: float | None,
    metrics: dict[str, object] | None,
    probe: list[dict[str, float]] | None,
    profiles: dict[str, object] | None,
    *,
    weights: dict[str, float] | None,
    weight_report: dict[str, object] | None,
    opening_losses: dict[str, float] | None,
    final_losses: dict[str, float] | None,
    best_stage: str | None,
    best_index: int | None,
    gate_at_zero: dict[str, float] | None,
    reused_checkpoint: bool,
    failure: str | None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "spec": spec.as_dict(),
        "name": spec.name,
        "label": spec.label,
        "family": spec.family,
        "phase": spec.phase,
        "seed": SEED,
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "reused_checkpoint": reused_checkpoint,
        "failure": failure,
        "include_initial": spec.include_initial,
        "weights": weights,
        "weight_report": weight_report,
        "opening_losses": opening_losses,
        "final_losses": final_losses,
        "best_stage": best_stage,
        "best_index": best_index,
        "gate_at_zero": gate_at_zero,
        "loss_terms": _loss_terms(weights, spec.include_initial) if weights is not None else None,
    }
    if metrics is not None:
        body.update(metrics)
    if probe is not None:
        body["initial_probe"] = probe
    if profiles is not None:
        body["flux_profile_snapshots"] = profiles["snapshots"]
        body["stored_interface_flux_gap"] = profiles["stored_interface_gap"]
    return body


def _store(directory, payload, headline, dense, history: TransientHistory, profiles, models, problem) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(_json_ready(payload["spec"]), indent=2), encoding="utf-8")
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
    series = interface_series(dense)
    np.savez_compressed(directory / "interface.npz", **series)
    np.savez_compressed(
        directory / "flux_profiles.npz",
        x_face=profiles["x_face"],
        layer=profiles["layer"],
        time=profiles["time"],
        fd_source=profiles["fd_source"],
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
        },
        directory / "checkpoint.pt",
    )
    save_run_figures(directory, dense, history, problem, profiles, payload["initial_probe"], payload["time_ranges"])
    del headline


def _copy_outputs(directory: Path, payload: dict[str, object], output_name: str) -> None:
    root = directory.parent if directory.name == "baseline" else directory.parents[1]
    metrics_dir = root / "metrics"
    checkpoints_dir = root / "checkpoints"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{output_name}.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    source = directory / "checkpoint.pt"
    if source.is_file():
        target = checkpoints_dir / f"{output_name}.pt"
        target.write_bytes(source.read_bytes())


def _write_comparison(output_dir: Path) -> None:
    rows = []
    baseline_path = output_dir / "baseline" / "metrics.json"
    if baseline_path.is_file():
        rows.append(json.loads(baseline_path.read_text(encoding="utf-8")))
    for family in ("hard_initial", "time_scaled", "initial_layer"):
        family_dir = output_dir / family
        if not family_dir.is_dir():
            continue
        for path in sorted(family_dir.glob("*/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("phase") == "full" and payload.get("failure") is None:
                rows.append(payload)
    comparison = output_dir / "comparison"
    figures = output_dir / "figures"
    comparison.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (comparison / "summary.json").write_text(
        json.dumps(_json_ready([{"name": row["name"], "label": row["label"], "score_inputs": row.get("score_inputs")} for row in rows]), indent=2),
        encoding="utf-8",
    )
    if len(rows) >= 2 and all("score_inputs" in row for row in rows):
        save_architecture_comparison(rows, comparison / "metrics_comparison.png")
        save_architecture_comparison(rows, figures / "metrics_comparison.png")
        curves = []
        for row in rows:
            series = _interface_curve(output_dir, row)
            if series is not None:
                curves.append(series)
        if len(curves) >= 2:
            save_flux_overlay(curves, comparison / "initial_flux_overlay.png")
            save_flux_overlay(curves, figures / "initial_flux_overlay.png")


def _interface_curve(output_dir: Path, row: dict[str, object]):
    if row["family"] == "baseline":
        path = output_dir / "baseline" / "interface.npz"
    else:
        path = output_dir / str(row["family"]) / str(row["name"]) / "interface.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    return (str(row["label"]), data["t"], data["flux_1"], data["flux_fd"])


def _screen_specs() -> list[RunSpec]:
    specs = [
        RunSpec("baseline_short", "A short", "baseline", GATE_LINEAR, None, None, True, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
        RunSpec("hard_linear", "B", "hard_initial", GATE_LINEAR, None, None, False, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
    ]
    for scale in TIME_SCALES:
        specs.append(
            RunSpec(
                f"time_scaled_{_slug(scale)}",
                f"C {scale:g}",
                "time_scaled",
                GATE_LINEAR,
                None,
                scale,
                False,
                SCREEN_ADAM_EPOCHS,
                SCREEN_LBFGS_STEPS,
                "screen",
            )
        )
    for scale in GATE_SCALES:
        specs.append(
            RunSpec(
                f"exp_{_slug(scale)}",
                f"D exp {scale:g}",
                "initial_layer",
                GATE_EXPONENTIAL,
                scale,
                None,
                False,
                SCREEN_ADAM_EPOCHS,
                SCREEN_LBFGS_STEPS,
                "screen",
            )
        )
        specs.append(
            RunSpec(
                f"rational_{_slug(scale)}",
                f"D rational {scale:g}",
                "initial_layer",
                GATE_RATIONAL,
                scale,
                None,
                False,
                SCREEN_ADAM_EPOCHS,
                SCREEN_LBFGS_STEPS,
                "screen",
            )
        )
    return specs


def _selection_row(payload: dict[str, object]) -> dict[str, object]:
    row: dict[str, object] = {
        "name": payload["name"],
        "label": payload["label"],
        "family": payload["family"],
        "phase": payload["phase"],
        "failure": payload.get("failure"),
    }
    inputs = payload.get("score_inputs")
    if not isinstance(inputs, dict):
        for key in SCORE_KEYS:
            row[key] = float("nan")
        return row
    for key in SCORE_KEYS:
        row[key] = float(inputs[key])
    return row


def _loss_terms(weights: dict[str, float], include_initial: bool) -> list[dict[str, float | str]]:
    names = ["physics_1", "physics_2", "boundary"]
    if include_initial:
        names.append("initial")
    names.extend(("interface_temperature", "interface_flux"))
    return [{"name": name, "weight": float(weights[name])} for name in names if name in weights]


def _gate_at_zero(model) -> dict[str, float]:
    t = torch.zeros((1, 1), device=next(model.parameters()).device, dtype=next(model.parameters()).dtype)
    return {"value": float(model.gate(t).detach()), "derivative": float(model.gate_derivative(t).detach())}


def _history_from_npz(path: Path) -> TransientHistory:
    data = np.load(path)
    history = TransientHistory()
    history.total = data["total"].astype(float).tolist()
    history.stage = [str(item) for item in data["stage"].tolist()]
    for name in ("physics_1", "physics_2", "boundary", "initial", "interface_temperature", "interface_flux"):
        setattr(history, name, data[name].astype(float).tolist())
    if "initial_flux" in data.files:
        history.initial_flux = data["initial_flux"].astype(float).tolist()
    return history


def _state_gap(left: dict, right: dict) -> float:
    gap = 0.0
    for name, value in left.items():
        if torch.is_tensor(value) and name in right and torch.is_tensor(right[name]) and value.shape == right[name].shape:
            gap = max(gap, float(torch.max(torch.abs(value - right[name])).detach()))
    return gap


def _slug(value: float) -> str:
    return f"{value:g}".replace(".", "_")


if __name__ == "__main__":
    main()
