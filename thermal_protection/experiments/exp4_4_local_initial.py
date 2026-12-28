"""Эксперимент 4.4: локальное разрешение начального слоя около стыка.

Контрольные модели не обучаются заново. Короткий отбор сравнивает только
короткие прогоны между собой. В полное обучение идут не больше двух
конфигураций, выбранных до просмотра полного бюджета.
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

from thermal_protection.collocation.local_sampling import enrichment_ratio, sample_local_two_layer
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import (
    FLUX_PROFILE_TIMES,
    collect_metrics,
    compatibility_numbers,
    flux_profiles,
    initial_probe,
    interface_series,
)
from thermal_protection.evaluation.local_residual import (
    compact_diagnostics,
    corner_residual_rmse,
    diagnose_residual_fields,
    exact_corner_residual,
    interface_probe,
)
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_initial_layer import PUBLISHED_WEIGHTS
from thermal_protection.experiments.exp4_2_temporal_decomposition import _finer_grid
from thermal_protection.experiments.exp4_3_hard_initial import DENSE_SNAPSHOTS, HEADLINE_L2_TOLERANCE
from thermal_protection.experiments.exp4_4_report import write_report
from thermal_protection.experiments.exp4_4_selection import (
    EARLY_FRACTION,
    FULL_ADAM_EPOCHS,
    FULL_LBFGS_STEPS,
    LOCAL_FRACTION,
    SCORE_KEYS,
    SCREEN_ADAM_EPOCHS,
    SCREEN_LBFGS_STEPS,
    full_success,
    score_screen,
    screen_configurations,
    select_full_runs,
)
from thermal_protection.experiments.exp4_two_layer_transient import (
    ADAM_LR,
    EVAL_STRIDE,
    HIDDEN_DIM,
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
from thermal_protection.models.hard_initial import GATE_LINEAR, build_hard_pair
from thermal_protection.models.local_layer import build_local_pair
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import TransientHistory, history_arrays, train_transient_two_layer
from thermal_protection.visualization.hard_initial import save_flux_overlay, save_run_figures
from thermal_protection.visualization.local_initial import (
    save_local_figures,
    save_ratio_chart,
    save_window_comparison,
    save_zone_comparison,
)

SCREEN_LOG_EVERY = 400
FULL_LOG_EVERY = 500
PROFILE_TIMES = FLUX_PROFILE_TIMES + (0.1,)
BASELINE_RESIDUAL_TOLERANCE = 1e-3


@dataclass(frozen=True)
class RunSpec:
    name: str
    label: str
    family: str
    mode: str
    epsilon: float | None
    space: str
    time_law: str
    time_window: float | None
    adam_epochs: int
    lbfgs_steps: int
    phase: str

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "family": self.family,
            "mode": self.mode,
            "epsilon": self.epsilon,
            "space": self.space,
            "time_law": self.time_law,
            "time_window": self.time_window,
            "local_fraction": LOCAL_FRACTION,
            "early_fraction": EARLY_FRACTION,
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
            "include_initial": False,
        }


def main() -> None:
    arguments = _parse_args()
    _configure_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.4 требует CUDA")
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "exp4_4_local_initial_layer"
    exp4_dir = root / "outputs" / "exp4_two_layer_transient"
    exp4_3_checkpoint = root / "outputs" / "exp4_3_hard_initial_condition" / "hard_initial" / "hard_linear"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)

    reference, reference_seconds = _load_reference(problem, exp4_dir)
    print(f"FD reference совпал с экспериментом 4, решение {reference_seconds:.3f} с", flush=True)
    if arguments.phase in {"all", "check"}:
        _check(problem, reference, output_dir)
        if arguments.phase == "check":
            return
    if arguments.phase in {"all", "baseline"}:
        _run_baselines(problem, reference, device, exp4_dir, exp4_3_checkpoint, output_dir / "baseline", arguments.force)
    if arguments.phase in {"all", "screen"}:
        _run_screen(problem, reference, device, output_dir / "screen", arguments.force)
    if arguments.phase in {"all", "full"}:
        _run_full(problem, reference, device, output_dir, arguments.force)
    if arguments.phase in {"all", "report", "full", "screen", "baseline"}:
        _write_comparison(output_dir)
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.4")
    parser.add_argument("--phase", default="all", choices=("all", "check", "baseline", "screen", "full", "report"))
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


def _check(problem: TwoLayerTransient, reference, output_dir: Path) -> None:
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


def _run_baselines(problem, reference, device, exp4_dir: Path, hard_dir: Path, directory: Path, force: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _run_published_pair(
        name="e4",
        label="E4",
        family="baseline",
        problem=problem,
        reference=reference,
        device=device,
        source_dir=exp4_dir,
        metrics_key=("metrics_best", "field", "relative_l2"),
        tolerance=HEADLINE_L2_TOLERANCE,
        builder=lambda: _build_models(problem, device),
        directory=directory / "e4",
        output_dir=directory.parent,
        force=force,
        published_weights=dict(PUBLISHED_WEIGHTS),
    )
    _run_published_pair(
        name="e4_3_b",
        label="E4.3 B",
        family="baseline",
        problem=problem,
        reference=reference,
        device=device,
        source_dir=hard_dir,
        metrics_key=("score_inputs", "relative_l2"),
        tolerance=1e-5,
        builder=lambda: build_hard_pair(
            problem,
            gate=GATE_LINEAR,
            t_scale=None,
            hidden_dim=HIDDEN_DIM,
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            device=device,
        ),
        directory=directory / "e4_3_b",
        output_dir=directory.parent,
        force=force,
        published_weights=None,
        residual_key=("score_inputs", "mean_residual_rmse"),
        residual_tolerance=BASELINE_RESIDUAL_TOLERANCE,
    )


def _run_published_pair(
    *,
    name: str,
    label: str,
    family: str,
    problem,
    reference,
    device,
    source_dir: Path,
    metrics_key: tuple[str, ...],
    tolerance: float,
    builder,
    directory: Path,
    output_dir: Path,
    force: bool,
    published_weights: dict[str, float] | None,
    residual_key: tuple[str, ...] | None = None,
    residual_tolerance: float | None = None,
) -> None:
    if (directory / "metrics.json").is_file() and not force:
        print(f"{label} уже оценён", flush=True)
        return
    published = json.loads((source_dir / "metrics.json").read_text(encoding="utf-8"))
    set_seed(SEED)
    model_1, model_2 = builder()
    checkpoint = torch.load(source_dir / "checkpoint.pt", map_location=device, weights_only=False)
    model_1.load_state_dict(checkpoint["model_layer_1"])
    model_2.load_state_dict(checkpoint["model_layer_2"])
    spec = RunSpec(name, label, family, "published", None, "uniform", "uniform", None, 0, 0, "baseline")
    started = time.perf_counter()
    payload, headline, dense, profiles = _evaluate_and_pack(
        spec,
        model_1,
        model_2,
        problem,
        reference,
        device,
        train_seconds=published.get("train_seconds"),
        weights=published_weights if published_weights is not None else published.get("weights"),
        weight_report=None,
        opening_losses=None,
        final_losses=None,
        best_stage=str(checkpoint.get("best_stage", "published")),
        best_index=checkpoint.get("best_index"),
        reused_checkpoint=True,
        history=_history_from_npz(source_dir / "history.npz"),
    )
    _synchronize(device)
    payload["eval_seconds"] = time.perf_counter() - started
    actual = float(payload["score_inputs"]["relative_l2"])
    expected = float(_dig(published, metrics_key))
    gap = abs(actual - expected)
    payload["published_relative_l2"] = expected
    payload["headline_relative_l2_gap"] = gap
    if gap > tolerance:
        raise RuntimeError(f"{label}: relative L2 {actual:.6e} differs from published {expected:.6e}")
    if residual_key is not None and residual_tolerance is not None:
        residual_gap = abs(float(payload["score_inputs"]["mean_residual_rmse"]) - float(_dig(published, residual_key)))
        payload["published_residual_gap"] = residual_gap
        if residual_gap > residual_tolerance:
            raise RuntimeError(f"{label}: residual gap {residual_gap:.3e} exceeds {residual_tolerance:.3e}")
    _store(directory, payload, headline, dense, payload.pop("_history"), profiles, (model_1, model_2), problem)
    _copy_outputs(output_dir, directory, payload, name)
    print(
        f"{label}: L2 {actual:.6e}, невязка {payload['score_inputs']['mean_residual_rmse']:.6e}, "
        f"угол {payload['score_inputs']['corner_residual_rmse']:.6e}",
        flush=True,
    )
    del model_1, model_2
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _run_screen(problem, reference, device, directory: Path, force: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for spec in _screen_specs():
        payload = _run_spec(spec, problem, reference, device, directory / spec.name, directory.parent, force)
        rows.append(_selection_row(payload))
    control = next(row for row in rows if row["family"] == "control")
    if control.get("failure") or not np.isfinite(float(control["mean_residual_rmse"])):
        raise RuntimeError("короткая опора B не посчитана, отбор остановлен")
    reference_metrics = {key: float(control[key]) for key in SCORE_KEYS}
    scored = score_screen(rows, reference_metrics)
    selected = select_full_runs(scored)
    payload = {
        "reference": "hard_linear_uniform",
        "rule": {
            "score_keys": list(SCORE_KEYS),
            "residual_factor": 1.0,
            "corner_factor": 1.0,
            "relative_l2_factor": 2.0,
            "late_factor": 1.5,
            "flux_window_factor": 1.5,
            "flux_mismatch_factor": 1.5,
            "initial_flux_max": 0.05,
            "sanity_factor": 10.0,
            "max_full_runs": 2,
            "local_fraction": LOCAL_FRACTION,
            "early_fraction": EARLY_FRACTION,
            "epsilons": [0.02, 0.05, 0.1],
            "time_windows": [0.001, 0.005, 0.01],
        },
        "rows": scored,
        "selected": selected,
    }
    (directory / "selection.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    print("отбор: " + ", ".join(str(item["label"]) for item in selected), flush=True)


def _run_full(problem, reference, device, output_dir: Path, force: bool) -> None:
    selection_path = output_dir / "screen" / "selection.json"
    if not selection_path.is_file():
        raise RuntimeError("полный прогон требует screen/selection.json")
    if not (output_dir / "baseline" / "e4_3_b" / "metrics.json").is_file():
        raise RuntimeError("полный прогон требует повторной оценки checkpoint B")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    catalog = {spec.name: spec for spec in _screen_specs()}
    for item in selection["selected"]:
        source = catalog[str(item["name"])]
        spec = RunSpec(
            name=source.name,
            label=source.label,
            family=source.family,
            mode=source.mode,
            epsilon=source.epsilon,
            space=source.space,
            time_law=source.time_law,
            time_window=source.time_window,
            adam_epochs=FULL_ADAM_EPOCHS,
            lbfgs_steps=FULL_LBFGS_STEPS,
            phase="full",
        )
        _run_spec(spec, problem, reference, device, output_dir / spec.family / spec.name, output_dir, force)


def _run_spec(spec: RunSpec, problem, reference, device, directory: Path, output_dir: Path, force: bool) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.json"
    if metrics_path.is_file() and not force:
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing.get("failure") is None:
            print(f"{spec.label} уже посчитан", flush=True)
            return existing
    print(f"старт {spec.label}, Adam {spec.adam_epochs}, LBFGS {spec.lbfgs_steps}", flush=True)
    try:
        return _execute(spec, problem, reference, device, directory, output_dir)
    except Exception as exc:
        traceback.print_exc()
        payload = {
            "spec": spec.as_dict(),
            "name": spec.name,
            "label": spec.label,
            "family": spec.family,
            "phase": spec.phase,
            "seed": SEED,
            "failure": f"{type(exc).__name__}: {exc}",
        }
        metrics_path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return payload


def _execute(spec: RunSpec, problem, reference, device, directory: Path, output_dir: Path) -> dict[str, object]:
    set_seed(SEED)
    model_1, model_2 = _build(spec, problem, device)
    batch = sample_local_two_layer(
        problem,
        N_INTERIOR,
        N_BOUNDARY,
        N_INITIAL,
        N_INTERFACE,
        SEED,
        device,
        space=spec.space,
        time_law=spec.time_law,
        epsilon=spec.epsilon,
        time_window=spec.time_window,
        local_fraction=LOCAL_FRACTION,
        early_fraction=EARLY_FRACTION,
    )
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
        include_initial=False,
    )
    _synchronize(device)
    train_seconds = time.perf_counter() - started
    model_1.load_state_dict(trained.best_state[0])
    model_2.load_state_dict(trained.best_state[1])
    payload, headline, dense, profiles = _evaluate_and_pack(
        spec,
        model_1,
        model_2,
        problem,
        reference,
        device,
        train_seconds=train_seconds,
        weights=trained.weights_used,
        weight_report=trained.weight_report.as_dict(),
        opening_losses=trained.opening_losses,
        final_losses=trained.final_losses,
        best_stage=trained.best_stage,
        best_index=trained.best_index,
        reused_checkpoint=False,
        history=trained.history,
    )
    if spec.phase == "full":
        baseline = json.loads((output_dir / "baseline" / "e4_3_b" / "metrics.json").read_text(encoding="utf-8"))
        payload["acceptance"] = full_success(payload["score_inputs"], baseline["score_inputs"])
        payload["success"] = all(payload["acceptance"].values())
    _store(directory, payload, headline, dense, payload.pop("_history"), profiles, (model_1, model_2), problem)
    copy_name = spec.name if spec.phase == "full" else f"screen_{spec.name}"
    _copy_outputs(output_dir, directory, payload, copy_name)
    view = payload["score_inputs"]
    print(
        f"{spec.label}: L2 {view['relative_l2']:.3e}, q0 {view['initial_flux_error']:.3e}, "
        f"поток [0, 0.01] {view['flux_rmse_0_01']:.3e}, невязка {view['mean_residual_rmse']:.3e}, "
        f"угол {view['corner_residual_rmse']:.3e}, {train_seconds:.1f} с",
        flush=True,
    )
    del model_1, model_2, trained
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _evaluate_and_pack(
    spec: RunSpec,
    model_1,
    model_2,
    problem,
    reference,
    device,
    *,
    train_seconds,
    weights,
    weight_report,
    opening_losses,
    final_losses,
    best_stage,
    best_index,
    reused_checkpoint: bool,
    history: TransientHistory,
):
    eval_started = time.perf_counter()
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    metrics = collect_metrics(headline, dense, problem)
    diagnostics = diagnose_residual_fields(dense.x_1, dense.x_2, dense.t, dense.residual_1, dense.residual_2, problem.interface)
    metrics["score_inputs"]["corner_residual_rmse"] = corner_residual_rmse(diagnostics)
    probe = initial_probe(model_1, model_2, problem, reference, device)
    profiles = flux_profiles(model_1, model_2, problem, reference, device, times=PROFILE_TIMES)
    if float(profiles["stored_interface_gap"]) > 1e-8:
        raise RuntimeError("reconstructed initial interface flux does not match the stored FD flux")
    corner = exact_corner_residual(model_1, model_2, problem, device)
    jumps = interface_probe(
        model_1,
        model_2,
        problem,
        reference.t,
        reference.interface_temperature,
        reference.interface_flux,
        device,
    )
    _synchronize(device)
    payload: dict[str, object] = {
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
        "eval_seconds": time.perf_counter() - eval_started,
        "reused_checkpoint": reused_checkpoint,
        "failure": None,
        "parameter_count": sum(parameter.numel() for parameter in model_1.parameters())
        + sum(parameter.numel() for parameter in model_2.parameters()),
        "weights": weights,
        "weight_report": weight_report,
        "opening_losses": opening_losses,
        "final_losses": final_losses,
        "best_stage": best_stage,
        "best_index": best_index,
        "sampling_density": _density(spec, problem),
        "exact_corner_residual": corner,
        "interface_probe": jumps,
        "initial_probe": probe,
        "flux_profile_snapshots": profiles["snapshots"],
        "stored_interface_flux_gap": profiles["stored_interface_gap"],
        "residual_diagnostics": compact_diagnostics(diagnostics),
        "_history": history,
        "_diagnostics_full": diagnostics,
    }
    payload.update(metrics)
    return payload, headline, dense, profiles


def _build(spec: RunSpec, problem: TwoLayerTransient, device: torch.device):
    if spec.mode == "none":
        return build_hard_pair(
            problem,
            gate=GATE_LINEAR,
            t_scale=None,
            hidden_dim=HIDDEN_DIM,
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            device=device,
        )
    if spec.epsilon is None:
        raise ValueError(f"{spec.name} needs epsilon")
    return build_local_pair(
        problem,
        mode=spec.mode,
        epsilon=spec.epsilon,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )


def _evaluate_pair(model_1, model_2, problem, reference, device):
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    return headline, dense


def _store(directory: Path, payload: dict[str, object], headline, dense, history: TransientHistory, profiles, models, problem) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    diagnostics = payload.pop("_diagnostics_full")
    stored = dict(payload)
    (directory / "metrics.json").write_text(json.dumps(_json_ready(stored), indent=2), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(_json_ready(stored["spec"]), indent=2), encoding="utf-8")
    np.savez_compressed(directory / "history.npz", **history_arrays(history))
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
    np.savez_compressed(directory / "interface.npz", **interface_series(dense))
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
    _save_profile_arrays(directory / "residual_profiles.npz", diagnostics)
    torch.save(
        {
            "model_layer_1": models[0].state_dict(),
            "model_layer_2": models[1].state_dict(),
            "spec": stored["spec"],
            "weights": stored["weights"],
            "seed": SEED,
            "best_stage": stored["best_stage"],
            "best_index": stored["best_index"],
        },
        directory / "checkpoint.pt",
    )
    save_run_figures(directory, dense, history, problem, profiles, stored["initial_probe"], stored["time_ranges"])
    save_local_figures(directory, dense, diagnostics, problem)
    del headline
    payload.update(stored)


def _save_profile_arrays(path: Path, diagnostics: dict[str, object]) -> None:
    profiles = diagnostics["profiles"]
    assert isinstance(profiles, dict)
    cuts = profiles["times"]
    traces = profiles["coordinates"]
    assert isinstance(cuts, list) and isinstance(traces, list)
    payload = {
        "profile_time": np.asarray([float(item["time"]) for item in cuts], dtype=np.float64),
        "x_1": np.asarray(cuts[0]["x_1"], dtype=np.float64),
        "x_2": np.asarray(cuts[0]["x_2"], dtype=np.float64),
        "residual_1": np.vstack([np.asarray(item["residual_1"], dtype=np.float64) for item in cuts]),
        "residual_2": np.vstack([np.asarray(item["residual_2"], dtype=np.float64) for item in cuts]),
        "trace_x": np.asarray([float(item["x"]) for item in traces], dtype=np.float64),
        "trace_t": np.asarray(traces[0]["t"], dtype=np.float64),
        "trace_residual": np.vstack([np.asarray(item["residual"], dtype=np.float64) for item in traces]),
    }
    np.savez_compressed(path, **payload)


def _copy_outputs(output_dir: Path, directory: Path, payload: dict[str, object], output_name: str) -> None:
    metrics_dir = output_dir / "metrics"
    checkpoints_dir = output_dir / "checkpoints"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{output_name}.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    source = directory / "checkpoint.pt"
    if source.is_file():
        shutil.copy2(source, checkpoints_dir / f"{output_name}.pt")


def _write_comparison(output_dir: Path) -> None:
    rows = _comparison_rows(output_dir)
    comparison = output_dir / "comparison"
    figures = output_dir / "figures"
    comparison.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (comparison / "summary.json").write_text(
        json.dumps(
            _json_ready(
                [
                    {
                        "name": row["name"],
                        "label": row["label"],
                        "score_inputs": row.get("score_inputs"),
                        "acceptance": row.get("acceptance"),
                        "success": row.get("success"),
                    }
                    for row in rows
                ]
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    if len(rows) < 2 or any("score_inputs" not in row for row in rows):
        return
    save_ratio_chart(rows, comparison / "metrics_vs_e4.png", reference_label="E4")
    save_ratio_chart(rows, figures / "metrics_vs_e4.png", reference_label="E4")
    if any(row["name"] == "e4_3_b" for row in rows):
        ordered = [row for row in rows if row["name"] == "e4_3_b"] + [row for row in rows if row["name"] != "e4_3_b"]
        save_ratio_chart(ordered, comparison / "metrics_vs_b.png", reference_label="E4.3 B")
        save_ratio_chart(ordered, figures / "metrics_vs_b.png", reference_label="E4.3 B")
    if all("residual_diagnostics" in row for row in rows):
        save_zone_comparison(rows, comparison / "residual_distance_share.png")
        save_zone_comparison(rows, figures / "residual_distance_share.png")
        save_window_comparison(rows, comparison / "residual_time_share.png")
        save_window_comparison(rows, figures / "residual_time_share.png")
    curves = []
    for row in rows:
        series = _interface_curve(output_dir, row)
        if series is not None:
            curves.append(series)
    if len(curves) >= 2:
        save_flux_overlay(curves, comparison / "initial_flux_overlay.png")
        save_flux_overlay(curves, figures / "initial_flux_overlay.png")


def _comparison_rows(output_dir: Path) -> list[dict[str, object]]:
    rows = []
    for name in ("e4", "e4_3_b"):
        path = output_dir / "baseline" / name / "metrics.json"
        if path.is_file():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    for family in ("local_sampling", "local_representation", "local_network"):
        family_dir = output_dir / family
        if not family_dir.is_dir():
            continue
        for path in sorted(family_dir.glob("*/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("phase") == "full" and payload.get("failure") is None:
                rows.append(payload)
    return rows


def _interface_curve(output_dir: Path, row: dict[str, object]):
    if row["family"] == "baseline":
        path = output_dir / "baseline" / str(row["name"]) / "interface.npz"
    else:
        path = output_dir / str(row["family"]) / str(row["name"]) / "interface.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    return (str(row["label"]), data["t"], data["flux_1"], data["flux_fd"])


def _screen_specs() -> list[RunSpec]:
    specs = []
    for config in screen_configurations():
        specs.append(
            RunSpec(
                name=str(config["name"]),
                label=str(config["label"]),
                family=str(config["family"]),
                mode=str(config["mode"]),
                epsilon=None if config["epsilon"] is None else float(config["epsilon"]),
                space=str(config["space"]),
                time_law=str(config["time_law"]),
                time_window=None if config["time_window"] is None else float(config["time_window"]),
                adam_epochs=SCREEN_ADAM_EPOCHS,
                lbfgs_steps=SCREEN_LBFGS_STEPS,
                phase="screen",
            )
        )
    if len(specs) != 22:
        raise RuntimeError(f"screen grid changed: {len(specs)} configurations")
    if specs[0].family != "control":
        raise RuntimeError("the first screen configuration must be the short hard-initial control")
    return specs


def _selection_row(payload: dict[str, object]) -> dict[str, object]:
    row: dict[str, object] = {
        "name": payload.get("name"),
        "label": payload.get("label"),
        "family": payload.get("family"),
        "phase": payload.get("phase"),
        "failure": payload.get("failure"),
    }
    inputs = payload.get("score_inputs")
    if not isinstance(inputs, dict) or payload.get("failure"):
        for key in SCORE_KEYS:
            row[key] = float("nan")
        return row
    for key in SCORE_KEYS:
        row[key] = float(inputs[key])
    return row


def _density(spec: RunSpec, problem: TwoLayerTransient) -> dict[str, float]:
    notes: dict[str, float] = {}
    if spec.space == "interface" and spec.epsilon is not None:
        notes["space_density_ratio"] = enrichment_ratio(LOCAL_FRACTION, float(problem.length_1), float(spec.epsilon))
    if spec.time_law == "early" and spec.time_window is not None:
        notes["time_density_ratio"] = enrichment_ratio(
            EARLY_FRACTION,
            float(problem.t_final - problem.t_min),
            float(spec.time_window),
        )
    return notes


def _history_from_npz(path: Path) -> TransientHistory:
    data = np.load(path, allow_pickle=True)
    history = TransientHistory()
    history.total = [float(item) for item in data["total"]]
    history.stage = [str(item) for item in data["stage"].tolist()]
    for name in ("physics_1", "physics_2", "boundary", "initial", "interface_temperature", "interface_flux"):
        if name in data.files:
            setattr(history, name, [float(item) for item in data[name]])
    if "initial_flux" in data.files:
        history.initial_flux = [float(item) for item in data["initial_flux"]]
    return history


def _dig(payload: dict, keys: tuple[str, ...]):
    value = payload
    for key in keys:
        value = value[key]
    return value


if __name__ == "__main__":
    main()
