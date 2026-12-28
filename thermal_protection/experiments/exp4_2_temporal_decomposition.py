"""Эксперимент 4.2: временная декомпозиция нестационарной двухслойной PINN.

Вариант A — две сети на ``[0, 0.1]``, для полной оценки берётся checkpoint
эксперимента 4. Вариант B обучает четыре сети вместе. Вариант C сначала
обучает ранний сегмент, затем поздний с замороженной температурой на разрезе.
Короткий отбор сравнивает три положения разреза и, отдельно, непрерывность
``T_t``. Полный бюджет получают не больше трёх конфигураций, выбранных до
просмотра полного обучения.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.temporal_segments import EARLY_POINT_FRACTION, sample_decomposition
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation import field_metrics
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.temporal_decomposition import (
    TimeCutDiagnostics,
    collect_run_metrics,
    evaluate_decomposition,
    single_network_time_cut,
)
from thermal_protection.evaluation.transient_two_layer import TransientEvaluation, evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_initial_layer import PUBLISHED_WEIGHTS
from thermal_protection.experiments.exp4_2_report import write_report
from thermal_protection.experiments.exp4_2_selection import score_screen, select_full_runs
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
from thermal_protection.models.temporal import TemporalDecomposition
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.temporal_decomposition import (
    DecompositionHistory,
    history_arrays,
    train_joint,
    train_sequential,
)
from thermal_protection.training.transient_two_layer import TransientHistory, train_transient_two_layer
from thermal_protection.visualization.temporal_decomposition import save_decomposition_figures

SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
SCREEN_LOG_EVERY = 400
FULL_LOG_EVERY = 500
TIME_SPLIT_VALUES = (0.0025, 0.005, 0.01)
DENSE_SNAPSHOTS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.075, 0.1)
N_TIME = N_INITIAL


@dataclass(frozen=True)
class RunSpec:
    name: str
    variant: str
    t_cut: float
    match_time_derivative: bool
    adam_epochs: int
    lbfgs_steps: int
    phase: str

    def label(self) -> str:
        if self.variant == "baseline":
            return "A"
        prefix = {"joint": "B", "sequential": "C"}[self.variant]
        suffix = "+Tt" if self.match_time_derivative else ""
        return f"{prefix}{suffix} {self.t_cut:g}"

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "variant": self.variant,
            "label": self.label(),
            "t_cut": self.t_cut,
            "match_time_derivative": self.match_time_derivative,
            "adam_epochs": self.adam_epochs,
            "lbfgs_steps": self.lbfgs_steps,
            "phase": self.phase,
            "seed": SEED,
            "adam_lr": ADAM_LR,
            "hidden_dim": HIDDEN_DIM,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "early_point_fraction": EARLY_POINT_FRACTION,
            "n_interior": N_INTERIOR,
            "n_boundary": N_BOUNDARY,
            "n_initial": N_INITIAL,
            "n_interface": N_INTERFACE,
            "n_time": N_TIME,
            "warm_start": False,
        }


def main() -> None:
    arguments = _parse_args()
    _configure_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.2 требует CUDA")
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_2_temporal_decomposition"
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
        _run_screen(problem, reference, device, output_dir / "screen", arguments.force)
    if arguments.phase in {"all", "full"}:
        _run_full(problem, reference, device, output_dir, arguments.force)
    if arguments.phase in {"all", "report", "full", "screen", "baseline"}:
        write_report(output_dir, exp4_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.2")
    parser.add_argument("--phase", default="all", choices=("all", "check", "baseline", "screen", "full", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _configure_cuda() -> None:
    if torch.cuda.is_available():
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
    for t_cut in TIME_SPLIT_VALUES:
        _assert_on_grid(reference.t, t_cut)
    return reference, seconds


def _check(problem: TwoLayerTransient, reference, device: torch.device, output_dir: Path) -> None:
    convergence_path = output_dir / "fd_convergence.json"
    if not convergence_path.is_file():
        convergence = _finer_grid(problem, reference)
        convergence_path.write_text(json.dumps(_json_ready(convergence), indent=2), encoding="utf-8")
        print(
            f"сетка 1600×8001 против 800×4001: RMSE {convergence['rmse']:.3e}, "
            f"{convergence['seconds']:.1f} с",
            flush=True,
        )
    else:
        print("сходимость FD уже посчитана", flush=True)
    repeat = _repeat_short_joint(problem, device)
    print(f"повтор короткого joint, max |Δloss| = {repeat['max_abs_difference']:.3e}", flush=True)
    (output_dir / "determinism.json").write_text(json.dumps(repeat, indent=2), encoding="utf-8")


def _finer_grid(problem: TwoLayerTransient, reference) -> dict[str, object]:
    fine, seconds = _solve(problem, 1600, 8001)
    compared = np.empty_like(reference.temperature)
    flux = np.empty_like(reference.interface_flux)
    for index, moment in enumerate(reference.t):
        fine_index = int(np.argmin(np.abs(fine.t - moment)))
        if abs(float(fine.t[fine_index]) - float(moment)) > 1e-8:
            raise RuntimeError("fine and reference time grids are not nested")
        compared[index] = np.interp(reference.x, fine.x, fine.temperature[fine_index])
        flux[index] = fine.interface_flux[fine_index]
    gap = field_metrics(reference.temperature, compared)
    flux_error = reference.interface_flux - flux
    result = {
        "fine_cells": int(fine.x.size),
        "fine_times": int(fine.t.size),
        "seconds": seconds,
        "rmse": gap.rmse,
        "max_abs": gap.max_abs,
        "relative_l2": gap.relative_l2,
        "interface_flux_rmse": float(np.sqrt(np.mean(flux_error**2))),
        "interface_flux_max_abs": float(np.max(np.abs(flux_error))),
        "fine_energy_balance_max_abs": float(np.max(np.abs(fine.energy_balance_error))),
        "reference_energy_balance_max_abs": float(np.max(np.abs(reference.energy_balance_error))),
    }
    del fine, compared
    return result


def _repeat_short_joint(problem: TwoLayerTransient, device: torch.device) -> dict[str, float]:
    first = _short_joint_loss(problem, device)
    second = _short_joint_loss(problem, device)
    difference = max(abs(left - right) for left, right in zip(first, second, strict=True))
    return {"steps": 2.0, "max_abs_difference": difference, "first_total": first[-1], "second_total": second[-1]}


def _short_joint_loss(problem: TwoLayerTransient, device: torch.device) -> list[float]:
    set_seed(SEED)
    model = TemporalDecomposition(problem, 0.01, hidden_dim=16, num_hidden_layers=2).to(device)
    batch = sample_decomposition(problem, 0.01, 64, 16, 16, 16, 16, SEED, device)
    trained = train_joint(
        model,
        batch,
        problem,
        adam_epochs=2,
        adam_lr=ADAM_LR,
        lbfgs_steps=0,
        log_every=1,
        match_time_derivative=False,
    )
    totals = list(trained.history.total)
    del model, trained
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return totals


def _run_screen(problem: TwoLayerTransient, reference, device: torch.device, directory: Path, force: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    reference_score: dict[str, float] | None = None
    for spec in _screen_specs():
        metrics = _execute(spec, problem, reference, device, directory / spec.name, force)
        if spec.variant == "baseline":
            reference_score = dict(metrics["score_inputs"])
            continue
        rows.append(_selection_row(spec, metrics))
    if reference_score is None:
        raise RuntimeError("screen baseline did not produce a score")
    scored = score_screen(rows, reference_score)
    selected = select_full_runs(scored)
    payload = {
        "reference_score_inputs": reference_score,
        "rows": scored,
        "selected": selected,
        "rule": (
            "Счёт и пороги заданы в exp4_2_selection.py до полного обучения. "
            "Совместный и последовательный варианты выбираются отдельно. "
            "Непрерывность T_t добавляется только если проходит пороги и не проигрывает "
            "совместному варианту больше чем на 10% по счёту либо уменьшает начальный поток вдвое."
        ),
    }
    (directory / "selection.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    for item in selected:
        print(
            f"в полное обучение: {item['label']}, счёт {float(item['score']):.3f}, "
            f"пороги {'да' if item['passes_gates'] else 'нет'}",
            flush=True,
        )


def _run_full(problem: TwoLayerTransient, reference, device: torch.device, output_dir: Path, force: bool) -> None:
    selection_path = output_dir / "screen" / "selection.json"
    if not selection_path.is_file():
        raise RuntimeError("нет screen/selection.json: сначала нужен короткий отбор")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    for item in selection["selected"]:
        spec = RunSpec(
            name=str(item["name"]),
            variant=str(item["variant"]),
            t_cut=float(item["t_cut"]),
            match_time_derivative=bool(item["match_time_derivative"]),
            adam_epochs=ADAM_EPOCHS,
            lbfgs_steps=LBFGS_STEPS,
            phase="full",
        )
        destination = _full_directory_name(spec)
        print(f"полное обучение {spec.label()} -> {destination}", flush=True)
        _execute(spec, problem, reference, device, output_dir / destination, force)


def _run_published_baseline(
    problem: TwoLayerTransient,
    reference,
    device: torch.device,
    exp4_dir: Path,
    directory: Path,
    force: bool,
) -> None:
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
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    published_l2 = float(published["metrics_best"]["field"]["relative_l2"])
    actual_l2 = float(headline.metrics["field"]["relative_l2"])
    if abs(published_l2 - actual_l2) > 5e-4:
        raise RuntimeError(f"checkpoint relative L2 {actual_l2} differs from published {published_l2}")
    scale = float(headline.metrics["flux_scale"])
    time_cut = single_network_time_cut(model_1, model_2, 0.01, problem, reference, device, scale)
    metrics = collect_run_metrics(headline, dense, problem, time_cut, 0.01)
    print(
        f"checkpoint: L2 {actual_l2:.6e}, начальный поток {metrics['score_inputs']['initial_flux_error']:.6e}",
        flush=True,
    )
    history = _history_from_npz(exp4_dir / "history.npz")
    _persist(
        directory,
        problem,
        device,
        RunSpec("baseline", "baseline", 0.01, False, ADAM_EPOCHS, LBFGS_STEPS, "baseline"),
        None,
        float(published.get("train_seconds", 0.0)),
        headline,
        dense,
        time_cut,
        metrics,
        history,
        weights={"published": PUBLISHED_WEIGHTS},
        extra={"source": "exp4 checkpoint", "published_relative_l2": published_l2, "time_split": False},
    )
    del model_1, model_2
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _execute(spec: RunSpec, problem: TwoLayerTransient, reference, device: torch.device, directory: Path, force: bool) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file() and not force:
        print(f"{spec.name} уже посчитан", flush=True)
        return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    print(f"старт {spec.phase} {spec.label()}", flush=True)
    _synchronize(device)
    started = time.perf_counter()
    if spec.variant == "baseline":
        result, weights, history = _train_baseline(spec, problem, device)
        model_holder = result
    else:
        model, trained = _train_decomposition(spec, problem, device, directory)
        result = model
        weights = trained.weights_used
        history = trained.history
        model_holder = (model, trained)
    _synchronize(device)
    train_seconds = time.perf_counter() - started
    if spec.variant == "baseline":
        model_1, model_2 = result
        headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
        time_cut = single_network_time_cut(
            model_1,
            model_2,
            spec.t_cut,
            problem,
            reference,
            device,
            float(headline.metrics["flux_scale"]),
        )
        network_count = 2
        gradient_norms = {}
        early_frozen = False
        opening = {}
        final = {}
        best_stage = "screen-baseline"
        best_index = -1
    else:
        model, trained = model_holder
        headline, dense, time_cut = _evaluate_model(model, problem, reference, device)
        network_count = 4
        gradient_norms = trained.gradient_norms_first_step
        opening = trained.opening_losses
        final = trained.final_losses
        best_stage = trained.best_stage
        best_index = trained.best_index
        early_frozen = bool(trained.early_frozen_during_late)
    metrics = collect_run_metrics(headline, dense, problem, time_cut, spec.t_cut)
    _persist(
        directory,
        problem,
        device,
        spec,
        model_holder if spec.variant != "baseline" else None,
        train_seconds,
        headline,
        dense,
        time_cut,
        metrics,
        history,
        weights=weights,
        extra={
            "time_split": spec.variant != "baseline",
            "network_count": network_count,
            "gradient_norms_first_step": gradient_norms,
            "opening_losses": opening,
            "final_losses": final,
            "best_stage": best_stage,
            "best_index": best_index,
            "early_frozen_during_late": early_frozen,
        },
    )
    del model_holder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def _train_baseline(spec: RunSpec, problem: TwoLayerTransient, device: torch.device):
    set_seed(SEED)
    model_1, model_2 = _build_models(problem, device)
    batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, SEED, device)
    trained = train_transient_two_layer(
        model_1,
        model_2,
        batch,
        problem,
        adam_epochs=spec.adam_epochs,
        adam_lr=ADAM_LR,
        lbfgs_steps=spec.lbfgs_steps,
        log_every=SCREEN_LOG_EVERY,
        weights=dict(PUBLISHED_WEIGHTS),
    )
    model_1.load_state_dict(trained.best_state[0])
    model_2.load_state_dict(trained.best_state[1])
    return (model_1, model_2), {"published": trained.weights_used}, _history_from_transient(trained.history)


def _train_decomposition(spec: RunSpec, problem: TwoLayerTransient, device: torch.device, directory: Path):
    set_seed(SEED)
    model = TemporalDecomposition(problem, spec.t_cut, HIDDEN_DIM, NUM_HIDDEN_LAYERS).to(device)
    batch = sample_decomposition(
        problem,
        spec.t_cut,
        N_INTERIOR,
        N_BOUNDARY,
        N_INITIAL,
        N_INTERFACE,
        N_TIME,
        SEED,
        device,
    )
    trainer = train_sequential if spec.variant == "sequential" else train_joint
    log_every = FULL_LOG_EVERY if spec.phase == "full" else SCREEN_LOG_EVERY
    trained = trainer(
        model,
        batch,
        problem,
        adam_epochs=spec.adam_epochs,
        adam_lr=ADAM_LR,
        lbfgs_steps=spec.lbfgs_steps,
        log_every=log_every,
        match_time_derivative=spec.match_time_derivative,
    )
    _load_decomposition(model, trained.best_state)
    torch.save(
        {
            "state": trained.best_state,
            "variant": spec.variant,
            "t_cut": spec.t_cut,
            "match_time_derivative": spec.match_time_derivative,
            "weights": trained.weights_used,
            "seed": SEED,
            "best_stage": trained.best_stage,
            "best_index": trained.best_index,
            "counts": batch.counts,
        },
        directory / "checkpoint.pt",
    )
    (directory / "counts.json").write_text(json.dumps(batch.counts, indent=2), encoding="utf-8")
    return model, trained


def _evaluate_pair(model_1, model_2, problem: TwoLayerTransient, reference, device: torch.device):
    headline_index, dense_index, headline_snapshots = _index_sets(problem, reference)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    return headline, dense


def _evaluate_model(model: TemporalDecomposition, problem: TwoLayerTransient, reference, device: torch.device):
    headline_index, dense_index, headline_snapshots = _index_sets(problem, reference)
    headline, _ignored = evaluate_decomposition(
        model, problem, reference, headline_index, headline_snapshots, device
    )
    dense, time_cut = evaluate_decomposition(
        model,
        problem,
        reference,
        dense_index,
        np.asarray(DENSE_SNAPSHOTS, dtype=np.float64),
        device,
        flux_scale=float(headline.metrics["flux_scale"]),
    )
    del _ignored
    return headline, dense, time_cut


def _index_sets(problem: TwoLayerTransient, reference):
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES + TIME_SPLIT_VALUES)
    return headline_index, dense_index, headline_snapshots


def _persist(
    directory: Path,
    problem: TwoLayerTransient,
    device: torch.device,
    spec: RunSpec,
    trained_model,
    train_seconds: float,
    headline: TransientEvaluation,
    dense: TransientEvaluation,
    time_cut: TimeCutDiagnostics,
    metrics: dict[str, object],
    history: DecompositionHistory,
    weights: dict[str, object],
    extra: dict[str, object],
) -> None:
    figures = save_decomposition_figures(directory, dense, time_cut, history, problem, spec.t_cut)
    config = {
        **spec.as_dict(),
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "weights": weights,
        "train_seconds": train_seconds,
    }
    payload = {
        "experiment": "exp4_2_temporal_decomposition",
        **config,
        **extra,
        "metrics": metrics,
        "score_inputs": metrics["score_inputs"],
        "figures": figures,
    }
    (directory / "config.json").write_text(json.dumps(_json_ready(config), indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(directory / "history.npz", **history_arrays(history))
    np.savez_compressed(
        directory / "comparison.npz",
        x=headline.x,
        t=headline.t,
        pinn=headline.pinn,
        finite_difference=headline.reference,
        interface_temperature_1=headline.interface_temperature_1,
        interface_temperature_2=headline.interface_temperature_2,
        interface_flux_1=headline.interface_flux_1,
        interface_flux_2=headline.interface_flux_2,
        interface_flux_fd=headline.interface_flux_reference,
        residual_1=headline.residual_1,
        residual_2=headline.residual_2,
    )
    np.savez_compressed(
        directory / "diagnostics.npz",
        x=time_cut.x,
        t=dense.t,
        temperature_early=time_cut.temperature_early,
        temperature_late=time_cut.temperature_late,
        temperature_fd=time_cut.temperature_fd,
        derivative_early=time_cut.derivative_early,
        derivative_late=time_cut.derivative_late,
        derivative_fd=time_cut.derivative_fd,
        interface_flux_1=dense.interface_flux_1,
        interface_flux_2=dense.interface_flux_2,
        interface_flux_fd=dense.interface_flux_reference,
        absolute_error=np.abs(dense.pinn - dense.reference),
    )
    (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    del trained_model


def _selection_row(spec: RunSpec, metrics: dict[str, object]) -> dict[str, object]:
    score = dict(metrics["score_inputs"])
    row: dict[str, object] = {
        "name": spec.name,
        "variant": spec.variant,
        "t_cut": spec.t_cut,
        "match_time_derivative": spec.match_time_derivative,
        "label": spec.label(),
        "train_seconds": metrics["train_seconds"],
        "score_inputs": score,
    }
    row.update(score)
    return row


def _screen_specs() -> list[RunSpec]:
    specs = [
        RunSpec("baseline", "baseline", 0.01, False, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"),
    ]
    for t_cut in TIME_SPLIT_VALUES:
        tag = f"{t_cut:.4f}".replace(".", "_")
        specs.append(RunSpec(f"joint_tc_{tag}", "joint", t_cut, False, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen"))
        specs.append(
            RunSpec(f"sequential_tc_{tag}", "sequential", t_cut, False, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen")
        )
        specs.append(
            RunSpec(f"joint_tc_{tag}_dt", "joint", t_cut, True, SCREEN_ADAM_EPOCHS, SCREEN_LBFGS_STEPS, "screen")
        )
    return specs


def _full_directory_name(spec: RunSpec) -> str:
    if spec.variant == "sequential":
        return "sequential"
    if spec.match_time_derivative:
        return "joint_derivative"
    return "joint"


def _history_from_transient(history: TransientHistory) -> DecompositionHistory:
    converted = DecompositionHistory()
    converted.total = list(history.total)
    converted.stage = list(history.stage)
    converted.components = {
        "physics_1": list(history.physics_1),
        "physics_2": list(history.physics_2),
        "boundary": list(history.boundary),
        "initial": list(history.initial),
        "interface_temperature": list(history.interface_temperature),
        "interface_flux": list(history.interface_flux),
    }
    if history.initial_flux:
        converted.components["initial_flux"] = list(history.initial_flux)
    return converted


def _history_from_npz(path: Path) -> DecompositionHistory:
    data = np.load(path)
    history = DecompositionHistory()
    history.total = data["total"].astype(float).tolist()
    history.stage = data["stage"].tolist()
    for key in ("physics_1", "physics_2", "boundary", "initial", "interface_temperature", "interface_flux"):
        history.components[key] = data[key].astype(float).tolist()
    return history


def _load_decomposition(model: TemporalDecomposition, state: dict[str, dict[str, torch.Tensor]]) -> None:
    for name, network in model.named_networks().items():
        network.load_state_dict(state[name])


def _assert_on_grid(t: np.ndarray, t_cut: float) -> None:
    index = int(np.argmin(np.abs(t - t_cut)))
    if abs(float(t[index]) - float(t_cut)) > 1e-8:
        raise RuntimeError(f"t_cut {t_cut} is not on the finite-difference grid")


if __name__ == "__main__":
    main()
