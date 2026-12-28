"""Эксперимент 4.1: начальный слой двухслойной PINN.

Короткий отбор и полные прогоны лежат в разных каталогах. Результаты
эксперимента 4 не перезаписываются. Веса базовой стратегии — те числа,
которые эксперимент 4 уже зафиксировал; свежее правило ``1/L_i`` пишется
в отчёт, но не подменяет их, иначе сравнение выборок смешалось бы со сменой весов.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.time_sampling import TimeSampling, early_fractions
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.early_time import (
    EARLY_TIMES,
    TimeWindow,
    curves_along_time,
    diagnostic_time_indices,
    reference_flux_rise,
    time_range_table,
    traces_at_times,
    window_metrics,
)
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_report import write_comparison
from thermal_protection.experiments.exp4_1_selection import choose_candidate
from thermal_protection.experiments.exp4_two_layer_transient import (
    ADAM_EPOCHS,
    ADAM_LR,
    EVAL_STRIDE,
    LBFGS_STEPS,
    N_BOUNDARY,
    N_INITIAL,
    N_INTERFACE,
    N_INTERIOR,
    SEED,
    SNAPSHOT_FRACTIONS,
    _build_models,
    _json_ready,
    _solve,
    _synchronize,
)
from thermal_protection.losses.transient_two_layer import balance_transient_weights, compute_transient_losses, initial_interface_slope
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import TransientHistory, history_arrays, train_transient_two_layer
from thermal_protection.visualization.exp4_1 import save_early_error_map
from thermal_protection.visualization.transient_two_layer import save_transient_figures

SCREEN_ADAM_EPOCHS = 1200
SCREEN_LBFGS_STEPS = 6
SCREEN_LOG_EVERY = 400
FULL_LOG_EVERY = 500
GEOMETRIC_POWERS = (1.5, 2.0, 3.0)
FLUX_WEIGHTS = (0.1, 1.0, 10.0)
PUBLISHED_WEIGHTS = {
    "physics_1": 0.01,
    "physics_2": 0.01,
    "boundary": 0.2298466649167291,
    "initial": 0.21046422111653162,
    "interface_temperature": 0.17118550306727984,
    "interface_flux": 0.01,
}
PUBLISHED_INITIAL_LOSSES = {
    "physics_1": 1748.3876953125,
    "physics_2": 17264.0703125,
    "boundary": 4.35072660446167,
    "initial": 4.751401424407959,
    "interface_temperature": 5.841616153717041,
    "interface_flux": 163.78292846679688,
}
WEIGHT_MODES = {
    "baseline": {},
    "equal": {"physics_1": 1.0, "physics_2": 1.0, "interface_flux": 1.0},
    "flux_priority": {"physics_1": 0.1, "physics_2": 0.1, "interface_flux": 1.0},
    "physics_priority": {"physics_1": 1.0, "physics_2": 1.0, "interface_flux": 0.1},
}


@dataclass(frozen=True)
class RunSpec:
    name: str
    phase: str
    experiment_id: str
    sampling_kind: str
    power: float
    lambda_initial_flux: float
    weight_mode: str
    adam_epochs: int
    lbfgs_steps: int

    def sampling(self) -> TimeSampling:
        if self.sampling_kind == "uniform":
            return TimeSampling("uniform")
        if self.sampling_kind == "geometric":
            return TimeSampling("geometric", power=self.power)
        if self.sampling_kind == "mixed":
            return TimeSampling("mixed", power=self.power, uniform_fraction=0.5, early_time_fraction=0.5)
        raise ValueError(f"unknown sampling kind {self.sampling_kind}")

    def weights(self) -> dict[str, float]:
        resolved = dict(PUBLISHED_WEIGHTS)
        resolved.update(WEIGHT_MODES[self.weight_mode])
        return resolved

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "phase": self.phase,
            "experiment_id": self.experiment_id,
            "sampling": self.sampling().as_dict(),
            "lambda_initial_flux": self.lambda_initial_flux,
            "weight_mode": self.weight_mode,
            "weights": self.weights(),
            "adam_epochs": self.adam_epochs,
            "adam_lr": ADAM_LR,
            "lbfgs_steps": self.lbfgs_steps,
            "seed": SEED,
            "n_interior": N_INTERIOR,
            "n_boundary": N_BOUNDARY,
            "n_initial": N_INITIAL,
            "n_interface": N_INTERFACE,
            "adaptive_sampling": False,
            "time_decomposition": False,
            "weight_note": (
                "Числовые веса базового режима взяты из эксперимента 4 и одинаковы для всех таких прогонов. "
                "Правило 1/L_i пересчитывается и сохраняется, но не подменяет эти числа."
            ),
        }


def main() -> None:
    arguments = _parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("эксперимент 4.1 требует CUDA")
    device = torch.device("cuda")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_1_initial_layer"
    exp4_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_two_layer_transient"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)

    reference, reference_seconds = _load_reference(problem, exp4_dir)
    print(f"FD reference совпал с экспериментом 4, решение {reference_seconds:.3f} с", flush=True)
    if arguments.phase in {"all", "check", "baseline"}:
        _check_published_balance(problem, device)
        _check_initial_slope(problem)
    if arguments.phase in {"all", "check"} and arguments.phase == "check":
        return
    if arguments.phase in {"all", "baseline"}:
        _analyze_baseline(problem, device, reference, exp4_dir, output_dir / "baseline", arguments.force)
    if arguments.phase in {"all", "screen"}:
        _run_screen(problem, device, reference, output_dir / "screen", arguments.force)
    if arguments.phase in {"all", "full"}:
        selection = _load_selection(output_dir / "screen")
        _run_full(problem, device, reference, output_dir, selection, arguments.force)
    if arguments.phase in {"all", "report", "full", "screen"}:
        write_comparison(output_dir, exp4_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.1")
    parser.add_argument("--phase", default="all", choices=("all", "check", "baseline", "screen", "full", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _load_reference(problem: TwoLayerTransient, exp4_dir: Path):
    published = np.load(exp4_dir / "fd_reference.npz")
    reference, seconds = _solve(problem, int(published["x"].shape[0]), int(published["t"].shape[0]))
    temperature_gap = float(np.max(np.abs(published["temperature"] - reference.temperature)))
    flux_gap = float(np.max(np.abs(published["interface_flux"] - reference.interface_flux)))
    if temperature_gap > 1e-8 or flux_gap > 1e-8:
        raise RuntimeError(f"FD reference differs from experiment 4: temperature {temperature_gap}, flux {flux_gap}")
    return reference, seconds


def _check_initial_slope(problem: TwoLayerTransient) -> None:
    slope = initial_interface_slope(problem)
    if abs(slope) > 1e-12:
        raise RuntimeError(f"initial interface slope is {slope}, expected 0")
    print(f"начальная производная на стыке: {slope:.3e}", flush=True)


def _check_published_balance(problem: TwoLayerTransient, device: torch.device) -> None:
    set_seed(SEED)
    model_1, model_2 = _build_models(problem, device)
    batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, SEED, device)
    opening = compute_transient_losses(model_1, model_2, batch, problem)
    report = balance_transient_weights(opening)
    mismatches: list[str] = []
    for name, expected in PUBLISHED_INITIAL_LOSSES.items():
        actual = float(report.initial_losses[name])
        if abs(actual - expected) > 1e-2 + 1e-3 * abs(expected):
            mismatches.append(f"loss {name}: actual {actual}, published {expected}")
    for name, expected in PUBLISHED_WEIGHTS.items():
        actual = float(report.weights[name])
        if abs(actual - expected) > 1e-5 + 1e-4 * abs(expected):
            mismatches.append(f"weight {name}: actual {actual}, published {expected}")
    del model_1, model_2, opening
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if mismatches:
        raise RuntimeError("uniform initialization does not reproduce experiment 4:\n" + "\n".join(mismatches))
    print("равномерная инициализация воспроизводит веса эксперимента 4", flush=True)


def _analyze_baseline(
    problem: TwoLayerTransient,
    device: torch.device,
    reference,
    exp4_dir: Path,
    directory: Path,
    force: bool,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "analysis.json").is_file() and not force:
        print("baseline уже разобран", flush=True)
        return
    published = json.loads((exp4_dir / "metrics.json").read_text(encoding="utf-8"))
    model_1, model_2 = _build_models(problem, device)
    _load_checkpoint(exp4_dir / "checkpoint.pt", model_1, model_2, device)
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    score = _score_inputs(headline.metrics, headline, dense, problem)
    published_l2 = float(published["metrics_best"]["field"]["relative_l2"])
    gap = abs(published_l2 - float(score["relative_l2"]))
    if gap > 5e-4:
        raise RuntimeError(f"checkpoint re-evaluation relative L2 {score['relative_l2']} differs from published {published_l2}")
    history = _history_from_npz(exp4_dir / "history.npz")
    save_transient_figures(directory, headline, history, problem)
    _save_dense_products(directory, dense, problem, headline)
    analysis = {
        "source": "exp4 checkpoint",
        "published_relative_l2": published_l2,
        "relative_l2_gap": gap,
        "published_flux_mismatch_over_scale": float(published["metrics_best"]["flux_mismatch_over_scale"]),
        "published_train_seconds": float(published["train_seconds"]),
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "score_inputs": score,
        "time_ranges": time_range_table(dense, problem),
        "traces": traces_at_times(dense, EARLY_TIMES, problem.conductivity_1, problem.conductivity_2),
        "flux_rise": reference_flux_rise(reference.t, reference.interface_flux),
        "headline": headline.metrics,
    }
    (directory / "analysis.json").write_text(json.dumps(_json_ready(analysis), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"baseline re-eval relative L2 {score['relative_l2']:.6e}, "
        f"начальный поток {score['initial_flux_error']:.6e}, разрыв с публикацией {gap:.3e}",
        flush=True,
    )
    del model_1, model_2
    torch.cuda.empty_cache()


def _run_screen(problem: TwoLayerTransient, device: torch.device, reference, directory: Path, force: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    uniform = _screen_spec("uniform", "uniform", 1.0, 0.0, "baseline", "screen-uniform")
    uniform_metrics = _run_spec(problem, device, reference, directory / uniform.name, uniform, force, save_figures=False)
    geometric: dict[float, dict[str, object]] = {}
    for power in GEOMETRIC_POWERS:
        spec = _screen_spec(f"geometric_p{_power_token(power)}", "geometric", power, 0.0, "baseline", f"screen-geometric-p{power:g}")
        geometric[power] = _run_spec(problem, device, reference, directory / spec.name, spec, force, save_figures=False)
    power_choice, power_table = choose_candidate(
        [_choice_row(f"p{power:g}", geometric[power]) for power in GEOMETRIC_POWERS],
        _score_dict(uniform_metrics),
    )
    power = next(value for value in GEOMETRIC_POWERS if f"p{value:g}" == str(power_choice["name"]))
    mixed_spec = _screen_spec(f"mixed_p{_power_token(power)}", "mixed", power, 0.0, "baseline", "screen-mixed")
    mixed_metrics = _run_spec(problem, device, reference, directory / mixed_spec.name, mixed_spec, force, save_figures=False)
    sampling_rows = [
        _choice_row("uniform", uniform_metrics),
        _choice_row("geometric", geometric[power]),
        _choice_row("mixed", mixed_metrics),
    ]
    sampling_choice, sampling_table = choose_candidate(sampling_rows, _score_dict(uniform_metrics))
    sampling_kind = str(sampling_choice["name"])
    flux_metrics = []
    for weight in FLUX_WEIGHTS:
        spec = _screen_spec(
            f"flux_{sampling_kind}_p{_power_token(power)}_w{_power_token(weight)}",
            sampling_kind,
            power,
            weight,
            "baseline",
            f"screen-flux-{weight:g}",
        )
        flux_metrics.append(_run_spec(problem, device, reference, directory / spec.name, spec, force, save_figures=False))
    reference_metrics = {"uniform": uniform_metrics, "geometric": geometric[power], "mixed": mixed_metrics}[sampling_kind]
    flux_choice, flux_table = choose_candidate(
        [_choice_row(f"{weight:g}", metrics) for weight, metrics in zip(FLUX_WEIGHTS, flux_metrics, strict=True)],
        _score_dict(reference_metrics),
    )
    zero_score = composite_against_itself(_score_dict(reference_metrics))
    selection = {
        "geometric_power": power,
        "geometric_table": power_table,
        "sampling_kind": sampling_kind,
        "sampling_table": sampling_table,
        "lambda_initial_flux": next(value for value in FLUX_WEIGHTS if f"{value:g}" == str(flux_choice["name"])),
        "flux_table": flux_table,
        "flux_used_fallback_without_gates": bool(flux_choice["used_fallback_without_gates"]),
        "sampling_used_fallback_without_gates": bool(sampling_choice["used_fallback_without_gates"]),
        "power_used_fallback_without_gates": bool(power_choice["used_fallback_without_gates"]),
        "short_run_prefers_zero_flux_weight": float(flux_choice["score"]) >= zero_score,
        "screen_adam_epochs": SCREEN_ADAM_EPOCHS,
        "screen_lbfgs_steps": SCREEN_LBFGS_STEPS,
        "uniform_fraction": 0.5,
        "early_time_fraction": 0.5,
    }
    (directory / "selection.json").write_text(json.dumps(_json_ready(selection), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"отбор: p={power:g}, sampling={sampling_kind}, lambda_initial_flux={selection['lambda_initial_flux']}",
        flush=True,
    )


def _run_full(problem: TwoLayerTransient, device: torch.device, reference, output_dir: Path, selection: dict[str, object], force: bool) -> None:
    power = float(selection["geometric_power"])
    kind = str(selection["sampling_kind"])
    flux_weight = float(selection["lambda_initial_flux"])
    specs = (
        RunSpec("uniform", "full", "E4.1-A", "uniform", 1.0, 0.0, "baseline", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("geometric", "full", "E4.1-B", "geometric", power, 0.0, "baseline", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("mixed", "full", "E4.1-C", "mixed", power, 0.0, "baseline", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("initial_flux", "full", "E4.1-D", kind, power, flux_weight, "baseline", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("equal_weights", "full", "E4.1-E", kind, power, flux_weight, "equal", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("flux_priority", "full", "E4.1-F", kind, power, flux_weight, "flux_priority", ADAM_EPOCHS, LBFGS_STEPS),
        RunSpec("physics_priority", "full", "E4.1-G", kind, power, flux_weight, "physics_priority", ADAM_EPOCHS, LBFGS_STEPS),
    )
    for spec in specs:
        _run_spec(problem, device, reference, output_dir / spec.name, spec, force, save_figures=True)


def _screen_spec(name: str, kind: str, power: float, flux_weight: float, weight_mode: str, experiment_id: str) -> RunSpec:
    return RunSpec(
        name=name,
        phase="screen",
        experiment_id=experiment_id,
        sampling_kind=kind,
        power=power,
        lambda_initial_flux=flux_weight,
        weight_mode=weight_mode,
        adam_epochs=SCREEN_ADAM_EPOCHS,
        lbfgs_steps=SCREEN_LBFGS_STEPS,
    )


def _run_spec(
    problem: TwoLayerTransient,
    device: torch.device,
    reference,
    directory: Path,
    spec: RunSpec,
    force: bool,
    save_figures: bool,
) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.json"
    if metrics_path.is_file() and not force:
        print(f"пропуск, уже есть {spec.name}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    print(f"старт {spec.phase} {spec.name}", flush=True)
    _synchronize(device)
    set_seed(SEED)
    model_1, model_2 = _build_models(problem, device)
    batch = sample_transient_two_layer(
        problem,
        N_INTERIOR,
        N_BOUNDARY,
        N_INITIAL,
        N_INTERFACE,
        SEED,
        device,
        time_sampling=spec.sampling(),
    )
    fractions = {
        "interior_1": early_fractions(batch.t_interior_1, problem.t_min),
        "interior_2": early_fractions(batch.t_interior_2, problem.t_min),
        "interface": early_fractions(batch.t_interface, problem.t_min),
        "boundary_left": early_fractions(batch.t_left, problem.t_min),
    }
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
        weights=spec.weights(),
        lambda_initial_flux=spec.lambda_initial_flux,
        log_gradient_norms=True,
    )
    _synchronize(device)
    train_seconds = time.perf_counter() - started
    headline, dense = _evaluate_pair(model_1, model_2, problem, reference, device)
    score = _score_inputs(headline.metrics, headline, dense, problem)
    final_weighted = {
        name: float(trained.weights_used.get(name, 0.0)) * float(value) for name, value in trained.final_losses.items()
    }
    report = {
        "experiment_id": spec.experiment_id,
        "name": spec.name,
        "phase": spec.phase,
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "train_seconds": train_seconds,
        "config": spec.as_dict(),
        "collocation_fractions": fractions,
        "weights_used": trained.weights_used,
        "weight_report": trained.weight_report.as_dict(),
        "opening_losses": trained.opening_losses,
        "final_losses": trained.final_losses,
        "final_weighted": final_weighted,
        "best_stage": trained.best_stage,
        "best_index": trained.best_index,
        "score_inputs": score,
        "time_ranges": time_range_table(dense, problem),
        "traces": traces_at_times(dense, EARLY_TIMES, problem.conductivity_1, problem.conductivity_2),
        "headline": headline.metrics,
    }
    if save_figures:
        save_transient_figures(directory, headline, trained.history, problem)
    _save_dense_products(directory, dense, problem, headline)
    np.savez_compressed(directory / "history.npz", **history_arrays(trained.history))
    np.savez_compressed(
        directory / "collocation_times.npz",
        t_interior_1=batch.t_interior_1.detach().cpu().numpy(),
        t_interior_2=batch.t_interior_2.detach().cpu().numpy(),
        t_interface=batch.t_interface.detach().cpu().numpy(),
    )
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "weights": trained.weights_used,
            "seed": SEED,
            "best_stage": trained.best_stage,
            "best_index": trained.best_index,
            "experiment_id": spec.experiment_id,
        },
        directory / "checkpoint.pt",
    )
    (directory / "config.json").write_text(json.dumps(_json_ready(spec.as_dict()), indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path.write_text(json.dumps(_json_ready(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"готово {spec.name}: relative L2 {score['relative_l2']:.3e}, "
        f"начальный поток {score['initial_flux_error']:.3e}, {train_seconds:.1f} с",
        flush=True,
    )
    del model_1, model_2, trained, headline, dense, batch
    torch.cuda.empty_cache()
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _evaluate_pair(model_1, model_2, problem: TwoLayerTransient, reference, device: torch.device):
    snapshot_times = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS, dtype=np.float64)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, snapshot_times)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, snapshot_times, device)
    dense_index = diagnostic_time_indices(reference.t)
    dense = evaluate_transient(
        model_1,
        model_2,
        problem,
        reference,
        dense_index,
        np.asarray(EARLY_TIMES, dtype=np.float64),
        device,
    )
    return headline, dense


def _score_inputs(headline_metrics: dict[str, object], headline, dense, problem: TwoLayerTransient) -> dict[str, float]:
    if abs(float(dense.t[0])) > 1e-8:
        raise RuntimeError("diagnostic grid must include t = 0")
    early = window_metrics(dense, problem, TimeWindow(0.0, 0.01, True))
    late = window_metrics(headline, problem, TimeWindow(0.02, float(headline.t[-1]), True))
    field = headline_metrics["field"]
    assert isinstance(field, dict)
    initial_time = headline_metrics["initial_time"]
    assert isinstance(initial_time, dict)
    q1 = float(dense.interface_flux_1[0])
    q2 = float(dense.interface_flux_2[0])
    return {
        "relative_l2": float(field["relative_l2"]),
        "relative_l2_uncentered": float(field["relative_l2_uncentered"]),
        "mae": float(field["mae"]),
        "rmse": float(field["rmse"]),
        "max_abs": float(field["max_abs"]),
        "initial_mae": float(headline_metrics["initial_condition_mae"]),
        "initial_rmse": float(initial_time["rmse"]),
        "initial_max": float(headline_metrics["initial_condition_max"]),
        "initial_flux_error": max(abs(q1), abs(q2)),
        "flux_1_at_0": q1,
        "flux_2_at_0": q2,
        "flux_fd_at_0": float(dense.interface_flux_reference[0]),
        "flux_mismatch_max": float(headline_metrics["flux_mismatch_max"]),
        "flux_mismatch_rmse": float(headline_metrics["flux_mismatch_rmse"]),
        "flux_mismatch_over_scale": float(headline_metrics["flux_mismatch_over_scale"]),
        "temperature_jump_max": float(headline_metrics["temperature_jump_max"]),
        "temperature_jump_rmse": float(headline_metrics["temperature_jump_rmse"]),
        "residual_1_rmse": float(headline_metrics["residual_1_rmse"]),
        "residual_2_rmse": float(headline_metrics["residual_2_rmse"]),
        "residual_1_max": float(headline_metrics["residual_1_max"]),
        "residual_2_max": float(headline_metrics["residual_2_max"]),
        "mean_residual_rmse": 0.5
        * (float(headline_metrics["residual_1_rmse"]) + float(headline_metrics["residual_2_rmse"])),
        "early_flux_rmse": float(early["flux_rmse_vs_fd"]),
        "early_relative_l2": float(early["relative_l2"]),
        "late_relative_l2": float(late["relative_l2"]),
        "boundary_left_mae": float(headline_metrics["boundary_left_mae"]),
        "boundary_right_mae": float(headline_metrics["boundary_right_mae"]),
        "boundary_left_max": float(headline_metrics["boundary_left_max"]),
        "boundary_right_max": float(headline_metrics["boundary_right_max"]),
    }


def _save_dense_products(directory: Path, dense, problem: TwoLayerTransient, headline) -> None:
    curves = curves_along_time(dense)
    np.savez_compressed(directory / "diagnostics.npz", **curves)
    error = np.abs(dense.pinn - dense.reference)
    save_early_error_map(directory / "early_error_map.png", dense.x, dense.t, error, problem.interface)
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


def _load_checkpoint(path: Path, model_1, model_2, device: torch.device) -> None:
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        state = torch.load(path, map_location=device, weights_only=False)
    model_1.load_state_dict(state["model_layer_1"])
    model_2.load_state_dict(state["model_layer_2"])
    model_1.to(device)
    model_2.to(device)


def _history_from_npz(path: Path) -> TransientHistory:
    data = np.load(path, allow_pickle=True)
    return TransientHistory(
        total=data["total"].astype(float).tolist(),
        physics_1=data["physics_1"].astype(float).tolist(),
        physics_2=data["physics_2"].astype(float).tolist(),
        boundary=data["boundary"].astype(float).tolist(),
        initial=data["initial"].astype(float).tolist(),
        interface_temperature=data["interface_temperature"].astype(float).tolist(),
        interface_flux=data["interface_flux"].astype(float).tolist(),
        stage=data["stage"].astype(str).tolist(),
    )


def _choice_row(name: str, metrics: dict[str, object]) -> dict[str, object]:
    row: dict[str, object] = {"name": name}
    row.update(_score_dict(metrics))
    return row


def _score_dict(metrics: dict[str, object]) -> dict[str, float]:
    score = metrics["score_inputs"]
    if not isinstance(score, dict):
        raise RuntimeError("metrics do not contain score_inputs")
    return {str(key): float(value) for key, value in score.items()}


def composite_against_itself(reference: dict[str, float]) -> float:
    from thermal_protection.experiments.exp4_1_selection import composite_score

    return composite_score(reference, reference)


def _load_selection(directory: Path) -> dict[str, object]:
    path = directory / "selection.json"
    if not path.is_file():
        raise RuntimeError(f"screen selection is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("selection.json is not an object")
    return payload


def _power_token(power: float) -> str:
    return f"{power:.1f}".replace(".", "_")


if __name__ == "__main__":
    main()
