"""Эксперимент 4.9: где strong-form невязка E4.8 стала хуже и устойчив ли выигрыш.

Физика, архитектура и веса потерь не меняются. A и опубликованный E4.8
только загружаются. Новый прогон — тот же E4.8 с seed 1 и новой выборкой
того же размера.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation, sample_transient_two_layer
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import collect_metrics
from thermal_protection.evaluation.residual_localization import (
    RATIO_FLOOR,
    channel_output_gradients,
    compare_cells,
    history_gradient_report,
    interface_coupling,
    interface_refined_axes,
    layer_balance_rows,
    parameter_gradient_norms,
    plot_axes,
    residual_field,
    scan_models,
    uniform_cell_centers,
    uniform_times,
)
from thermal_protection.evaluation.time_parameterization import extend_score
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_initial_layer import FULL_LOG_EVERY
from thermal_protection.experiments.exp4_3_hard_initial import DENSE_SNAPSHOTS
from thermal_protection.experiments.exp4_8_multichannel_time import RELOAD_TOLERANCE
from thermal_protection.experiments.exp4_9_report import write_report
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
    SNAPSHOT_FRACTIONS,
)
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.models.hard_initial import build_hard_pair
from thermal_protection.models.multichannel_time import build_multichannel_pair
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import TwoLayerFiniteDifferenceResult, harmonic_face_conductivity
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import history_arrays, train_transient_two_layer
from thermal_protection.visualization.residual_localization import (
    save_cell_heatmap,
    save_difference_and_ratio,
    save_energy_bars,
    save_gradient_history,
    save_grid_convergence,
    save_interface_flux,
    save_marginal_bars,
    save_residual_maps,
    save_seed_bars,
)

EXTRA_TOLERANCE = {
    "late_relative_l2": 5e-5,
    "temperature_jump_max": 1e-4,
    "flux_mismatch_over_scale": 1e-4,
    "early_relative_l2": 5e-5,
    "flux_rmse_0_001": 1e-3,
    "flux_mismatch_rmse": 1e-4,
}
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
WEIGHT_KEYS = ("physics_1", "physics_2", "boundary", "interface_temperature", "interface_flux")


def main() -> None:
    arguments = _parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_9_residual_localization"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)
    if arguments.phase in {"all", "reproduce"}:
        _reproduce(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "diagnose"}:
        _require(output_dir / "reproduction.json")
        _diagnose(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "seed"}:
        _require(output_dir / "reproduction.json")
        _train_seed(problem, device, output_dir, arguments.force)
    if arguments.phase in {"all", "report"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.9")
    parser.add_argument("--phase", default="all", choices=("all", "reproduce", "diagnose", "seed", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _reproduce(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    target = output_dir / "reproduction.json"
    if target.is_file() and not force:
        print("checkpoint уже проверены", flush=True)
        return
    reference = _load_reference(problem)
    weights = _published_weights()
    rows = {}
    for name, kind, checkpoint, published in (
        ("e4_3_b", "hard", _e43_checkpoint(), _published_score("e4_3_b")),
        ("e4_8", "multichannel", _e48_checkpoint(), _published_score("e4_8")),
    ):
        print(f"оценка {name}", flush=True)
        model_1, model_2 = _load_models(kind, problem, device, checkpoint)
        score = _score_pair(model_1, model_2, problem, reference, device)
        gaps = {key: abs(float(score[key]) - float(published[key])) for key in _tolerances()}
        mismatches = {key: gaps[key] for key, tolerance in _tolerances().items() if gaps[key] > tolerance}
        rows[name] = {
            "checkpoint": str(checkpoint),
            "score": score,
            "published": {key: float(published[key]) for key in _tolerances()},
            "gaps": gaps,
            "mismatches": mismatches,
            "weights": weights,
        }
        del model_1, model_2
        if mismatches:
            payload = {"accepted": False, "models": rows}
            _write_json(target, payload)
            raise RuntimeError(f"повторная оценка {name} разошлась с опубликованной: {mismatches}")
        print(name + ": " + ", ".join(f"{key} Δ={gaps[key]:.3e}" for key in gaps), flush=True)
    _write_json(target, {"accepted": True, "device": device.type, "torch": torch.__version__, "models": rows})


def _diagnose(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    grids_path = output_dir / "grids.json"
    if grids_path.is_file() and (output_dir / "energy.json").is_file() and (output_dir / "gradients.json").is_file() and not force:
        print("диагностика уже сохранена", flush=True)
        return
    reference = _load_reference(problem)
    models = {
        "E4.3 B": _load_models("hard", problem, device, _e43_checkpoint()),
        "E4.8": _load_models("multichannel", problem, device, _e48_checkpoint()),
    }
    scans = _grid_scans(problem, device, models)
    _write_json(grids_path, {"grids": scans, "ratio_floor": RATIO_FLOOR})
    _write_maps_and_localization(problem, device, models, scans, output_dir)
    energy = {
        name: layer_balance_rows(pair[0], pair[1], problem, device, order=8)
        for name, pair in models.items()
    }
    _write_json(output_dir / "energy.json", {"quadrature_order": 8, "models": energy, "flux_convention": "q = k dT/dx, без смены знака на стыке"})
    interface = _interface_bundle(problem, device, models, reference)
    _write_json(output_dir / "interface.json", interface["summary"])
    np.savez_compressed(output_dir / "interface_series.npz", **interface["arrays"])
    gradients = _gradient_bundle(problem, device, models["E4.8"], output_dir)
    _write_json(output_dir / "gradients.json", gradients["summary"])
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _diagnose_figures(problem, scans, energy, interface, gradients, figures)
    for pair in models.values():
        del pair


def _train_seed(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    directory = output_dir / "seed1"
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.json"
    if metrics_path.is_file() and not force:
        print("seed 1 уже обучен", flush=True)
        _write_seed_comparison(output_dir)
        return
    weights = _published_weights()
    initial = torch.load(_e48_initial_state(), map_location=device, weights_only=False)
    set_seed(1)
    model_1, model_2 = build_multichannel_pair(
        problem,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    model_1.load_state_dict(initial["model_layer_1"])
    model_2.load_state_dict(initial["model_layer_2"])
    weight_gap = _state_gap(model_1.state_dict(), initial["model_layer_1"]) + _state_gap(model_2.state_dict(), initial["model_layer_2"])
    if weight_gap > 0.0:
        raise RuntimeError(f"стартовые веса seed 1 не совпали с переносом E4.8: {weight_gap}")
    batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, 1, device)
    _assert_new_sample(batch, output_dir)
    _save_batch(batch, directory / "collocation.pt")
    print("старт seed 1, Adam 6000, LBFGS 40", flush=True)
    started = time.perf_counter()
    trained = train_transient_two_layer(
        model_1,
        model_2,
        batch,
        problem,
        adam_epochs=ADAM_EPOCHS,
        adam_lr=ADAM_LR,
        lbfgs_steps=LBFGS_STEPS,
        log_every=FULL_LOG_EVERY,
        weights=weights,
        include_initial=False,
        log_gradient_norms=True,
        record_optimizer=True,
    )
    train_seconds = time.perf_counter() - started
    model_1.load_state_dict(trained.best_state[0])
    model_2.load_state_dict(trained.best_state[1])
    reference = _load_reference(problem)
    score = _score_pair(model_1, model_2, problem, reference, device)
    x = uniform_cell_centers(800, problem.x_left, problem.x_right)
    t = uniform_times(4001, problem.t_min, problem.t_final)
    full_grid = scan_models(model_1, model_2, problem, x, t, device)
    energy = layer_balance_rows(model_1, model_2, problem, device, order=8)
    coupling = interface_coupling(model_1, model_2, problem, uniform_times(8001, problem.t_min, problem.t_final), device)
    payload = {
        "seed": 1,
        "train_seconds": train_seconds,
        "initial_weight_gap": weight_gap,
        "initial_state": str(_e48_initial_state()),
        "sampling": "sample_transient_two_layer, uniform time, seed 1, те же размеры, что у seed 0",
        "weights": weights,
        "best_stage": trained.best_stage,
        "best_index": trained.best_index,
        "score": score,
        "grid_800x4001": _grid_brief(full_grid),
        "energy": energy,
        "interface_uniform_8001": coupling["summary"],
        "optimizer": _optimizer_brief(trained.history),
        "final_losses": trained.final_losses,
    }
    _write_json(metrics_path, payload)
    np.savez_compressed(directory / "history.npz", **history_arrays(trained.history))
    torch.save(
        {
            "model_layer_1": model_1.state_dict(),
            "model_layer_2": model_2.state_dict(),
            "seed": 1,
            "best_stage": trained.best_stage,
            "best_index": trained.best_index,
        },
        directory / "checkpoint.pt",
    )
    _write_seed_comparison(output_dir)
    print(
        f"seed 1: L2 {score['relative_l2']:.3e}, поток [0, 0.01] {score['flux_rmse_0_01']:.3e}, "
        f"невязка {score['mean_residual_rmse']:.3e}, {train_seconds:.1f} с",
        flush=True,
    )


def _grid_scans(problem: TwoLayerTransient, device: torch.device, models: dict[str, tuple]) -> dict[str, dict[str, object]]:
    axes = {
        "800x4001": (uniform_cell_centers(800, problem.x_left, problem.x_right), uniform_times(4001, problem.t_min, problem.t_final)),
        "1600x8001": (uniform_cell_centers(1600, problem.x_left, problem.x_right), uniform_times(8001, problem.t_min, problem.t_final)),
        "interface_refined": interface_refined_axes(problem),
    }
    scans: dict[str, dict[str, object]] = {}
    for grid_name, (x_axis, time_axis) in axes.items():
        scans[grid_name] = {"n_x": int(x_axis.size), "n_t": int(time_axis.size), "models": {}}
        print(f"сетка {grid_name}: {x_axis.size} x {time_axis.size}", flush=True)
        for model_name, (model_1, model_2) in models.items():
            started = time.perf_counter()
            summary = scan_models(model_1, model_2, problem, x_axis, time_axis, device)
            summary["seconds"] = time.perf_counter() - started
            scans[grid_name]["models"][model_name] = summary
            print(
                f"  {model_name}: strong-form {summary['strong_form_rmse']:.6e}, "
                f"max {summary['max_abs']:.6e}, {summary['seconds']:.1f} с",
                flush=True,
            )
    return scans


def _write_maps_and_localization(
    problem: TwoLayerTransient,
    device: torch.device,
    models: dict[str, tuple],
    scans: dict[str, dict[str, object]],
    output_dir: Path,
) -> None:
    x_axis, time_axis = plot_axes(problem)
    fields = {}
    stored = {"x": x_axis, "t": time_axis}
    for name, (model_1, model_2) in models.items():
        _x, residual_1, residual_2 = residual_field(model_1, model_2, problem, x_axis, time_axis, device)
        fields[name] = (residual_1, residual_2)
        stored[f"{_slug(name)}_layer_1"] = residual_1
        stored[f"{_slug(name)}_layer_2"] = residual_2
    np.savez_compressed(output_dir / "residual_maps.npz", **stored)
    base = fields["E4.3 B"]
    candidate = fields["E4.8"]
    ratio_1 = np.abs(candidate[0]) / np.maximum(np.abs(base[0]), RATIO_FLOOR)
    ratio_2 = np.abs(candidate[1]) / np.maximum(np.abs(base[1]), RATIO_FLOOR)
    protected = float(
        (
            np.mean(np.abs(base[0]) < RATIO_FLOOR) * residual_count(base[0])
            + np.mean(np.abs(base[1]) < RATIO_FLOOR) * residual_count(base[1])
        )
        / (residual_count(base[0]) + residual_count(base[1]))
    )
    localization = {}
    for grid_name, payload in scans.items():
        localization[grid_name] = compare_cells(
            payload["models"]["E4.3 B"]["cells"],
            payload["models"]["E4.8"]["cells"],
        )
    _write_json(
        output_dir / "localization.json",
        {
            "ratio_floor": RATIO_FLOOR,
            "map_fraction_below_floor": protected,
            "map_ratio_median_layer_1": float(np.median(ratio_1)),
            "map_ratio_median_layer_2": float(np.median(ratio_2)),
            "grids": localization,
        },
    )
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_residual_maps(x_axis, time_axis, problem.interface, fields, figures / "residual_maps.png")
    save_difference_and_ratio(
        x_axis,
        time_axis,
        problem.interface,
        base,
        candidate,
        figures / "difference_ratio_maps.png",
        RATIO_FLOOR,
    )
    primary = scans["interface_refined"]["models"]
    save_cell_heatmap(primary["E4.3 B"]["cells"], figures / "cell_rmse_e43.png", "rmse", "RMSE невязки E4.3 B")
    save_cell_heatmap(primary["E4.8"]["cells"], figures / "cell_rmse_e48.png", "rmse", "RMSE невязки E4.8")
    save_cell_heatmap(localization["interface_refined"], figures / "cell_ratio.png", "ratio", "RMSE E4.8 / RMSE E4.3 B")


def _interface_bundle(problem, device, models, reference) -> dict[str, object]:
    summary: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {
        "fd_t": np.asarray(reference.t, dtype=np.float64),
        "fd_flux": np.asarray(reference.interface_flux, dtype=np.float64),
    }
    series = {}
    for time_name, time_axis in (
        ("uniform_8001", uniform_times(8001, problem.t_min, problem.t_final)),
        ("early_refined", interface_refined_axes(problem)[1]),
    ):
        summary[time_name] = {}
        for model_name, (model_1, model_2) in models.items():
            result = interface_coupling(model_1, model_2, problem, time_axis, device)
            summary[time_name][model_name] = result["summary"]
            if time_name == "uniform_8001":
                series[model_name] = result["series"]
                slug = _slug(model_name)
                for key, value in result["series"].items():
                    arrays[f"{slug}_{key}"] = np.asarray(value)
    return {"summary": summary, "arrays": arrays, "series": series}


def _gradient_bundle(problem, device, models: tuple, output_dir: Path) -> dict[str, object]:
    model_1, model_2 = models
    history_path = _e48_dir() / "full" / "multichannel" / "history.npz"
    history = np.load(history_path, allow_pickle=True)
    arrays = {key: np.asarray(history[key]) for key in history.files}
    logged = history_gradient_report(arrays)
    batch = _load_batch(_e48_dir() / "collocation.pt", device)
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    loss = components.weighted(_published_weights())
    parameter_norms = parameter_gradient_norms(model_1, model_2, loss)
    channels = {
        "layer_1": channel_output_gradients(model_1, problem.x_left, problem.interface, problem, device),
        "layer_2": channel_output_gradients(model_2, problem.interface, problem.x_right, problem, device),
    }
    return {
        "summary": {
            "source_history": str(history_path),
            "logged": logged,
            "checkpoint_parameter_gradients": parameter_norms,
            "checkpoint_loss": float(loss.detach()),
            "channels": channels,
            "new_optimization": False,
        },
        "history": arrays,
    }


def _diagnose_figures(problem, scans, energy, interface, gradients, figures: Path) -> None:
    refined = scans["interface_refined"]["models"]
    save_marginal_bars(
        {name: payload["time_bins"] for name, payload in refined.items()},
        "rmse",
        figures / "residual_time_windows.png",
        "RMSE невязки",
    )
    save_marginal_bars(
        {name: payload["distance_bins"] for name, payload in refined.items()},
        "rmse",
        figures / "residual_distance.png",
        "RMSE невязки",
    )
    save_grid_convergence(
        {
            name: [
                {"grid": grid_name, "strong_form_rmse": float(scans[grid_name]["models"][name]["strong_form_rmse"])}
                for grid_name in scans
            ]
            for name in ("E4.3 B", "E4.8")
        },
        figures / "grid_convergence.png",
    )
    save_energy_bars(energy, figures / "energy_balance.png")
    save_interface_flux(
        interface["series"],
        np.asarray(interface["arrays"]["fd_t"]),
        np.asarray(interface["arrays"]["fd_flux"]),
        figures / "interface_flux.png",
    )
    save_gradient_history(gradients["history"], figures / "gradients_loss.png")
    del problem


def _write_seed_comparison(output_dir: Path) -> None:
    reproduction = json.loads((output_dir / "reproduction.json").read_text(encoding="utf-8"))
    seed_1 = json.loads((output_dir / "seed1" / "metrics.json").read_text(encoding="utf-8"))
    e43 = reproduction["models"]["e4_3_b"]["score"]
    e48 = reproduction["models"]["e4_8"]["score"]
    seed = seed_1["score"]
    rows = {"E4.3 B": e43, "E4.8 seed 0": e48, "E4.8 seed 1": seed}
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_seed_bars(rows, figures / "seed_comparison.png")
    _write_json(
        output_dir / "seed_comparison.json",
        {
            "scores": rows,
            "seed1_grid_800x4001": seed_1["grid_800x4001"],
            "seed1_energy_full_interval": _full_interval(seed_1["energy"]),
            "seed1_interface": seed_1["interface_uniform_8001"],
            "initial_weight_gap": seed_1["initial_weight_gap"],
        },
    )


def _score_pair(model_1, model_2, problem, reference, device) -> dict[str, float]:
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    metrics = collect_metrics(headline, dense, problem)
    score = extend_score(metrics["score_inputs"], dense, problem)
    return {key: float(score[key]) for key in score}


def _load_models(kind: str, problem: TwoLayerTransient, device: torch.device, checkpoint: Path):
    if kind == "hard":
        model_1, model_2 = build_hard_pair(problem, hidden_dim=HIDDEN_DIM, num_hidden_layers=NUM_HIDDEN_LAYERS, device=device)
    elif kind == "multichannel":
        model_1, model_2 = build_multichannel_pair(problem, hidden_dim=HIDDEN_DIM, num_hidden_layers=NUM_HIDDEN_LAYERS, device=device)
    else:
        raise ValueError(kind)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model_1.load_state_dict(state["model_layer_1"])
    model_2.load_state_dict(state["model_layer_2"])
    model_1.eval()
    model_2.eval()
    return model_1, model_2


def _load_reference(problem: TwoLayerTransient) -> TwoLayerFiniteDifferenceResult:
    path = Path(__file__).resolve().parents[1] / "outputs" / "exp4_two_layer_transient" / "fd_reference.npz"
    data = np.load(path)
    x = np.asarray(data["x"], dtype=np.float64)
    t = np.asarray(data["t"], dtype=np.float64)
    if x.shape != (800,) or t.shape != (4001,):
        raise RuntimeError(f"FD reference shape is {x.shape} x {t.shape}, expected 800 x 4001")
    if abs(float(x[0]) - 0.5 / 800) > 1e-12 or abs(float(t[-1]) - problem.t_final) > 1e-12:
        raise RuntimeError("FD reference coordinates do not match the published grid")
    n_left = int(np.sum(x < problem.interface))
    dx = float(x[1] - x[0])
    conductivity = harmonic_face_conductivity(problem.conductivity_1, problem.conductivity_2, 0.5 * dx, 0.5 * dx)
    return TwoLayerFiniteDifferenceResult(
        x=x,
        t=t,
        temperature=np.asarray(data["temperature"], dtype=np.float64),
        interface_flux=np.asarray(data["interface_flux"], dtype=np.float64),
        interface_temperature=np.asarray(data["interface_temperature"], dtype=np.float64),
        interface_temperature_gap=np.zeros(t.shape, dtype=np.float64),
        left_boundary_flux=np.zeros(t.shape, dtype=np.float64),
        right_boundary_flux=np.zeros(t.shape, dtype=np.float64),
        energy=np.asarray(data["energy"], dtype=np.float64),
        energy_from_flux=np.asarray(data["energy_from_flux"], dtype=np.float64),
        energy_balance_error=np.asarray(data["energy_balance_error"], dtype=np.float64),
        dx=dx,
        dt=float(t[1] - t[0]),
        n_left=n_left,
        interface_conductivity=float(conductivity),
        left_values=np.zeros(t.shape, dtype=np.float64),
        right_values=np.zeros(t.shape, dtype=np.float64),
    )


def _published_score(name: str) -> dict[str, float]:
    if name == "e4_3_b":
        path = _e48_dir() / "baseline" / "e4_3_b" / "metrics.json"
    else:
        path = _e48_dir() / "full" / "multichannel" / "metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["score_inputs"]


def _published_weights() -> dict[str, float]:
    path = _e43_dir() / "metrics.json"
    stored = json.loads(path.read_text(encoding="utf-8"))["weights"]
    return {key: float(stored[key]) for key in WEIGHT_KEYS}


def _tolerances() -> dict[str, float]:
    return {**RELOAD_TOLERANCE, **EXTRA_TOLERANCE}


def _assert_new_sample(batch: TransientTwoLayerCollocation, output_dir: Path) -> None:
    previous = torch.load(_e48_dir() / "collocation.pt", map_location="cpu", weights_only=False)
    for name in BATCH_FIELDS:
        current = getattr(batch, name).detach().cpu()
        if tuple(current.shape) != tuple(previous[name].shape):
            raise RuntimeError(f"размер выборки {name} изменился")
    if torch.equal(batch.x_interior_1.detach().cpu(), previous["x_interior_1"]):
        raise RuntimeError("seed 1 повторил порядок внутренних точек seed 0")
    _write_json(
        output_dir / "seed1" / "collocation.json",
        {
            "seed": 1,
            "counts": {name: int(getattr(batch, name).shape[0]) for name in BATCH_FIELDS},
            "interior_1_sum": float((batch.x_interior_1 + batch.t_interior_1).detach().sum()),
            "seed0_interior_1_sum": float((previous["x_interior_1"] + previous["t_interior_1"]).sum()),
            "same_interior_order": False,
        },
    )


def _load_batch(path: Path, device: torch.device) -> TransientTwoLayerCollocation:
    data = torch.load(path, map_location="cpu", weights_only=False)
    values = {}
    for name in BATCH_FIELDS:
        tensor = data[name].detach().to(device)
        if name in GRAD_FIELDS:
            tensor = tensor.requires_grad_(True)
        values[name] = tensor
    return TransientTwoLayerCollocation(**values)


def _save_batch(batch: TransientTwoLayerCollocation, path: Path) -> None:
    torch.save({name: getattr(batch, name).detach().cpu() for name in BATCH_FIELDS}, path)


def _state_gap(left: dict, right: dict) -> float:
    total = 0.0
    for key, value in left.items():
        if not torch.is_tensor(value) or not value.dtype.is_floating_point:
            continue
        other = right[key].detach().to(device=value.device, dtype=value.dtype)
        total = max(total, float((value.detach() - other).abs().max()))
    return total


def _optimizer_brief(history) -> dict[str, float]:
    norms = np.asarray(history.parameter_grad_norm, dtype=np.float64)
    return {
        "max_grad_norm": float(np.max(norms)),
        "median_grad_norm": float(np.median(norms)),
        "fraction_above_clip": float(np.mean(norms > 1.0)),
    }


def _grid_brief(summary: dict[str, object]) -> dict[str, float]:
    keys = ("strong_form_rmse", "pooled_rmse", "mae", "max_abs", "p95", "p99")
    brief = {key: float(summary[key]) for key in keys}
    brief["excluding_t0"] = float(summary["excluding_t0"]["strong_form_rmse"])
    brief["layer_1_rmse"] = float(summary["layer_1"]["rmse"])
    brief["layer_2_rmse"] = float(summary["layer_2"]["rmse"])
    return brief


def _full_interval(rows: list[dict[str, float]]) -> dict[str, float]:
    for row in rows:
        if abs(row["t_a"]) < 1e-12 and abs(row["t_b"] - 0.1) < 1e-12:
            return row
    raise RuntimeError("energy rows have no full interval")


def residual_count(values: np.ndarray) -> int:
    return int(np.asarray(values).size)


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace(".", "")


def _e43_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_3_hard_initial_condition" / "hard_initial" / "hard_linear"


def _e43_checkpoint() -> Path:
    return _e43_dir() / "checkpoint.pt"


def _e48_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_8_multichannel_time"


def _e48_checkpoint() -> Path:
    return _e48_dir() / "full" / "multichannel" / "checkpoint.pt"


def _e48_initial_state() -> Path:
    return _e48_dir() / "initial" / "state.pt"


def _require(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError(f"нет файла {path}")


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
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    main()
