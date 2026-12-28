"""Эксперимент 4.6: weak-form на гладком решении без скачка k.

Четыре постановки обучаются полным бюджетом на одной архитектуре и одном
seed. Эталон — аналитическое поле, а не конечная разность. Порядок
квадратуры выбирается до обучения по остатку этого поля.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.control_volumes import VOLUMES_PER_DX, sample_training_volumes, volumes_cross_interface
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.conservative import evaluate_conservation
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import collect_metrics, flux_profiles, initial_probe
from thermal_protection.evaluation.local_residual import compact_diagnostics, diagnose_residual_fields, exact_corner_residual
from thermal_protection.evaluation.smooth_control import (
    analytical_reference,
    flux_field_metrics,
    quadrature_study,
    smooth_problem,
    temperature_by_distance,
    verify_smooth_solution,
)
from thermal_protection.evaluation.transient_two_layer import _extended_metrics, evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_3_hard_initial import DENSE_SNAPSHOTS
from thermal_protection.experiments.exp4_6_report import write_report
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
    _synchronize,
)
from thermal_protection.losses.conservative import quadrature_rule
from thermal_protection.models.hard_initial import GATE_LINEAR, build_hard_pair
from thermal_protection.training import set_seed
from thermal_protection.training.conservative import ConservativeHistory, history_arrays, train_conservative
from thermal_protection.training.transient_two_layer import TransientHistory
from thermal_protection.visualization.conservative import save_conservation_figures
from thermal_protection.visualization.hard_initial import save_run_figures
from thermal_protection.visualization.smooth_control import save_analytical_figures

FULL_LOG_EVERY = 500
COPIED_FIGURES = (
    "temperature_comparison.png",
    "temperature_3d.png",
    "absolute_error.png",
    "temperature_profiles.png",
    "residual_map.png",
    "weak_by_dx.png",
    "strong_versus_weak.png",
    "temperature_error_time.png",
    "flux_error_time.png",
    "global_energy.png",
    "energy_balance.png",
    "interface_temperature.png",
    "interface_flux.png",
    "loss_history.png",
)


@dataclass(frozen=True)
class RunSpec:
    name: str
    label: str
    family: str
    weak_fraction: float

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "family": self.family,
            "weak_fraction": self.weak_fraction,
            "strong_fraction": 0.0 if self.weak_fraction == 1.0 else 1.0 - self.weak_fraction,
            "adam_epochs": ADAM_EPOCHS,
            "lbfgs_steps": LBFGS_STEPS,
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
            "conductivity_1": 1.0,
            "conductivity_2": 1.0,
        }


def main() -> None:
    arguments = _parse_args()
    _configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = smooth_problem()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_6_weak_form_smooth_control"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"torch: {torch.__version__}", flush=True)
    if arguments.phase in {"all", "checks"}:
        _run_checks(problem, output_dir, arguments.force)
    if arguments.phase in {"all", "train"}:
        _require_checks(output_dir)
        order = _read_order(output_dir)
        reference = analytical_reference(problem)
        failed = False
        for spec in _specs():
            payload = _run_spec(spec, problem, reference, device, _run_directory(output_dir, spec), output_dir, order, arguments.force)
            failed = failed or payload.get("failure") is not None
        write_report(output_dir)
        if failed:
            raise SystemExit(1)
    elif arguments.phase in {"all", "report", "checks"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.6")
    parser.add_argument("--phase", default="all", choices=("all", "checks", "train", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _configure_runtime() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _specs() -> tuple[RunSpec, ...]:
    return (
        RunSpec("strong", "A strong", "strong", 0.0),
        RunSpec("weak", "B weak", "weak", 1.0),
        RunSpec("hybrid_25", "C 25/75", "hybrid", 0.25),
        RunSpec("hybrid_50", "C 50/50", "hybrid", 0.5),
    )


def _run_directory(output_dir: Path, spec: RunSpec) -> Path:
    if spec.family == "strong":
        return output_dir / "strong" / spec.name
    if spec.family == "weak":
        return output_dir / "weak_form" / spec.name
    return output_dir / "hybrid" / spec.name


def _run_checks(problem, output_dir: Path, force: bool) -> None:
    checks_path = output_dir / "analytical_checks.json"
    quadrature_path = output_dir / "quadrature.json"
    if checks_path.is_file() and quadrature_path.is_file() and not force:
        _require_checks(output_dir)
        print(f"аналитические проверки уже записаны, порядок {_read_order(output_dir)}", flush=True)
        return
    print("проверка аналитического решения до обучения", flush=True)
    checks = verify_smooth_solution(problem, quadrature_order=8)
    study = quadrature_study(problem)
    checks_path.write_text(json.dumps(_json_ready(checks), indent=2), encoding="utf-8")
    quadrature_path.write_text(json.dumps(_json_ready(study), indent=2), encoding="utf-8")
    _write_collocation(problem, output_dir)
    decision = study["decision"]
    assert isinstance(decision, dict)
    print(decision["reason"], flush=True)
    failures = list(checks["failures"])
    if json.loads((output_dir / "collocation.json").read_text(encoding="utf-8"))["volumes_cross_interface"]:
        failures.append("training volumes cross the interface")
    chosen = int(decision["order"])
    exact = study["exact"]
    assert isinstance(exact, dict)
    chosen_row = exact[str(chosen)]
    assert isinstance(chosen_row, dict)
    if float(chosen_row["weak_rmse"]) > 1e-4 or float(chosen_row["weak_max"]) > 1e-4:
        failures.append("chosen quadrature leaves a weak residual above 1e-4 on the exact solution")
    if failures:
        raise RuntimeError("аналитическая проверка не пройдена: " + "; ".join(str(item) for item in failures))


def _require_checks(output_dir: Path) -> None:
    checks_path = output_dir / "analytical_checks.json"
    quadrature_path = output_dir / "quadrature.json"
    if not checks_path.is_file() or not quadrature_path.is_file():
        raise RuntimeError("обучение требует analytical_checks.json и quadrature.json")
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    if checks.get("failures"):
        raise RuntimeError("аналитическая проверка не пройдена: " + "; ".join(checks["failures"]))


def _read_order(output_dir: Path) -> int:
    study = json.loads((output_dir / "quadrature.json").read_text(encoding="utf-8"))
    decision = study["decision"]
    return int(decision["order"])


def _write_collocation(problem, output_dir: Path) -> None:
    fingerprint = _fingerprint(problem, torch.device("cpu"))
    (output_dir / "collocation.json").write_text(json.dumps(_json_ready(fingerprint), indent=2), encoding="utf-8")


def _fingerprint(problem, device: torch.device) -> dict[str, object]:
    batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, SEED, device)
    volumes = sample_training_volumes(problem, per_dx=VOLUMES_PER_DX, seed=SEED, device=device)
    return {
        "seed": SEED,
        "n_interior": int(batch.x_interior_1.shape[0]),
        "n_boundary": int(batch.x_left.shape[0]),
        "n_interface": int(batch.x_interface.shape[0]),
        "n_volumes": len(volumes),
        "interior_1_checksum": float((batch.x_interior_1 + batch.t_interior_1).detach().sum()),
        "interior_2_checksum": float((batch.x_interior_2 + batch.t_interior_2).detach().sum()),
        "volume_checksum": float((volumes.x_a + volumes.x_b + volumes.t_a + volumes.t_b).detach().sum()),
        "volumes_cross_interface": volumes_cross_interface(volumes, problem.interface),
    }


def _run_spec(spec: RunSpec, problem, reference, device, directory: Path, output_dir: Path, order: int, force: bool) -> dict[str, object]:
    metrics_path = directory / "metrics.json"
    if metrics_path.is_file() and not force:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if payload.get("failure") is None and (directory / "checkpoint.pt").is_file():
            print(f"{spec.label} уже посчитан", flush=True)
            return payload
    print(f"старт {spec.label}, Adam {ADAM_EPOCHS}, LBFGS {LBFGS_STEPS}", flush=True)
    try:
        fingerprint = _fingerprint(problem, device)
        saved = json.loads((output_dir / "collocation.json").read_text(encoding="utf-8"))
        for key in ("n_volumes", "interior_1_checksum", "interior_2_checksum", "volume_checksum"):
            if not math.isclose(float(fingerprint[key]), float(saved[key]), rel_tol=0.0, abs_tol=1e-5):
                raise RuntimeError(f"collocation fingerprint {key} changed")
        set_seed(SEED)
        model_1, model_2 = build_hard_pair(
            problem,
            gate=GATE_LINEAR,
            hidden_dim=HIDDEN_DIM,
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            device=device,
        )
        batch = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, SEED, device)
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
            adam_epochs=ADAM_EPOCHS,
            adam_lr=ADAM_LR,
            lbfgs_steps=LBFGS_STEPS,
            log_every=FULL_LOG_EVERY,
        )
        _synchronize(device)
        train_seconds = time.perf_counter() - started
        model_1.load_state_dict(trained.best_state[0])
        model_2.load_state_dict(trained.best_state[1])
        payload = _evaluate(
            spec,
            model_1,
            model_2,
            problem,
            reference,
            device,
            order,
            trained,
            train_seconds,
        )
        _store(directory, payload, model_1, model_2, problem, output_dir)
        print(
            f"{spec.label}: dense L2 {payload['field_dense']['relative_l2_uncentered']:.6e}, "
            f"strong {payload['score_inputs']['mean_residual_rmse']:.6e}, "
            f"weak {payload['score_inputs']['weak_rmse']:.6e}, {train_seconds:.1f} с",
            flush=True,
        )
        del model_1, model_2, trained
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return payload
    except Exception as error:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": spec.name,
            "label": spec.label,
            "family": spec.family,
            "failure": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "spec": spec.as_dict(),
        }
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
        print(f"{spec.label} остановился: {error}", flush=True)
        print(payload["traceback"], flush=True)
        return payload


def _evaluate(spec, model_1, model_2, problem, reference, device, order: int, trained, train_seconds: float) -> dict[str, object]:
    _synchronize(device)
    started = time.perf_counter()
    headline_snapshots = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    headline_index = select_time_indices(reference.t, EVAL_STRIDE, headline_snapshots)
    dense_index = diagnostic_time_indices(reference.t, early_times=EARLY_TIMES)
    headline = evaluate_transient(model_1, model_2, problem, reference, headline_index, headline_snapshots, device)
    dense = evaluate_transient(model_1, model_2, problem, reference, dense_index, np.asarray(DENSE_SNAPSHOTS), device)
    metrics = collect_metrics(headline, dense, problem)
    field_dense = _extended_metrics(dense.pinn, dense.reference)
    profiles = flux_profiles(model_1, model_2, problem, reference, device)
    probe = initial_probe(model_1, model_2, problem, reference, device)
    conservation = evaluate_conservation(model_1, model_2, problem, quadrature_order=order, device=device)
    flux = flux_field_metrics(model_1, model_2, problem, dense.x, dense.t, device)
    diagnosis = compact_diagnostics(
        diagnose_residual_fields(dense.x_1, dense.x_2, dense.t, dense.residual_1, dense.residual_2, problem.interface)
    )
    corner = exact_corner_residual(model_1, model_2, problem, device)
    distance = temperature_by_distance(dense.pinn, dense.reference, dense.x, problem.interface)
    _synchronize(device)
    summary = conservation["summary"]
    assert isinstance(summary, dict)
    score = dict(metrics["score_inputs"])
    score["global_energy_error"] = float(summary["global_energy_error"])
    score["layer_1_energy_error"] = float(summary["layer_1_energy_error"])
    score["layer_2_energy_error"] = float(summary["layer_2_energy_error"])
    score["weak_rmse"] = float(summary["weak_rmse"])
    score["weak_mae"] = float(summary["weak_mae"])
    score["weak_max"] = float(summary["weak_max"])
    score["masking_ratio_rmse"] = float(summary["masking_ratio_rmse"])
    score["volumes_where_strong_exceeds_weak_by_10"] = float(summary["volumes_where_strong_exceeds_weak_by_10"])
    score["strong_inside_rmse"] = float(summary["strong_inside_rmse"])
    score["dense_relative_l2"] = float(field_dense["relative_l2"])
    score["dense_relative_l2_uncentered"] = float(field_dense["relative_l2_uncentered"])
    score["dense_mae"] = float(field_dense["mae"])
    score["dense_rmse"] = float(field_dense["rmse"])
    score["dense_max_abs"] = float(field_dense["max_abs"])
    score["flux_field_rmse"] = float(flux["rmse"])
    score["flux_field_mae"] = float(flux["mae"])
    score["flux_field_max"] = float(flux["max_abs"])
    objective = {0.0: "strong", 1.0: "weak"}.get(spec.weak_fraction, "hybrid")
    payload = {
        "name": spec.name,
        "label": spec.label,
        "family": spec.family,
        "phase": "full",
        "seed": SEED,
        "device": device.type,
        "torch": torch.__version__,
        "spec": spec.as_dict(),
        "quadrature_order": order,
        "reference": "analytical_cell_centers_800x4001",
        "train_seconds": train_seconds,
        "eval_seconds": time.perf_counter() - started,
        "loss_evaluations": trained.loss_evaluations,
        "failure": None,
        "weights": trained.weights_used,
        "weight_report": trained.weight_report,
        "opening_losses": trained.opening_losses,
        "final_losses": trained.final_losses,
        "best_stage": trained.best_stage,
        "best_index": trained.best_index,
        "training_objective": objective,
        "score_inputs": score,
        "field_dense": field_dense,
        "field_headline": metrics["field"],
        "time_ranges": metrics["time_ranges"],
        "flux_windows": metrics["flux_windows"],
        "flux_field": {key: value for key, value in flux.items() if key != "rmse_t"},
        "temperature_by_distance": distance,
        "conservation": summary,
        "energy": conservation["energy"],
        "interface_probe": conservation["interface_probe"],
        "initial_probe": probe,
        "residual_diagnosis": diagnosis,
        "exact_corner_residual": corner,
        "flux_profile_snapshots": profiles["snapshots"],
    }
    payload["_bundles"] = {
        "dense": dense,
        "headline": headline,
        "profiles": profiles,
        "conservation": conservation,
        "flux": flux,
        "history": trained.history,
    }
    return payload


def _store(directory: Path, payload: dict[str, object], model_1, model_2, problem, output_dir: Path) -> None:
    bundles = payload.pop("_bundles")
    assert isinstance(bundles, dict)
    dense = bundles["dense"]
    profiles = bundles["profiles"]
    conservation = bundles["conservation"]
    flux = bundles["flux"]
    history = bundles["history"]
    assert isinstance(history, ConservativeHistory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(_json_ready(payload["spec"]), indent=2), encoding="utf-8")
    np.savez_compressed(directory / "history.npz", **history_arrays(history))
    np.savez_compressed(
        directory / "comparison.npz",
        x=dense.x,
        t=dense.t,
        pinn=dense.pinn,
        exact=dense.reference,
        residual_1=dense.residual_1,
        residual_2=dense.residual_2,
        x_1=dense.x_1,
        x_2=dense.x_2,
    )
    volumes = conservation["volumes"]
    assert isinstance(volumes, dict)
    np.savez_compressed(directory / "weak_volumes.npz", **volumes)
    np.savez_compressed(
        directory / "flux_error.npz",
        t=dense.t,
        rmse_t=np.asarray(flux["rmse_t"], dtype=np.float64),
    )
    np.savez_compressed(
        directory / "flux_profiles.npz",
        x_face=profiles["x_face"],
        layer=profiles["layer"],
        time=profiles["time"],
        flux_reference=profiles["flux_fd"],
        flux_1=profiles["flux_1"],
        flux_2=profiles["flux_2"],
    )
    torch.save(
        {
            "model_layer_1": model_1.state_dict(),
            "model_layer_2": model_2.state_dict(),
            "spec": payload["spec"],
            "weights": payload["weights"],
            "seed": SEED,
            "quadrature_order": payload["quadrature_order"],
            "best_stage": payload["best_stage"],
            "best_index": payload["best_index"],
            "conductivity_1": 1.0,
            "conductivity_2": 1.0,
        },
        directory / "checkpoint.pt",
    )
    legacy = _legacy_history(history)
    save_run_figures(directory, dense, legacy, problem, profiles, payload["initial_probe"], payload["time_ranges"])
    save_conservation_figures(directory, conservation, history)
    save_analytical_figures(directory, dense, problem, flux, conservation)
    _copy_outputs(output_dir, directory, payload)
    source = directory / "checkpoint.pt"
    if source.is_file():
        checkpoints = output_dir / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, checkpoints / f"full_{payload['name']}.pt")


def _copy_outputs(output_dir: Path, directory: Path, payload: dict[str, object]) -> None:
    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    stem = f"full_{payload['name']}"
    (metrics_dir / f"{stem}.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    for name in COPIED_FIGURES:
        source = directory / name
        if source.is_file():
            shutil.copy2(source, figures_dir / f"{stem}_{name}")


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


if __name__ == "__main__":
    main()
