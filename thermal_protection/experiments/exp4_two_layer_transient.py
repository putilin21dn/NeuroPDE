"""Эксперимент 4: нестационарные два слоя, PINN против консервативной схемы."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation import field_metrics
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerFiniteDifferenceResult,
    TwoLayerMedium,
    cell_centers,
    solve_two_layer_backward_euler,
)
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import (
    TransientTrainResult,
    history_arrays,
    train_transient_two_layer,
)
from thermal_protection.visualization.transient_two_layer import save_transient_figures

SEED = 0
HIDDEN_DIM = 64
NUM_HIDDEN_LAYERS = 4
N_INTERIOR = 4096
N_BOUNDARY = 512
N_INITIAL = 512
N_INTERFACE = 512
ADAM_EPOCHS = 6000
ADAM_LR = 1e-3
LBFGS_STEPS = 40
LOG_EVERY = 500
FD_LEVELS = ((50, 251), (100, 501), (200, 1001), (400, 2001), (800, 4001))
EVAL_STRIDE = 40
SNAPSHOT_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
GUIDE_RELATIVE_L2 = 1e-2
GUIDE_FLUX = 1e-2


def main() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_two_layer_transient"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"torch: {torch.__version__}", flush=True)

    started = time.perf_counter()
    fd_study, reference, fd_reference_seconds = _finite_difference_study(problem)
    fd_study_seconds = time.perf_counter() - started
    print(
        f"FD reference {reference.x.size} x {reference.t.size} за {fd_reference_seconds:.2f} с, "
        f"вся серия {fd_study_seconds:.2f} с",
        flush=True,
    )

    repeat = _repeat_short_training(problem, device)
    print(f"повтор короткого прогона, max |Δloss| = {repeat['max_abs_difference']:.3e}", flush=True)

    _synchronize(device)
    set_seed(SEED)
    model_layer_1, model_layer_2 = _build_models(problem, device)
    batch = sample_transient_two_layer(
        problem,
        N_INTERIOR,
        N_BOUNDARY,
        N_INITIAL,
        N_INTERFACE,
        SEED,
        device,
    )
    parameter_count = sum(parameter.numel() for parameter in model_layer_1.parameters())
    _synchronize(device)
    train_started = time.perf_counter()
    trained = train_transient_two_layer(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        adam_epochs=ADAM_EPOCHS,
        adam_lr=ADAM_LR,
        lbfgs_steps=LBFGS_STEPS,
        log_every=LOG_EVERY,
    )
    _synchronize(device)
    train_seconds = time.perf_counter() - train_started

    snapshot_times = problem.t_min + (problem.t_final - problem.t_min) * np.asarray(SNAPSHOT_FRACTIONS)
    time_indices = select_time_indices(reference.t, EVAL_STRIDE, snapshot_times)
    _load_state(model_layer_1, model_layer_2, trained.best_state, device)
    best_eval = evaluate_transient(
        model_layer_1,
        model_layer_2,
        problem,
        reference,
        time_indices,
        snapshot_times,
        device,
    )
    _load_state(model_layer_1, model_layer_2, trained.adam_state, device)
    adam_eval = evaluate_transient(
        model_layer_1,
        model_layer_2,
        problem,
        reference,
        time_indices,
        snapshot_times,
        device,
    )
    lbfgs_metrics = None
    if trained.lbfgs_end_state is not None:
        _load_state(model_layer_1, model_layer_2, trained.lbfgs_end_state, device)
        lbfgs_eval = evaluate_transient(
            model_layer_1,
            model_layer_2,
            problem,
            reference,
            time_indices,
            snapshot_times,
            device,
        )
        lbfgs_metrics = lbfgs_eval.metrics
    _load_state(model_layer_1, model_layer_2, trained.best_state, device)

    overlap = _collocation_overlap(batch, reference, time_indices)
    guides = _guides(best_eval.metrics)
    figures = save_transient_figures(output_dir, best_eval, trained.history, problem)
    report = _report(
        device,
        problem,
        parameter_count,
        train_seconds,
        fd_reference_seconds,
        fd_study_seconds,
        fd_study,
        trained,
        best_eval.metrics,
        adam_eval.metrics,
        lbfgs_metrics,
        overlap,
        guides,
        figures,
        repeat,
        reference,
    )
    (output_dir / "metrics.json").write_text(json.dumps(_json_ready(report), indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        output_dir / "comparison.npz",
        x=best_eval.x,
        t=best_eval.t,
        pinn=best_eval.pinn,
        finite_difference=best_eval.reference,
        interface_temperature_1=best_eval.interface_temperature_1,
        interface_temperature_2=best_eval.interface_temperature_2,
        interface_flux_1=best_eval.interface_flux_1,
        interface_flux_2=best_eval.interface_flux_2,
        interface_flux_fd=best_eval.interface_flux_reference,
        residual_1=best_eval.residual_1,
        residual_2=best_eval.residual_2,
    )
    np.savez_compressed(output_dir / "history.npz", **history_arrays(trained.history))
    np.savez_compressed(
        output_dir / "fd_reference.npz",
        x=reference.x,
        t=reference.t,
        temperature=reference.temperature,
        interface_flux=reference.interface_flux,
        interface_temperature=reference.interface_temperature,
        energy=reference.energy,
        energy_from_flux=reference.energy_from_flux,
        energy_balance_error=reference.energy_balance_error,
    )
    torch.save(
        {
            "model_layer_1": trained.best_state[0],
            "model_layer_2": trained.best_state[1],
            "adam_model_layer_1": trained.adam_state[0],
            "adam_model_layer_2": trained.adam_state[1],
            "weights": trained.weights_used,
            "seed": SEED,
            "best_stage": trained.best_stage,
            "best_index": trained.best_index,
        },
        output_dir / "checkpoint.pt",
    )
    print(json.dumps(_json_ready(best_eval.metrics["field"]), indent=2, ensure_ascii=False), flush=True)
    print(json.dumps(_json_ready(guides), indent=2, ensure_ascii=False), flush=True)
    print(f"metrics: {output_dir / 'metrics.json'}", flush=True)


def _finite_difference_study(
    problem: TwoLayerTransient,
) -> tuple[dict[str, object], TwoLayerFiniteDifferenceResult, float]:
    homogeneous = TwoLayerTransient(conductivity_1=1.0, conductivity_2=1.0)
    reference_cells, reference_times = FD_LEVELS[-1]
    reference, reference_seconds = _solve(problem, reference_cells, reference_times)
    homogeneous_rows = []
    two_layer_rows = []
    for n_cells, n_times in FD_LEVELS:
        homo, _seconds = _solve(homogeneous, n_cells, n_times)
        exact = homogeneous.homogeneous_exact_numpy(homo.x[None, :], homo.t[:, None])
        homo_metrics = field_metrics(homo.temperature, exact)
        homogeneous_rows.append(
            {
                "n_cells": n_cells,
                "n_times": n_times,
                "dx": homo.dx,
                "dt": homo.dt,
                "rmse": homo_metrics.rmse,
                "max_abs": homo_metrics.max_abs,
                "relative_l2": homo_metrics.relative_l2,
            }
        )
        if (n_cells, n_times) == FD_LEVELS[-1]:
            solution = reference
        else:
            solution, _seconds = _solve(problem, n_cells, n_times)
        compared = _sample_on(reference, solution.x, solution.t)
        gap = field_metrics(solution.temperature, compared)
        two_layer_rows.append(
            {
                "n_cells": n_cells,
                "n_times": n_times,
                "dx": solution.dx,
                "dt": solution.dt,
                "rmse_vs_finest": gap.rmse,
                "max_abs_vs_finest": gap.max_abs,
                "relative_l2_vs_finest": gap.relative_l2,
                "energy_balance_max_abs": float(np.max(np.abs(solution.energy_balance_error))),
                "is_reference": (n_cells, n_times) == FD_LEVELS[-1],
            }
        )
    return (
        {
            "levels": [{"n_cells": n_cells, "n_times": n_times} for n_cells, n_times in FD_LEVELS],
            "homogeneous_vs_exact": homogeneous_rows,
            "two_layer_vs_finest": two_layer_rows,
            "reference": {
                "n_cells": int(reference.x.size),
                "n_times": int(reference.t.size),
                "dx": reference.dx,
                "dt": reference.dt,
                "interface_conductivity": reference.interface_conductivity,
                "energy_balance_max_abs": float(np.max(np.abs(reference.energy_balance_error))),
                "interface_temperature_gap_max_abs": float(np.max(np.abs(reference.interface_temperature_gap))),
            },
        },
        reference,
        reference_seconds,
    )


def _solve(
    problem: TwoLayerTransient,
    n_cells: int,
    n_times: int,
) -> tuple[TwoLayerFiniteDifferenceResult, float]:
    medium = TwoLayerMedium(
        x_left=problem.x_left,
        x_right=problem.x_right,
        interface=problem.interface,
        conductivity_1=problem.conductivity_1,
        conductivity_2=problem.conductivity_2,
        density_1=problem.density_1,
        density_2=problem.density_2,
        specific_heat_1=problem.specific_heat_1,
        specific_heat_2=problem.specific_heat_2,
        n_cells=n_cells,
    )
    grid = cell_centers(medium)
    times = np.linspace(problem.t_min, problem.t_final, n_times)
    started = time.perf_counter()
    result = solve_two_layer_backward_euler(
        medium,
        times,
        problem.initial_numpy(grid),
        np.full(n_times, problem.temperature_left),
        np.full(n_times, problem.temperature_right),
    )
    return result, time.perf_counter() - started


def _sample_on(fine: TwoLayerFiniteDifferenceResult, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    values = np.empty((t.size, x.size), dtype=np.float64)
    for index, moment in enumerate(t):
        fine_index = int(np.argmin(np.abs(fine.t - moment)))
        if abs(float(fine.t[fine_index]) - float(moment)) > 1e-8:
            raise RuntimeError("time grids are not nested")
        values[index] = np.interp(x, fine.x, fine.temperature[fine_index])
    return values


def _repeat_short_training(problem: TwoLayerTransient, device: torch.device) -> dict[str, float]:
    first = _short_loss(problem, device)
    second = _short_loss(problem, device)
    difference = max(abs(a - b) for a, b in zip(first, second, strict=True))
    return {"steps": 2, "max_abs_difference": difference, "first_total": first[-1], "second_total": second[-1]}


def _short_loss(problem: TwoLayerTransient, device: torch.device) -> list[float]:
    set_seed(SEED)
    model_layer_1, model_layer_2 = _build_models(problem, device)
    batch = sample_transient_two_layer(problem, 512, 64, 64, 64, SEED, device)
    trained = train_transient_two_layer(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        adam_epochs=2,
        adam_lr=ADAM_LR,
        lbfgs_steps=0,
        log_every=1,
    )
    del model_layer_1, model_layer_2
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return trained.history.total


def _build_models(problem: TwoLayerTransient, device: torch.device) -> tuple[torch.nn.Module, torch.nn.Module]:
    model_layer_1 = CoordinateMLP(
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        x_min=problem.x_left,
        x_max=problem.interface,
        t_min=problem.t_min,
        t_max=problem.t_final,
    ).to(device)
    model_layer_2 = CoordinateMLP(
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        x_min=problem.interface,
        x_max=problem.x_right,
        t_min=problem.t_min,
        t_max=problem.t_final,
    ).to(device)
    return model_layer_1, model_layer_2


def _load_state(model_layer_1, model_layer_2, state, device: torch.device) -> None:
    model_layer_1.load_state_dict(state[0])
    model_layer_2.load_state_dict(state[1])
    model_layer_1.to(device)
    model_layer_2.to(device)


def _collocation_overlap(batch, reference: TwoLayerFiniteDifferenceResult, time_indices: np.ndarray) -> dict[str, int]:
    eval_x = reference.x
    eval_t = reference.t[time_indices]
    checked = 0
    matches = 0
    groups = (
        (batch.x_interior_1, batch.t_interior_1),
        (batch.x_interior_2, batch.t_interior_2),
        (batch.x_interface, batch.t_interface),
    )
    for x_tensor, t_tensor in groups:
        x_values = x_tensor.detach().cpu().numpy().reshape(-1)
        t_values = t_tensor.detach().cpu().numpy().reshape(-1)
        step = max(1, x_values.size // 256)
        for x_value, t_value in zip(x_values[::step], t_values[::step], strict=True):
            checked += 1
            if np.min(np.abs(eval_x - x_value)) < 1e-6 and np.min(np.abs(eval_t - t_value)) < 1e-6:
                matches += 1
    return {"checked_pairs": checked, "near_matches": matches}


def _guides(metrics: dict[str, object]) -> dict[str, bool]:
    field = metrics["field"]
    assert isinstance(field, dict)
    return {
        "relative_l2_below_1e-2": float(field["relative_l2"]) < GUIDE_RELATIVE_L2,
        "flux_mismatch_over_scale_below_1e-2": float(metrics["flux_mismatch_over_scale"]) < GUIDE_FLUX,
        "fd_energy_balance_below_1e-8": float(metrics["fd_energy_balance_max_rel"]) < 1e-8,
    }


def _report(
    device: torch.device,
    problem: TwoLayerTransient,
    parameter_count: int,
    train_seconds: float,
    fd_reference_seconds: float,
    fd_study_seconds: float,
    fd_study: dict[str, object],
    trained: TransientTrainResult,
    best_metrics: dict[str, object],
    adam_metrics: dict[str, object],
    lbfgs_metrics: dict[str, object] | None,
    overlap: dict[str, int],
    guides: dict[str, bool],
    figures: list[str],
    repeat: dict[str, float],
    reference: TwoLayerFiniteDifferenceResult,
) -> dict[str, object]:
    weighted_final = {
        name: trained.weights_used[name] * value for name, value in trained.final_losses.items()
    }
    return {
        "experiment": "exp4_two_layer_transient",
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "seed": SEED,
        "train_seconds": train_seconds,
        "fd_reference_seconds": fd_reference_seconds,
        "fd_study_seconds": fd_study_seconds,
        "problem": {
            "x_left": problem.x_left,
            "x_right": problem.x_right,
            "interface": problem.interface,
            "L1": problem.length_1,
            "L2": problem.length_2,
            "k1": problem.conductivity_1,
            "k2": problem.conductivity_2,
            "rho1": problem.density_1,
            "rho2": problem.density_2,
            "c1": problem.specific_heat_1,
            "c2": problem.specific_heat_2,
            "T_left": problem.temperature_left,
            "T_right": problem.temperature_right,
            "T_initial_amplitude": problem.initial_amplitude,
            "initial_profile": problem.initial_profile,
            "t_final": problem.t_final,
        },
        "architecture": {
            "type": "CoordinateMLP",
            "networks": 2,
            "hidden_dim": HIDDEN_DIM,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "activation": "tanh",
            "initialization": "xavier_uniform",
            "parameters_per_network": parameter_count,
            "input": "(x, t)",
        },
        "collocation": {
            "interior_per_layer": N_INTERIOR,
            "boundary_per_side": N_BOUNDARY,
            "initial_per_layer": N_INITIAL,
            "interface": N_INTERFACE,
            "evaluation_overlap_sample": overlap,
        },
        "optimizer": {
            "adam_epochs": ADAM_EPOCHS,
            "adam_lr": ADAM_LR,
            "lbfgs_steps": LBFGS_STEPS,
            "best_stage": trained.best_stage,
            "best_index": trained.best_index,
        },
        "weights": trained.weight_report.as_dict(),
        "weights_used": trained.weights_used,
        "weights_are_constant": True,
        "final_unweighted_losses": trained.final_losses,
        "final_weighted_contributions": weighted_final,
        "finite_difference": fd_study,
        "reference_grid": {"n_cells": int(reference.x.size), "n_times": int(reference.t.size), "eval_stride": EVAL_STRIDE},
        "metrics_best": best_metrics,
        "metrics_adam": adam_metrics,
        "metrics_lbfgs_end": lbfgs_metrics,
        "seed_repeat": repeat,
        "guides": guides,
        "figures": figures,
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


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
