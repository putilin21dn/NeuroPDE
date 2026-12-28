"""Эксперимент 4.8: линейный и логарифмический каналы времени вместе.

Меняется только вход сети. Физика, выборка, веса потерь, ширина и глубина
остаются как в E4.3 B. A, B и C не переобучаются.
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

from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.evaluation.early_time import EARLY_TIMES, diagnostic_time_indices
from thermal_protection.evaluation.hard_initial import collect_metrics, flux_profiles, initial_probe
from thermal_protection.evaluation.multichannel_time import channel_sensitivity, derivative_probe
from thermal_protection.evaluation.time_parameterization import (
    distance_rows,
    energy_rows,
    extend_score,
    zero_time_derivative_finite,
)
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.experiments.exp4_1_initial_layer import FULL_LOG_EVERY, SCREEN_LOG_EVERY
from thermal_protection.experiments.exp4_3_hard_initial import DENSE_SNAPSHOTS
from thermal_protection.experiments.exp4_7_selection import success_flags
from thermal_protection.experiments.exp4_8_report import write_report
from thermal_protection.experiments.exp4_8_selection import (
    SCREEN_ADAM_EPOCHS,
    SCREEN_LBFGS_STEPS,
    SCREEN_RULE,
    channel_verdict,
    full_success,
    screen_stable,
)
from thermal_protection.experiments.exp4_two_layer_transient import (
    ADAM_EPOCHS,
    ADAM_LR,
    EVAL_STRIDE,
    HIDDEN_DIM,
    LBFGS_STEPS,
    NUM_HIDDEN_LAYERS,
    SEED,
    SNAPSHOT_FRACTIONS,
    _json_ready,
    _solve,
)
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.models.hard_initial import build_hard_pair
from thermal_protection.models.multichannel_time import (
    MultichannelLayer,
    build_multichannel_pair,
    first_layer_column_norms,
    transplant_linear_weights,
)
from thermal_protection.models.time_parameterization import build_time_pair, linear_map, logarithmic_map
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed
from thermal_protection.training.transient_two_layer import TransientHistory, history_arrays, train_transient_two_layer
from thermal_protection.visualization.hard_initial import save_run_figures
from thermal_protection.visualization.multichannel_time import save_column_norms, save_flux_windows, save_sensitivity
from thermal_protection.visualization.time_parameterization import (
    save_collocation_figure,
    save_energy_figure,
    save_flux_zoom,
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
STATED_WEIGHTS = {
    "physics_1": 0.0184561,
    "physics_2": 0.01,
    "boundary": 45.6144,
    "interface_temperature": 100.0,
    "interface_flux": 7.08091,
}
WEIGHT_KEYS = tuple(STATED_WEIGHTS)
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
INIT_PROCEDURE = (
    "Начальные веса D взяты из checkpoint линейного прогона E4.7. "
    "Столбцы первого слоя для x и τ_linear, смещения и все скрытые слои копируются. "
    "Столбец τ_log обнуляется. Seed 0. Оба канала проходят то же аффинное отображение "
    "в [-1, 1], что CoordinateMLP при границах [-1, 1]: в точной арифметике оно тождественно. "
    "Поэтому при нулевом столбце поле D совпадает с линейной моделью, в том числе при τ_log = 0. "
    "Перенос только задаёт старт. Дальше сеть обучается отдельно: короткий прогон и полный прогон "
    "оба начинаются с этого состояния, а не друг с друга. Множитель жёсткого начального условия — "
    "физическое время t."
)
VALUE_GAP = 1e-5
DERIVATIVE_GAP = 1e-4
LOSS_GAP = 1e-3


@dataclass(frozen=True)
class RunSpec:
    name: str
    label: str
    phase: str
    kind: str
    adam_epochs: int
    lbfgs_steps: int
    reused_checkpoint: bool
    source: str | None = None

    def as_dict(self) -> dict[str, object]:
        body = asdict(self)
        body["seed"] = SEED
        body["adam_lr"] = ADAM_LR
        body["hidden_dim"] = HIDDEN_DIM
        body["num_hidden_layers"] = NUM_HIDDEN_LAYERS
        body["channels"] = ["x_normalized", "tau_linear", "tau_log"] if self.kind == "multichannel" else None
        body["hard_initial_factor"] = "physical_t"
        return body


def main() -> None:
    arguments = _parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = TwoLayerTransient()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "exp4_8_multichannel_time"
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
        decision = _screen_decision(output_dir)
        if not decision["stable"]:
            print(f"полный прогон не запущен: {decision['reason']}", flush=True)
            write_report(output_dir)
            raise SystemExit(1)
        _run_full(problem, device, output_dir, arguments.force)
        write_report(output_dir)
    elif arguments.phase in {"report", "screen"}:
        write_report(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперимент 4.8")
    parser.add_argument("--phase", default="all", choices=("all", "checks", "screen", "train", "report"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _run_checks(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    reference = _load_reference(problem, output_dir, force)
    _evaluate_saved(problem, reference, device, output_dir, force)
    _copy_collocation(output_dir, force)
    batch = _load_batch(output_dir / "collocation.pt", torch.device("cpu"))
    curves = _curve_table(problem)
    np.savez_compressed(
        output_dir / "time_maps.npz",
        **{f"{name}_{key}": value for name, curve in curves.items() for key, value in curve.items()},
    )
    save_transform_figures(curves, output_dir / "figures")
    physical = batch.t_interior_1.detach().reshape(-1).numpy()
    mapped = {
        "τ_linear": linear_map(problem).tau(batch.t_interior_1).detach().reshape(-1).numpy(),
        "τ_log": logarithmic_map(problem).tau(batch.t_interior_1).detach().reshape(-1).numpy(),
    }
    save_collocation_figure(physical, mapped, output_dir / "figures" / "training_time.png")
    _prepare_initial_state(problem, batch, device, output_dir, force)
    _map_check(problem, output_dir)


def _run_screen(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    spec = RunSpec(
        "multichannel",
        "D multichannel",
        "screen",
        "multichannel",
        SCREEN_ADAM_EPOCHS,
        SCREEN_LBFGS_STEPS,
        False,
        None,
    )
    reference = _load_reference(problem, output_dir, False)
    payload = _train_spec(spec, problem, reference, device, output_dir / "screen" / spec.name, output_dir, force)
    decision = screen_stable(payload)
    decision["screen_label"] = spec.label
    decision["adam_epochs"] = SCREEN_ADAM_EPOCHS
    decision["lbfgs_steps"] = SCREEN_LBFGS_STEPS
    (output_dir / "screen").mkdir(parents=True, exist_ok=True)
    (output_dir / "screen" / "decision.json").write_text(
        json.dumps(_json_ready(decision), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"отбор: stable={decision['stable']}. {decision['reason']}", flush=True)


def _run_full(problem: TwoLayerTransient, device: torch.device, output_dir: Path, force: bool) -> None:
    spec = RunSpec(
        "multichannel",
        "D multichannel",
        "full",
        "multichannel",
        ADAM_EPOCHS,
        LBFGS_STEPS,
        False,
        None,
    )
    reference = _load_reference(problem, output_dir, False)
    payload = _train_spec(spec, problem, reference, device, output_dir / "full" / spec.name, output_dir, force)
    if payload.get("failure") is not None:
        raise RuntimeError(str(payload["failure"]))
    flags = payload.get("success_flags")
    print(f"полный D: совместный критерий {flags}", flush=True)


def _train_spec(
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
        print(f"{spec.label} {spec.phase} уже посчитан", flush=True)
        return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    print(f"старт {spec.label} {spec.phase}, Adam {spec.adam_epochs}, LBFGS {spec.lbfgs_steps}", flush=True)
    try:
        return _execute_training(spec, problem, reference, device, directory, output_dir)
    except Exception as exc:
        traceback.print_exc()
        (directory / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        payload = _failure_payload(spec, device, f"{type(exc).__name__}: {exc}")
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return payload


def _execute_training(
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
    model_1, model_2 = _load_initial_models(problem, device, output_dir)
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
        history=trained.history,
        output_dir=output_dir,
    )
    payload["optimizer"] = _optimizer_summary(trained.history)
    payload["history_finite"] = _history_finite(trained.history)
    payload["initialization"] = INIT_PROCEDURE
    _attach_sensitivity(payload, model_1, model_2, problem, device, output_dir)
    _store(directory, payload, payload.pop("_bundles"), output_dir)
    _copy_outputs(output_dir, directory, f"{spec.phase}_{spec.name}")
    view = payload["score_inputs"]
    print(
        f"{spec.label} {spec.phase}: L2 {view['relative_l2']:.3e}, поток [0, 0.01] {view['flux_rmse_0_01']:.3e}, "
        f"невязка {view['mean_residual_rmse']:.3e}, {train_seconds:.1f} с",
        flush=True,
    )
    del model_1, model_2, trained
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _evaluate_saved(problem: TwoLayerTransient, reference, device: torch.device, output_dir: Path, force: bool) -> None:
    _evaluate_checkpoint(
        problem,
        reference,
        device,
        output_dir,
        force,
        spec=RunSpec("e4_3_b", "A E4.3 B", "baseline", "hard_linear", ADAM_EPOCHS, LBFGS_STEPS, True, str(_e43_dir())),
        builder=lambda: build_hard_pair(problem, hidden_dim=HIDDEN_DIM, num_hidden_layers=NUM_HIDDEN_LAYERS, device=device),
        source=_e43_dir(),
        targets=PUBLISHED_TARGETS,
    )
    _evaluate_checkpoint(
        problem,
        reference,
        device,
        output_dir,
        force,
        spec=RunSpec("linear", "B linear", "baseline", "linear", ADAM_EPOCHS, LBFGS_STEPS, True, str(_e47_dir() / "full" / "linear")),
        builder=lambda: build_time_pair(
            problem,
            linear_map(problem),
            hidden_dim=HIDDEN_DIM,
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            device=device,
        ),
        source=_e47_dir() / "full" / "linear",
        targets=None,
    )
    _evaluate_checkpoint(
        problem,
        reference,
        device,
        output_dir,
        force,
        spec=RunSpec(
            "logarithmic",
            "C logarithmic",
            "baseline",
            "logarithmic",
            ADAM_EPOCHS,
            LBFGS_STEPS,
            True,
            str(_e47_dir() / "full" / "logarithmic"),
        ),
        builder=lambda: build_time_pair(
            problem,
            logarithmic_map(problem),
            hidden_dim=HIDDEN_DIM,
            num_hidden_layers=NUM_HIDDEN_LAYERS,
            device=device,
        ),
        source=_e47_dir() / "full" / "logarithmic",
        targets=None,
    )


def _evaluate_checkpoint(
    problem,
    reference,
    device: torch.device,
    output_dir: Path,
    force: bool,
    *,
    spec: RunSpec,
    builder,
    source: Path,
    targets: dict[str, float] | None,
) -> None:
    directory = output_dir / "baseline" / spec.name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file() and not force:
        print(f"{spec.label} уже оценён", flush=True)
        return
    stored = json.loads((source / "metrics.json").read_text(encoding="utf-8"))["score_inputs"]
    if targets is not None:
        for key, target in targets.items():
            gap = abs(float(stored[key]) - target) / target
            if gap > 5e-3:
                raise RuntimeError(f"сохранённая метрика {key} = {stored[key]} не совпадает с опубликованной {target}")
    set_seed(SEED)
    model_1, model_2 = builder()
    checkpoint = torch.load(source / "checkpoint.pt", map_location=device, weights_only=False)
    model_1.load_state_dict(checkpoint["model_layer_1"])
    model_2.load_state_dict(checkpoint["model_layer_2"])
    history = _history_from_npz(source / "history.npz")
    stored_metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    payload = _measure(
        spec,
        model_1,
        model_2,
        problem,
        reference,
        device,
        train_seconds=float(stored_metrics.get("train_seconds", 0.0)),
        weights=_published_weights(),
        weight_report=None,
        opening_losses=None,
        final_losses=None,
        best_stage=str(checkpoint.get("best_stage", "published")),
        best_index=checkpoint.get("best_index"),
        history=history,
        output_dir=output_dir,
    )
    gaps = {key: abs(float(payload["score_inputs"][key]) - float(stored[key])) for key in RELOAD_TOLERANCE}
    payload["reload_gaps"] = gaps
    payload["retraining_required"] = False
    payload["source_metrics"] = str(source / "metrics.json")
    if targets is not None:
        payload["published_targets"] = targets
    mismatches = {key: gaps[key] for key, tolerance in RELOAD_TOLERANCE.items() if gaps[key] > tolerance}
    if mismatches:
        payload.pop("_bundles", None)
        (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        raise RuntimeError(f"повторная оценка {spec.label} расходится с сохранённым прогоном: {mismatches}")
    _store(directory, payload, payload.pop("_bundles"), output_dir)
    if source.joinpath("history.npz").is_file():
        shutil.copy2(source / "history.npz", directory / "history.npz")
        save_optimizer_figure(directory / "history.npz", directory / "optimizer.png")
    _copy_outputs(output_dir, directory, f"baseline_{spec.name}")
    print(spec.label + " воспроизведён: " + ", ".join(f"{key} Δ={gaps[key]:.3e}" for key in gaps), flush=True)
    del model_1, model_2
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _prepare_initial_state(
    problem: TwoLayerTransient,
    batch: TransientTwoLayerCollocation,
    device: torch.device,
    output_dir: Path,
    force: bool,
) -> None:
    directory = output_dir / "initial"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "state.pt").is_file() and (output_dir / "initialization.json").is_file() and not force:
        print("начальное состояние D уже сохранено", flush=True)
        return
    weights = _published_weights()
    set_seed(SEED)
    source = _e47_dir() / "full" / "linear" / "checkpoint.pt"
    checkpoint = torch.load(source, map_location=device, weights_only=False)
    linear_1, linear_2 = build_time_pair(
        problem,
        linear_map(problem),
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    linear_1.load_state_dict(checkpoint["model_layer_1"])
    linear_2.load_state_dict(checkpoint["model_layer_2"])
    set_seed(SEED)
    model_1, model_2 = build_multichannel_pair(
        problem,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    transplant_linear_weights(model_1, linear_1.state_dict())
    transplant_linear_weights(model_2, linear_2.state_dict())
    gaps = {
        "layer_1": _match_gap(linear_1, model_1, problem.x_left, problem.interface, problem, device),
        "layer_2": _match_gap(linear_2, model_2, problem.interface, problem.x_right, problem, device),
    }
    for side, row in gaps.items():
        if row["value_at_tau_log_zero"] > VALUE_GAP or row["value_physical"] > VALUE_GAP:
            raise RuntimeError(f"{side} не воспроизводит линейную модель: {row}")
        if row["temperature_t"] > DERIVATIVE_GAP or row["temperature_x"] > DERIVATIVE_GAP:
            raise RuntimeError(f"{side}: производные после переноса разошлись: {row}")
    local = _load_tensors(batch, device)
    linear_loss = _opening_loss(linear_1, linear_2, local, problem, weights)
    multi_loss = _opening_loss(model_1, model_2, local, problem, weights)
    loss_gap = abs(linear_loss - multi_loss) / max(abs(linear_loss), 1e-12)
    if loss_gap > LOSS_GAP:
        raise RuntimeError(f"потеря после переноса {multi_loss:.6e} против линейной {linear_loss:.6e}")
    preflight = _backward_probe(model_1, model_2, local, problem, weights, device)
    if not preflight["loss_finite"] or not preflight["grad_finite"] or not preflight["derivatives_finite"]:
        raise RuntimeError(f"стартовая модель D не конечна: {preflight}")
    torch.save(
        {
            "model_layer_1": model_1.state_dict(),
            "model_layer_2": model_2.state_dict(),
            "seed": SEED,
            "source": str(source),
            "procedure": INIT_PROCEDURE,
        },
        directory / "state.pt",
    )
    payload = {
        "procedure": INIT_PROCEDURE,
        "source": str(source),
        "seed": SEED,
        "rule": SCREEN_RULE,
        "reproduction": gaps,
        "linear_opening_loss": linear_loss,
        "multichannel_opening_loss": multi_loss,
        "opening_loss_relative_gap": loss_gap,
        "columns": {
            "layer_1": first_layer_column_norms(model_1),
            "layer_2": first_layer_column_norms(model_2),
        },
        "preflight": preflight,
        "weights": weights,
    }
    (output_dir / "initialization.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"перенос: ΔT {max(gaps['layer_1']['value_at_tau_log_zero'], gaps['layer_2']['value_at_tau_log_zero']):.3e}, "
        f"Δloss {loss_gap:.3e}",
        flush=True,
    )
    del linear_1, linear_2, model_1, model_2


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
    point_probe = {
        "layer_1": derivative_probe(
            model_1,
            problem,
            problem.x_left,
            problem.interface,
            problem.conductivity_1,
            problem.density_1,
            problem.specific_heat_1,
            device,
        ),
        "layer_2": derivative_probe(
            model_2,
            problem,
            problem.interface,
            problem.x_right,
            problem.conductivity_2,
            problem.density_2,
            problem.specific_heat_2,
            device,
        ),
    }
    derivatives_finite = zero_ok and _probe_flags(point_probe)
    eval_seconds = time.perf_counter() - started
    baseline_score = _baseline_score(output_dir)
    payload: dict[str, object] = {
        "spec": spec.as_dict(),
        "name": spec.name,
        "label": spec.label,
        "kind": spec.kind,
        "phase": spec.phase,
        "seed": SEED,
        "device": device.type,
        "torch": torch.__version__,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "reused_checkpoint": spec.reused_checkpoint,
        "source": spec.source,
        "failure": None,
        "include_initial": False,
        "weights": weights,
        "weight_report": weight_report,
        "opening_losses": opening_losses,
        "final_losses": final_losses,
        "best_stage": best_stage,
        "best_index": best_index,
        "time_derivative_at_zero_finite": zero_ok,
        "derivatives_finite": derivatives_finite,
        "derivative_probe": point_probe,
        "temperature_by_distance": distance_rows(dense, problem),
        "energy": energy,
        "initial_probe": probe,
        "flux_profile_snapshots": profiles["snapshots"],
        **metrics,
    }
    if baseline_score is not None and spec.name != "e4_3_b":
        payload["success_flags"] = full_success(
            payload["score_inputs"],
            baseline_score,
            derivatives_finite=derivatives_finite,
        )
        payload["e47_flags"] = success_flags(payload["score_inputs"], baseline_score)
    payload["_bundles"] = {
        "dense": dense,
        "history": history,
        "profiles": profiles,
        "problem": problem,
        "models": (model_1, model_2),
    }
    return payload


def _attach_sensitivity(payload: dict[str, object], model_1, model_2, problem: TwoLayerTransient, device: torch.device, output_dir: Path) -> None:
    if not isinstance(model_1, MultichannelLayer) or not isinstance(model_2, MultichannelLayer):
        return
    result = channel_sensitivity(model_1, model_2, problem, device)
    summary = result["summary"]
    assert isinstance(summary, dict)
    payload["channel_sensitivity"] = summary
    payload["channel_columns"] = result["columns"]
    payload["channel_verdict"] = channel_verdict(summary)
    payload["_sensitivity_curves"] = result["curves"]
    initial_path = output_dir / "initialization.json"
    if initial_path.is_file():
        initial_columns = json.loads(initial_path.read_text(encoding="utf-8")).get("columns")
        payload["_initial_columns"] = initial_columns


def _store(directory: Path, payload: dict[str, object], bundles: dict[str, object], output_dir: Path) -> None:
    curves = payload.pop("_sensitivity_curves", None)
    initial_columns = payload.pop("_initial_columns", None)
    dense = bundles["dense"]
    history = bundles["history"]
    profiles = bundles["profiles"]
    problem = bundles["problem"]
    models = bundles["models"]
    (directory / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(_json_ready(payload["spec"]), indent=2), encoding="utf-8")
    if history is not None:
        np.savez_compressed(directory / "history.npz", **history_arrays(history))
    _write_fields(directory, dense, profiles, models, payload)
    save_run_figures(directory, dense, history, problem, profiles, payload["initial_probe"], payload["time_ranges"])
    if (directory / "history.npz").is_file():
        save_optimizer_figure(directory / "history.npz", directory / "optimizer.png")
    save_energy_figure(payload["energy"], directory / "pinn_energy.png")
    save_flux_windows(payload["flux_windows"], directory / "flux_windows.png")
    layer = np.asarray(profiles["layer"])
    flux_error = np.where(layer == 1, profiles["flux_1"] - profiles["flux_fd"], profiles["flux_2"] - profiles["flux_fd"])
    save_flux_zoom(
        np.asarray(profiles["x_face"]),
        flux_error,
        np.asarray(profiles["time"]),
        problem.interface,
        directory / "flux_near_interface.png",
    )
    if isinstance(curves, dict):
        np.savez_compressed(directory / "sensitivity.npz", **curves)
        save_sensitivity(curves, directory / "channel_sensitivity.png")
        (directory / "sensitivity.json").write_text(
            json.dumps(
                _json_ready({"summary": payload.get("channel_sensitivity"), "verdict": payload.get("channel_verdict")}),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    if isinstance(initial_columns, dict) and isinstance(payload.get("channel_columns"), dict):
        save_column_norms(initial_columns, payload["channel_columns"], directory / "channel_columns.png")
    del output_dir


def _write_fields(directory: Path, dense, profiles, models, payload: dict[str, object]) -> None:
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
        },
        directory / "checkpoint.pt",
    )


def _copy_outputs(output_dir: Path, directory: Path, stem: str) -> None:
    metrics = output_dir / "metrics"
    checkpoints = output_dir / "checkpoints"
    figures = output_dir / "figures"
    for folder in (metrics, checkpoints, figures):
        folder.mkdir(parents=True, exist_ok=True)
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


def _copy_collocation(output_dir: Path, force: bool) -> None:
    source = _e47_dir() / "collocation.pt"
    source_meta = _e47_dir() / "collocation.json"
    target = output_dir / "collocation.pt"
    if not source.is_file() or not source_meta.is_file():
        raise RuntimeError("нет обучающей выборки E4.7")
    if force or not target.is_file():
        shutil.copy2(source, target)
    original = torch.load(source, map_location="cpu", weights_only=False)
    copied = torch.load(target, map_location="cpu", weights_only=False)
    for name in BATCH_FIELDS:
        if not torch.equal(original[name], copied[name]):
            raise RuntimeError(f"порядок точек {name} не совпал с E4.7")
    meta = json.loads(source_meta.read_text(encoding="utf-8"))
    batch = _batch_from_dict(copied)
    current = _fingerprint(batch)
    for key, value in meta["fingerprint"].items():
        if abs(current[key] - float(value)) > 1e-4:
            raise RuntimeError(f"fingerprint выборки {key} не совпал с E4.7")
    (output_dir / "collocation.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "source": str(source),
                "fingerprint": current,
                "counts": {name: int(copied[name].shape[0]) for name in BATCH_FIELDS},
                "order": "скопирован файл E4.7 без новой генерации",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _curve_table(problem: TwoLayerTransient) -> dict[str, dict[str, np.ndarray]]:
    positive = np.geomspace(1e-6, problem.t_final, 400)
    times = np.concatenate((np.asarray([0.0]), positive))
    tensor = torch.tensor(times, dtype=torch.float64).view(-1, 1)
    curves = {}
    for name, time_map in (("linear", linear_map(problem)), ("logarithmic", logarithmic_map(problem))):
        mapped = time_map.double()
        curves[name] = {
            "t": times,
            "tau": mapped.tau(tensor).detach().reshape(-1).numpy(),
            "derivative": mapped.derivative(tensor).detach().reshape(-1).numpy(),
        }
    return curves


def _map_check(problem: TwoLayerTransient, output_dir: Path) -> None:
    duration = problem.t_final - problem.t_min
    alpha = 99.0
    zero = torch.zeros(1, 1, dtype=torch.float64)
    linear = linear_map(problem).double()
    logarithmic = logarithmic_map(problem).double()
    linear_slope = 2.0 / duration
    log_slope = (2.0 * alpha) / (duration * math.log1p(alpha))
    map_linear = float(linear.derivative(zero))
    map_log = float(logarithmic.derivative(zero))
    linear_gap = abs(map_linear - linear_slope)
    log_gap = abs(map_log - log_slope)
    # t_max хранится в float32, поэтому 0.1 в буфере чуть больше десятичной 0.1.
    if linear_gap > 1e-5 * linear_slope or log_gap > 1e-5 * log_slope or not math.isfinite(map_log):
        raise RuntimeError(f"аналитические производные каналов не сошлись: linear {linear_gap}, log {log_gap}")
    payload = {
        "alpha": alpha,
        "t_max": duration,
        "d_tau_linear_dt": linear_slope,
        "d_tau_log_dt_at_zero": log_slope,
        "map_d_tau_linear_dt": map_linear,
        "map_d_tau_log_dt_at_zero": map_log,
        "map_gap_linear": linear_gap,
        "map_gap_log": log_gap,
        "both_finite_at_zero": True,
    }
    (output_dir / "parameterization.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _match_gap(reference, candidate: MultichannelLayer, x_min: float, x_max: float, problem: TwoLayerTransient, device: torch.device) -> dict[str, float]:
    span = x_max - x_min
    xs = torch.linspace(x_min + 0.05 * span, x_max - 0.05 * span, 6, device=device)
    ts = torch.tensor([0.0, 1e-4, 0.001, 0.01, 0.05, problem.t_final], device=device, dtype=xs.dtype)
    space, time_grid = torch.meshgrid(xs, ts, indexing="ij")
    x = space.reshape(-1, 1)
    t = time_grid.reshape(-1, 1)
    x_left = x.detach().clone().requires_grad_(True)
    t_left = t.detach().clone().requires_grad_(True)
    x_right = x.detach().clone().requires_grad_(True)
    t_right = t.detach().clone().requires_grad_(True)
    left = reference(x_left, t_left)
    right = candidate.forward_channels(x_right, t_right, candidate.linear_map.tau(t_right), torch.zeros_like(t_right))
    x_physical = x.detach().clone().requires_grad_(True)
    t_physical = t.detach().clone().requires_grad_(True)
    physical = candidate(x_physical, t_physical)
    with torch.no_grad():
        physical_gap = float((reference(x.detach(), t.detach()) - physical.detach()).abs().max())
    return {
        "value_at_tau_log_zero": float((left - right).detach().abs().max()),
        "value_physical": physical_gap,
        "temperature_t": float((partial(left, t_left) - partial(right, t_right)).detach().abs().max()),
        "temperature_x": float((partial(left, x_left) - partial(right, x_right)).detach().abs().max()),
    }


def _opening_loss(model_1, model_2, batch, problem, weights: dict[str, float]) -> float:
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
    return float(components.weighted(weights).detach())


def _backward_probe(model_1, model_2, batch, problem, weights: dict[str, float], device: torch.device) -> dict[str, object]:
    components = compute_transient_losses(model_1, model_2, batch, problem, include_initial=False)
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
    zero_ok = zero_time_derivative_finite(model_1, problem, device) and zero_time_derivative_finite(model_2, problem, device)
    return {
        "loss_finite": finite_loss,
        "grad_finite": finite_grad,
        "grad_norm": grad_norm,
        "losses": components.values(),
        "derivatives_finite": zero_ok,
        "time_derivative_at_zero_finite": zero_ok,
    }


def _load_initial_models(problem: TwoLayerTransient, device: torch.device, output_dir: Path):
    model_1, model_2 = build_multichannel_pair(
        problem,
        hidden_dim=HIDDEN_DIM,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        device=device,
    )
    state = torch.load(output_dir / "initial" / "state.pt", map_location=device, weights_only=False)
    model_1.load_state_dict(state["model_layer_1"])
    model_2.load_state_dict(state["model_layer_2"])
    return model_1, model_2


def _published_weights() -> dict[str, float]:
    stored = json.loads((_e43_dir() / "metrics.json").read_text(encoding="utf-8"))["weights"]
    weights = {key: float(stored[key]) for key in WEIGHT_KEYS}
    for key, target in STATED_WEIGHTS.items():
        if abs(weights[key] - target) / max(abs(target), 1e-12) > 1e-4:
            raise RuntimeError(f"вес {key} = {weights[key]} не совпадает с весом E4.3 B {target}")
    return weights


def _e43_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_3_hard_initial_condition" / "hard_initial" / "hard_linear"


def _e47_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "exp4_7_time_parameterization"


def _require_checks(output_dir: Path) -> None:
    required = (
        output_dir / "baseline" / "e4_3_b" / "metrics.json",
        output_dir / "baseline" / "linear" / "metrics.json",
        output_dir / "baseline" / "logarithmic" / "metrics.json",
        output_dir / "collocation.pt",
        output_dir / "initialization.json",
        output_dir / "initial" / "state.pt",
        output_dir / "parameterization.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("сначала нужна фаза checks, нет файлов: " + ", ".join(missing))


def _screen_decision(output_dir: Path) -> dict[str, object]:
    path = output_dir / "screen" / "decision.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "stable" in payload:
            return payload
    metrics = output_dir / "screen" / "multichannel" / "metrics.json"
    if not metrics.is_file():
        raise RuntimeError("полный прогон требует screen/decision.json")
    return screen_stable(json.loads(metrics.read_text(encoding="utf-8")))


def _baseline_score(output_dir: Path) -> dict | None:
    path = output_dir / "baseline" / "e4_3_b" / "metrics.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    score = payload.get("score_inputs")
    return score if isinstance(score, dict) else None


def _probe_flags(probe: dict[str, dict]) -> bool:
    for side in probe.values():
        for row in side.values():
            if not all(value is True for key, value in row.items() if key.endswith("_finite")):
                return False
    return True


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


def _assert_fingerprint(batch: TransientTwoLayerCollocation, output_dir: Path) -> None:
    stored = json.loads((output_dir / "collocation.json").read_text(encoding="utf-8"))["fingerprint"]
    current = _fingerprint(batch)
    for key, value in stored.items():
        if abs(current[key] - float(value)) > 1e-4:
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


def _history_finite(history: TransientHistory) -> bool:
    values = list(history.total) + list(history.parameter_grad_norm)
    return all(math.isfinite(value) for value in values)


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
    if "learning_rate" in data:
        history.learning_rate = np.asarray(data["learning_rate"], dtype=np.float64).tolist()
        history.parameter_grad_norm = np.asarray(data["parameter_grad_norm"], dtype=np.float64).tolist()
    return history


def _failure_payload(spec: RunSpec, device: torch.device, message: str) -> dict[str, object]:
    return {
        "spec": spec.as_dict(),
        "name": spec.name,
        "label": spec.label,
        "kind": spec.kind,
        "phase": spec.phase,
        "seed": SEED,
        "device": device.type,
        "torch": torch.__version__,
        "failure": message,
        "reused_checkpoint": False,
        "history_finite": False,
        "time_derivative_at_zero_finite": False,
    }


if __name__ == "__main__":
    main()
