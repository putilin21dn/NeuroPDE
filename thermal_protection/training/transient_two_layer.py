"""Совместное обучение двух нестационарных сетей одним оптимизатором."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.losses.transient_two_layer import (
    TransientTwoLayerLosses,
    WeightReport,
    balance_transient_weights,
    compute_transient_losses,
)
from thermal_protection.physics.multilayer import TwoLayerTransient


@dataclass
class TransientHistory:
    total: list[float] = field(default_factory=list)
    physics_1: list[float] = field(default_factory=list)
    physics_2: list[float] = field(default_factory=list)
    boundary: list[float] = field(default_factory=list)
    initial: list[float] = field(default_factory=list)
    interface_temperature: list[float] = field(default_factory=list)
    interface_flux: list[float] = field(default_factory=list)
    initial_flux: list[float] = field(default_factory=list)
    stage: list[str] = field(default_factory=list)
    grad_norm_epoch: list[int] = field(default_factory=list)
    grad_norm_stage: list[str] = field(default_factory=list)
    grad_norms: dict[str, list[float]] = field(default_factory=dict)
    learning_rate: list[float] = field(default_factory=list)
    parameter_grad_norm: list[float] = field(default_factory=list)


@dataclass
class TransientTrainResult:
    history: TransientHistory
    weight_report: WeightReport
    weights_used: dict[str, float]
    adam_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
    lbfgs_end_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
    best_index: int
    best_stage: str
    final_losses: dict[str, float]
    opening_losses: dict[str, float]


def train_transient_two_layer(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    problem: TwoLayerTransient,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
    weights: dict[str, float] | None = None,
    weight_overrides: dict[str, float] | None = None,
    lambda_initial_flux: float = 0.0,
    log_gradient_norms: bool = False,
    include_initial: bool = True,
    record_optimizer: bool = False,
) -> TransientTrainResult:
    """Обучить обе сети. Веса не меняются по ходу цикла.

    В файл попадает состояние с наименьшей взвешенной потерей. Состояние
    после Adam сохраняется отдельно, чтобы сравнить Adam и Adam + LBFGS.
    """
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    if weights is not None and weight_overrides is not None:
        raise ValueError("pass weights or weight_overrides, not both")
    if not math.isfinite(lambda_initial_flux) or lambda_initial_flux < 0.0:
        raise ValueError("lambda_initial_flux must be finite and non-negative")
    include_initial_flux = lambda_initial_flux != 0.0
    model_layer_1.train()
    model_layer_2.train()
    opening = compute_transient_losses(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        include_initial_flux=include_initial_flux,
        include_initial=include_initial,
    )
    report = balance_transient_weights(opening)
    if weights is None:
        resolved = dict(report.weights)
    else:
        missing = set(report.weights) - set(weights)
        if missing:
            raise ValueError(f"weights are missing components: {sorted(missing)}")
        resolved = {name: float(weights[name]) for name in report.weights}
    if weight_overrides:
        unknown = set(weight_overrides) - set(resolved)
        if unknown:
            raise ValueError(f"weight overrides are not loss components: {sorted(unknown)}")
        for name, value in weight_overrides.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"weight override {name} must be finite and non-negative")
            resolved[name] = float(value)
    if include_initial_flux:
        resolved["initial_flux"] = float(lambda_initial_flux)
    weights = resolved
    opening_losses = opening.logged_values()
    _warn_if_physics_hits_floor(report)
    print(f"исходные невязки: {opening_losses}", flush=True)
    print(f"веса, сырые: {report.raw_weights}", flush=True)
    print(f"веса, предложенные правилом: {report.weights}", flush=True)
    print(f"веса, используемые: {weights}", flush=True)
    _print_weighted(opening_losses, weights)

    history = TransientHistory()
    parameters = list(model_layer_1.parameters()) + list(model_layer_2.parameters())
    optimizer = torch.optim.Adam(parameters, lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(log_every, 1),
    )
    best_loss = float("inf")
    best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
    best_index = 0
    best_stage = "adam"

    for epoch in range(adam_epochs):
        if log_gradient_norms and (epoch % log_every == 0 or epoch == adam_epochs - 1):
            _record_gradient_norms(
                history,
                model_layer_1,
                model_layer_2,
                batch,
                problem,
                weights,
                parameters,
                include_initial_flux,
                include_initial,
                epoch,
                "adam",
            )
        optimizer.zero_grad(set_to_none=True)
        components = compute_transient_losses(
            model_layer_1,
            model_layer_2,
            batch,
            problem,
            include_initial_flux=include_initial_flux,
            include_initial=include_initial,
        )
        loss = components.weighted(weights)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at adam epoch {epoch}")
        loss.backward()
        used_learning_rate = float(optimizer.param_groups[0]["lr"])
        pre_clip_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.detach())
        _record(history, loss, components, "adam")
        if record_optimizer:
            history.learning_rate.append(used_learning_rate)
            history.parameter_grad_norm.append(float(pre_clip_norm.detach()))
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = len(history.total) - 1
            best_stage = "adam"
        if epoch % log_every == 0 or epoch == adam_epochs - 1:
            _log("adam", epoch, history, optimizer.param_groups[0]["lr"])
            _print_weighted(components.logged_values(), weights)

    model_layer_1.load_state_dict(best_state[0])
    model_layer_2.load_state_dict(best_state[1])
    adam_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
    lbfgs_end_state = None
    if lbfgs_steps > 0:
        best_loss, best_state, best_index, best_stage = _train_lbfgs(
            model_layer_1,
            model_layer_2,
            batch,
            problem,
            weights,
            history,
            lbfgs_steps,
            log_every,
            best_loss,
            best_state,
            best_index,
            best_stage,
            include_initial_flux,
            include_initial,
            log_gradient_norms,
            parameters,
            record_optimizer,
        )
        lbfgs_end_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))

    model_layer_1.load_state_dict(best_state[0])
    model_layer_2.load_state_dict(best_state[1])
    final_components = compute_transient_losses(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        include_initial_flux=include_initial_flux,
        include_initial=include_initial,
    )
    final_losses = final_components.logged_values()
    if log_gradient_norms:
        _record_gradient_norms(
            history,
            model_layer_1,
            model_layer_2,
            batch,
            problem,
            weights,
            parameters,
            include_initial_flux,
            include_initial,
            -1,
            "best",
        )
    print(f"итоговые веса совпадают с исходными: {weights}", flush=True)
    print(f"невязки лучшего checkpoint: {final_losses}", flush=True)
    _print_weighted(final_losses, weights)
    return TransientTrainResult(
        history=history,
        weight_report=report,
        weights_used=dict(weights),
        adam_state=adam_state,
        lbfgs_end_state=lbfgs_end_state,
        best_state=best_state,
        best_index=best_index,
        best_stage=best_stage,
        final_losses=final_losses,
        opening_losses=opening_losses,
    )


def history_arrays(history: TransientHistory) -> dict[str, np.ndarray]:
    arrays = {
        "total": np.asarray(history.total, dtype=np.float64),
        "physics_1": np.asarray(history.physics_1, dtype=np.float64),
        "physics_2": np.asarray(history.physics_2, dtype=np.float64),
        "boundary": np.asarray(history.boundary, dtype=np.float64),
        "initial": np.asarray(history.initial, dtype=np.float64),
        "interface_temperature": np.asarray(history.interface_temperature, dtype=np.float64),
        "interface_flux": np.asarray(history.interface_flux, dtype=np.float64),
        "stage": np.asarray(history.stage),
    }
    if history.initial_flux:
        arrays["initial_flux"] = np.asarray(history.initial_flux, dtype=np.float64)
    if history.grad_norm_epoch:
        arrays["grad_norm_epoch"] = np.asarray(history.grad_norm_epoch, dtype=np.int64)
        arrays["grad_norm_stage"] = np.asarray(history.grad_norm_stage)
        for name, values in history.grad_norms.items():
            arrays[f"grad_norm_{name}"] = np.asarray(values, dtype=np.float64)
    if history.learning_rate:
        arrays["learning_rate"] = np.asarray(history.learning_rate, dtype=np.float64)
        arrays["parameter_grad_norm"] = np.asarray(history.parameter_grad_norm, dtype=np.float64)
    return arrays


def _train_lbfgs(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    history: TransientHistory,
    steps: int,
    log_every: int,
    best_loss: float,
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
    best_index: int,
    best_stage: str,
    include_initial_flux: bool,
    include_initial: bool,
    log_gradient_norms: bool,
    parameters: list[torch.nn.Parameter],
    record_optimizer: bool,
) -> tuple[float, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]], int, str]:
    optimizer = torch.optim.LBFGS(
        parameters,
        lr=1.0,
        max_iter=20,
        history_size=50,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        components = compute_transient_losses(
            model_layer_1,
            model_layer_2,
            batch,
            problem,
            include_initial_flux=include_initial_flux,
            include_initial=include_initial,
        )
        loss = components.weighted(weights)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss inside LBFGS")
        loss.backward()
        if record_optimizer:
            square = 0.0
            for parameter in parameters:
                if parameter.grad is not None:
                    square += float(parameter.grad.detach().square().sum())
            closure.last_grad_norm = math.sqrt(square)  # type: ignore[attr-defined]
        closure.last_components = components  # type: ignore[attr-defined]
        return loss

    for step in range(steps):
        if log_gradient_norms and (step % log_every == 0 or step == steps - 1):
            _record_gradient_norms(
                history,
                model_layer_1,
                model_layer_2,
                batch,
                problem,
                weights,
                parameters,
                include_initial_flux,
                include_initial,
                step,
                "lbfgs",
            )
        loss = optimizer.step(closure)
        if loss is None:
            break
        components: TransientTwoLayerLosses = closure.last_components  # type: ignore[attr-defined]
        _record(history, loss, components, "lbfgs")
        if record_optimizer:
            history.learning_rate.append(1.0)
            history.parameter_grad_norm.append(float(getattr(closure, "last_grad_norm", math.nan)))
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = len(history.total) - 1
            best_stage = "lbfgs"
        if step % log_every == 0 or step == steps - 1:
            _log("lbfgs", step, history, 1.0)
            _print_weighted(components.logged_values(), weights)
    return best_loss, best_state, best_index, best_stage


def _warn_if_physics_hits_floor(report: WeightReport) -> None:
    if not report.components_on_floor:
        return
    print(
        "ВНИМАНИЕ: веса стоят на нижней отсечке "
        f"{report.weight_floor:.3g}: {', '.join(report.components_on_floor)}. "
        f"Сырые веса: { {name: report.raw_weights[name] for name in report.components_on_floor} }. "
        "Компоненты не обнулены, но баланс уже не равен правилу 1/L_i.",
        flush=True,
    )


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _record(history: TransientHistory, loss: torch.Tensor, components: TransientTwoLayerLosses, stage: str) -> None:
    values = components.values()
    history.total.append(float(loss.detach()))
    history.physics_1.append(values["physics_1"])
    history.physics_2.append(values["physics_2"])
    history.boundary.append(values["boundary"])
    history.initial.append(values["initial"])
    history.interface_temperature.append(values["interface_temperature"])
    history.interface_flux.append(values["interface_flux"])
    if components.track_initial_flux:
        history.initial_flux.append(float(components.initial_flux.detach()))
    history.stage.append(stage)


def _log(stage: str, epoch: int, history: TransientHistory, learning_rate: float) -> None:
    initial_flux = ""
    if history.initial_flux:
        initial_flux = f"  q0={history.initial_flux[-1]:.3e}"
    print(
        f"{stage} {epoch:5d}  total={history.total[-1]:.3e}  "
        f"p1={history.physics_1[-1]:.3e}  p2={history.physics_2[-1]:.3e}  "
        f"bc={history.boundary[-1]:.3e}  ic={history.initial[-1]:.3e}  "
        f"T={history.interface_temperature[-1]:.3e}  "
        f"flux={history.interface_flux[-1]:.3e}{initial_flux}  lr={learning_rate:.2e}",
        flush=True,
    )


def _print_weighted(losses: dict[str, float], weights: dict[str, float]) -> None:
    parts = [f"{name}={float(weights.get(name, 0.0)) * value:.3e}" for name, value in losses.items()]
    print("взвешенные вклады: " + "  ".join(parts), flush=True)


def _record_gradient_norms(
    history: TransientHistory,
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    parameters: list[torch.nn.Parameter],
    include_initial_flux: bool,
    include_initial: bool,
    epoch: int,
    stage: str,
) -> None:
    """Нормы градиента по компонентам на отдельном проходе.

    Этот проход не пишет ``.grad`` и не входит в шаг оптимизатора, поэтому
    при выключенном флаге цикл эксперимента 4 не меняется, а при включённом
    не сдвигает обновление весов.
    """
    components = compute_transient_losses(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        include_initial_flux=include_initial_flux,
        include_initial=include_initial,
    )
    norms = _component_gradient_norms(components, weights, parameters)
    history.grad_norm_epoch.append(int(epoch))
    history.grad_norm_stage.append(stage)
    for name, value in norms.items():
        history.grad_norms.setdefault(name, []).append(value)


def _component_gradient_norms(
    components: TransientTwoLayerLosses,
    weights: dict[str, float],
    parameters: list[torch.nn.Parameter],
) -> dict[str, float]:
    active = [parameter for parameter in parameters if parameter.requires_grad]
    norms: dict[str, float] = {}
    for name, tensor in components.tensors().items():
        weight = float(weights.get(name, 0.0))
        if weight == 0.0 or not tensor.requires_grad:
            norms[name] = 0.0
            continue
        grads = torch.autograd.grad(weight * tensor, active, retain_graph=True, allow_unused=True)
        square = 0.0
        for grad in grads:
            if grad is not None:
                square += float(grad.detach().square().sum())
        norms[name] = math.sqrt(square)
    return norms
