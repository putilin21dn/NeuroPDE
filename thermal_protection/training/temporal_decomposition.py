"""Совместное и последовательное обучение четырёх сетей.

Веса фиксируются до цикла. Лучший checkpoint — состояние с наименьшей
взвешенной потерей. В последовательном режиме поздняя фаза не двигает ранние
сети: их температура на разрезе заранее отделена от графа.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.temporal_segments import DecompositionCollocation
from thermal_protection.losses.temporal_decomposition import (
    DecompositionLosses,
    DecompositionWeightReport,
    balance_decomposition_weights,
    compute_early_losses,
    compute_joint_losses,
    compute_late_losses,
    frozen_cut_targets,
)
from thermal_protection.models.temporal import TemporalDecomposition
from thermal_protection.physics.multilayer import TwoLayerTransient


@dataclass
class DecompositionHistory:
    total: list[float] = field(default_factory=list)
    components: dict[str, list[float]] = field(default_factory=dict)
    stage: list[str] = field(default_factory=list)

    def append(self, loss: torch.Tensor, parts: DecompositionLosses, stage: str) -> None:
        self.total.append(float(loss.detach()))
        self.stage.append(stage)
        values = parts.floats()
        length = len(self.total)
        for name, value in values.items():
            series = self.components.setdefault(name, [])
            if len(series) < length - 1:
                series.extend([float("nan")] * (length - 1 - len(series)))
            series.append(value)
        for series in self.components.values():
            if len(series) < length:
                series.append(float("nan"))


@dataclass
class DecompositionTrainResult:
    history: DecompositionHistory
    weight_reports: dict[str, DecompositionWeightReport]
    weights_used: dict[str, dict[str, float]]
    best_state: dict[str, dict[str, torch.Tensor]]
    best_stage: str
    best_index: int
    opening_losses: dict[str, float]
    final_losses: dict[str, float]
    gradient_norms_first_step: dict[str, float]
    early_frozen_during_late: bool
    variant: str


def train_joint(
    model: TemporalDecomposition,
    batch: DecompositionCollocation,
    problem: TwoLayerTransient,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
    match_time_derivative: bool = False,
) -> DecompositionTrainResult:
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    model.train()
    opening = _joint(model, batch, problem, match_time_derivative)
    report = balance_decomposition_weights(opening)
    _announce("совместное обучение", opening, report)
    history = DecompositionHistory()
    parameters = [parameter for network in model.named_networks().values() for parameter in network.parameters()]
    best_loss, best_state, best_index, best_stage, first_norms = _adam_phase(
        parameters,
        history,
        lambda: _joint(model, batch, problem, match_time_derivative),
        report.weights,
        model,
        adam_epochs,
        adam_lr,
        log_every,
        "adam",
        {},
    )
    if lbfgs_steps > 0:
        best_loss, best_state, best_index, best_stage = _lbfgs_phase(
            parameters,
            history,
            lambda: _joint(model, batch, problem, match_time_derivative),
            report.weights,
            model,
            lbfgs_steps,
            log_every,
            "lbfgs",
            best_loss,
            best_state,
            best_index,
            best_stage,
        )
    _restore(model, best_state)
    final = _joint(model, batch, problem, match_time_derivative).floats()
    print(f"невязки лучшего checkpoint: {final}", flush=True)
    return DecompositionTrainResult(
        history=history,
        weight_reports={"joint": report},
        weights_used={"joint": dict(report.weights)},
        best_state=best_state,
        best_stage=best_stage,
        best_index=best_index,
        opening_losses=opening.floats(),
        final_losses=final,
        gradient_norms_first_step=first_norms,
        early_frozen_during_late=False,
        variant="joint",
    )


def train_sequential(
    model: TemporalDecomposition,
    batch: DecompositionCollocation,
    problem: TwoLayerTransient,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
    match_time_derivative: bool = False,
) -> DecompositionTrainResult:
    """Сначала ранние сети, затем поздние при замороженном разрезе.

    Число шагов каждой фазы равно ``adam_epochs`` и ``lbfgs_steps``, поэтому
    каждая сеть получает столько же обновлений, сколько при совместном обучении.
    """
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    model.train()
    opening_early = compute_early_losses(model.early_layer_1, model.early_layer_2, batch, problem)
    early_report = balance_decomposition_weights(opening_early)
    _announce("ранняя фаза", opening_early, early_report)
    history = DecompositionHistory()
    early_parameters = model.early_parameters()
    _best_loss, early_state, _early_index, early_stage, early_norms = _adam_phase(
        early_parameters,
        history,
        lambda: compute_early_losses(model.early_layer_1, model.early_layer_2, batch, problem),
        early_report.weights,
        model,
        adam_epochs,
        adam_lr,
        log_every,
        "early-adam",
        {},
    )
    if lbfgs_steps > 0:
        _best_loss, early_state, _early_index, early_stage = _lbfgs_phase(
            early_parameters,
            history,
            lambda: compute_early_losses(model.early_layer_1, model.early_layer_2, batch, problem),
            early_report.weights,
            model,
            lbfgs_steps,
            log_every,
            "early-lbfgs",
            _best_loss,
            early_state,
            _early_index,
            early_stage,
        )
    _restore(model, early_state)
    for parameter in model.early_parameters():
        parameter.requires_grad_(False)
    target_1, target_2 = frozen_cut_targets(model.early_layer_1, model.early_layer_2, batch)
    before_late = _clone_state(model)
    opening_late = compute_late_losses(
        model.late_layer_1,
        model.late_layer_2,
        batch,
        problem,
        target_1,
        target_2,
        match_time_derivative=match_time_derivative,
        early_layer_1=model.early_layer_1,
        early_layer_2=model.early_layer_2,
    )
    late_report = balance_decomposition_weights(opening_late)
    _announce("поздняя фаза", opening_late, late_report)
    late_parameters = model.late_parameters()

    def late_closure() -> DecompositionLosses:
        return compute_late_losses(
            model.late_layer_1,
            model.late_layer_2,
            batch,
            problem,
            target_1,
            target_2,
            match_time_derivative=match_time_derivative,
            early_layer_1=model.early_layer_1,
            early_layer_2=model.early_layer_2,
        )

    late_loss, late_state, late_index, late_stage, late_norms = _adam_phase(
        late_parameters,
        history,
        late_closure,
        late_report.weights,
        model,
        adam_epochs,
        adam_lr,
        log_every,
        "late-adam",
        {},
    )
    if lbfgs_steps > 0:
        late_loss, late_state, late_index, late_stage = _lbfgs_phase(
            late_parameters,
            history,
            late_closure,
            late_report.weights,
            model,
            lbfgs_steps,
            log_every,
            "late-lbfgs",
            late_loss,
            late_state,
            late_index,
            late_stage,
        )
    _restore(model, late_state)
    for name in ("early_layer_1", "early_layer_2"):
        for key, value in before_late[name].items():
            current = model.named_networks()[name].state_dict()[key]
            if not torch.equal(current.detach().cpu(), value):
                raise RuntimeError(f"early network changed during the late phase: {name}.{key}")
    for parameter in model.early_parameters():
        parameter.requires_grad_(True)
    final = late_closure().floats()
    print(f"невязки позднего checkpoint: {final}", flush=True)
    first_norms = {f"early:{name}": value for name, value in early_norms.items()}
    first_norms.update({f"late:{name}": value for name, value in late_norms.items()})
    return DecompositionTrainResult(
        history=history,
        weight_reports={"early": early_report, "late": late_report},
        weights_used={"early": dict(early_report.weights), "late": dict(late_report.weights)},
        best_state=_clone_state(model),
        best_stage=f"{early_stage}+{late_stage}",
        best_index=late_index,
        opening_losses={**opening_early.floats(), **opening_late.floats()},
        final_losses=final,
        gradient_norms_first_step=first_norms,
        early_frozen_during_late=True,
        variant="sequential",
    )


def history_arrays(history: DecompositionHistory) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "total": np.asarray(history.total, dtype=np.float64),
        "stage": np.asarray(history.stage),
    }
    for name, values in history.components.items():
        arrays[name] = np.asarray(values, dtype=np.float64)
    return arrays


def _joint(
    model: TemporalDecomposition,
    batch: DecompositionCollocation,
    problem: TwoLayerTransient,
    match_time_derivative: bool,
) -> DecompositionLosses:
    return compute_joint_losses(
        model.early_layer_1,
        model.early_layer_2,
        model.late_layer_1,
        model.late_layer_2,
        batch,
        problem,
        match_time_derivative=match_time_derivative,
    )


def _adam_phase(
    parameters: list[nn.Parameter],
    history: DecompositionHistory,
    closure_factory,
    weights: dict[str, float],
    model: TemporalDecomposition,
    epochs: int,
    learning_rate: float,
    log_every: int,
    stage: str,
    best_state: dict[str, dict[str, torch.Tensor]],
) -> tuple[float, dict[str, dict[str, torch.Tensor]], int, str, dict[str, float]]:
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(log_every, 1),
    )
    best_loss = float("inf")
    best_index = -1
    best_stage = stage
    first_norms: dict[str, float] = {}
    model.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        parts = closure_factory()
        loss = parts.weighted(weights)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at {stage} epoch {epoch}")
        loss.backward()
        if epoch == 0:
            first_norms = _gradient_norms(model)
            _require_phase_gradients(stage, first_norms)
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.detach())
        history.append(loss, parts, stage)
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = _clone_state(model)
            best_index = len(history.total) - 1
            best_stage = stage
        if epoch % log_every == 0 or epoch == epochs - 1:
            _log(stage, epoch, history, optimizer.param_groups[0]["lr"])
    return best_loss, best_state, best_index, best_stage, first_norms


def _lbfgs_phase(
    parameters: list[nn.Parameter],
    history: DecompositionHistory,
    closure_factory,
    weights: dict[str, float],
    model: TemporalDecomposition,
    steps: int,
    log_every: int,
    stage: str,
    best_loss: float,
    best_state: dict[str, dict[str, torch.Tensor]],
    best_index: int,
    best_stage: str,
) -> tuple[float, dict[str, dict[str, torch.Tensor]], int, str]:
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
        parts = closure_factory()
        loss = parts.weighted(weights)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss inside {stage}")
        loss.backward()
        closure.last_parts = parts  # type: ignore[attr-defined]
        return loss

    for step in range(steps):
        loss = optimizer.step(closure)
        if loss is None:
            break
        parts: DecompositionLosses = closure.last_parts  # type: ignore[attr-defined]
        history.append(loss, parts, stage)
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = _clone_state(model)
            best_index = len(history.total) - 1
            best_stage = stage
        if step % log_every == 0 or step == steps - 1:
            _log(stage, step, history, 1.0)
    return best_loss, best_state, best_index, best_stage


def _gradient_norms(model: TemporalDecomposition) -> dict[str, float]:
    norms: dict[str, float] = {}
    for name, network in model.named_networks().items():
        square = 0.0
        for parameter in network.parameters():
            if parameter.grad is not None:
                square += float(parameter.grad.detach().square().sum())
        norms[name] = math.sqrt(square)
    return norms


def _require_phase_gradients(stage: str, norms: dict[str, float]) -> None:
    if stage.startswith("late"):
        required = ("late_layer_1", "late_layer_2")
        forbidden = ("early_layer_1", "early_layer_2")
    elif stage.startswith("early"):
        required = ("early_layer_1", "early_layer_2")
        forbidden = ("late_layer_1", "late_layer_2")
    else:
        required = ("early_layer_1", "early_layer_2", "late_layer_1", "late_layer_2")
        forbidden = ()
    missing = [name for name in required if norms.get(name, 0.0) <= 0.0]
    if missing:
        raise RuntimeError(f"{stage} did not differentiate {missing}; norms={norms}")
    leaked = [name for name in forbidden if norms.get(name, 0.0) > 0.0]
    if leaked:
        raise RuntimeError(f"{stage} differentiated frozen networks {leaked}; norms={norms}")
    print(f"нормы градиента на первом шаге {stage}: {norms}", flush=True)


def _announce(title: str, opening: DecompositionLosses, report: DecompositionWeightReport) -> None:
    print(f"{title}: исходные невязки {opening.floats()}", flush=True)
    print(f"{title}: веса {report.weights}", flush=True)
    if report.components_on_floor:
        print(
            f"{title}: нижняя отсечка {report.weight_floor:.3g} у {', '.join(report.components_on_floor)}",
            flush=True,
        )


def _log(stage: str, epoch: int, history: DecompositionHistory, learning_rate: float) -> None:
    print(f"{stage} {epoch:5d}  total={history.total[-1]:.3e}  lr={learning_rate:.2e}", flush=True)


def _clone_state(model: TemporalDecomposition) -> dict[str, dict[str, torch.Tensor]]:
    return {
        name: {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        for name, network in model.named_networks().items()
    }


def _restore(model: TemporalDecomposition, state: dict[str, dict[str, torch.Tensor]]) -> None:
    for name, network in model.named_networks().items():
        if name in state:
            network.load_state_dict(state[name])
