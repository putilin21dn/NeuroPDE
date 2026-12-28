"""Adam и LBFGS для интегральной и гибридной постановок.

Веса не меняются по ходу цикла и не являются параметрами. В checkpoint
попадает состояние с наименьшей взвешенной потерей.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.control_volumes import ControlVolumes
from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.losses.conservative import (
    ConservativeLosses,
    compute_conservative_losses,
    resolve_weights,
)
from thermal_protection.physics.multilayer import TwoLayerTransient


@dataclass
class ConservativeHistory:
    total: list[float] = field(default_factory=list)
    weak: list[float] = field(default_factory=list)
    weak_1: list[float] = field(default_factory=list)
    weak_2: list[float] = field(default_factory=list)
    strong: list[float] = field(default_factory=list)
    strong_1: list[float] = field(default_factory=list)
    strong_2: list[float] = field(default_factory=list)
    boundary: list[float] = field(default_factory=list)
    interface_temperature: list[float] = field(default_factory=list)
    interface_flux: list[float] = field(default_factory=list)
    stage: list[str] = field(default_factory=list)
    loss_evaluations: int = 0


@dataclass
class ConservativeTrainResult:
    history: ConservativeHistory
    weight_report: dict[str, object]
    weights_used: dict[str, float]
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
    best_index: int
    best_stage: str
    final_losses: dict[str, float]
    opening_losses: dict[str, float]
    loss_evaluations: int


def train_conservative(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    volumes: ControlVolumes,
    problem: TwoLayerTransient,
    nodes: torch.Tensor,
    weights_quad: torch.Tensor,
    *,
    weak_fraction: float,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
) -> ConservativeTrainResult:
    """Обучить пару сетей.

    ``weak_fraction = 1`` выключает точечную невязку. ``weak_fraction = 0``
    выключает интегральный член и оставляет обычную сильную форму.
    """
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    if not math.isfinite(adam_lr) or adam_lr <= 0.0:
        raise ValueError("adam_lr must be positive")
    if not math.isfinite(weak_fraction) or weak_fraction < 0.0 or weak_fraction > 1.0:
        raise ValueError("weak_fraction must lie in [0, 1]")
    include_strong_graph = weak_fraction < 1.0
    include_weak_graph = weak_fraction > 0.0
    model_layer_1.train()
    model_layer_2.train()
    opening = compute_conservative_losses(
        model_layer_1,
        model_layer_2,
        batch,
        volumes,
        problem,
        nodes,
        weights_quad,
        include_strong_graph=False,
        include_weak_graph=False,
    )
    logged_opening = opening.logged()
    report = resolve_weights(
        {
            "weak": logged_opening["weak"],
            "strong": logged_opening["strong"],
            "boundary": logged_opening["boundary"],
            "interface_temperature": logged_opening["interface_temperature"],
            "interface_flux": logged_opening["interface_flux"],
        },
        weak_fraction,
    )
    weights = {name: float(value) for name, value in report["weights"].items()}
    print(f"исходные компоненты: {logged_opening}", flush=True)
    print(f"веса до деления бюджета: {report['balanced_weights']}", flush=True)
    print(f"веса обучения: {weights}", flush=True)
    print(f"взвешенные вклады на старте: {report['initial_weighted']}", flush=True)

    history = ConservativeHistory()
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
        optimizer.zero_grad(set_to_none=True)
        components = _forward_losses(
            model_layer_1,
            model_layer_2,
            batch,
            volumes,
            problem,
            nodes,
            weights_quad,
            include_strong_graph,
            include_weak_graph,
            history,
        )
        _require_finite(components, f"adam epoch {epoch}")
        loss = components.total(weights)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at adam epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.detach())
        _record(history, loss, components, "adam")
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = len(history.total) - 1
            best_stage = "adam"
        if epoch % log_every == 0 or epoch == adam_epochs - 1:
            _log("adam", epoch, history, optimizer.param_groups[0]["lr"], weights)

    model_layer_1.load_state_dict(best_state[0])
    model_layer_2.load_state_dict(best_state[1])
    if lbfgs_steps > 0:
        best_loss, best_state, best_index, best_stage = _train_lbfgs(
            model_layer_1,
            model_layer_2,
            batch,
            volumes,
            problem,
            nodes,
            weights_quad,
            weights,
            include_strong_graph,
            include_weak_graph,
            history,
            parameters,
            lbfgs_steps,
            log_every,
            best_loss,
            best_state,
            best_index,
            best_stage,
        )

    model_layer_1.load_state_dict(best_state[0])
    model_layer_2.load_state_dict(best_state[1])
    final = compute_conservative_losses(
        model_layer_1,
        model_layer_2,
        batch,
        volumes,
        problem,
        nodes,
        weights_quad,
        include_strong_graph=False,
        include_weak_graph=False,
    )
    history.loss_evaluations += 1
    final_losses = final.logged()
    print(f"невязки лучшего checkpoint: {final_losses}", flush=True)
    return ConservativeTrainResult(
        history=history,
        weight_report=report,
        weights_used=weights,
        best_state=best_state,
        best_index=best_index,
        best_stage=best_stage,
        final_losses=final_losses,
        opening_losses=logged_opening,
        loss_evaluations=history.loss_evaluations,
    )


def history_arrays(history: ConservativeHistory) -> dict[str, np.ndarray]:
    return {
        "total": np.asarray(history.total, dtype=np.float64),
        "weak": np.asarray(history.weak, dtype=np.float64),
        "weak_1": np.asarray(history.weak_1, dtype=np.float64),
        "weak_2": np.asarray(history.weak_2, dtype=np.float64),
        "strong": np.asarray(history.strong, dtype=np.float64),
        "strong_1": np.asarray(history.strong_1, dtype=np.float64),
        "strong_2": np.asarray(history.strong_2, dtype=np.float64),
        "boundary": np.asarray(history.boundary, dtype=np.float64),
        "interface_temperature": np.asarray(history.interface_temperature, dtype=np.float64),
        "interface_flux": np.asarray(history.interface_flux, dtype=np.float64),
        "stage": np.asarray(history.stage),
        "loss_evaluations": np.asarray([history.loss_evaluations], dtype=np.int64),
    }


def _train_lbfgs(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    volumes: ControlVolumes,
    problem: TwoLayerTransient,
    nodes: torch.Tensor,
    weights_quad: torch.Tensor,
    weights: dict[str, float],
    include_strong_graph: bool,
    include_weak_graph: bool,
    history: ConservativeHistory,
    parameters: list[torch.nn.Parameter],
    steps: int,
    log_every: int,
    best_loss: float,
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
    best_index: int,
    best_stage: str,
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
        components = _forward_losses(
            model_layer_1,
            model_layer_2,
            batch,
            volumes,
            problem,
            nodes,
            weights_quad,
            include_strong_graph,
            include_weak_graph,
            history,
        )
        _require_finite(components, "LBFGS")
        loss = components.total(weights)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss inside LBFGS")
        loss.backward()
        closure.last_components = components  # type: ignore[attr-defined]
        return loss

    for step in range(steps):
        loss = optimizer.step(closure)
        if loss is None:
            break
        components: ConservativeLosses = closure.last_components  # type: ignore[attr-defined]
        _record(history, loss, components, "lbfgs")
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = len(history.total) - 1
            best_stage = "lbfgs"
        if step % log_every == 0 or step == steps - 1:
            _log("lbfgs", step, history, 1.0, weights)
    return best_loss, best_state, best_index, best_stage


def _forward_losses(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    volumes: ControlVolumes,
    problem: TwoLayerTransient,
    nodes: torch.Tensor,
    weights_quad: torch.Tensor,
    include_strong_graph: bool,
    include_weak_graph: bool,
    history: ConservativeHistory,
) -> ConservativeLosses:
    history.loss_evaluations += 1
    return compute_conservative_losses(
        model_layer_1,
        model_layer_2,
        batch,
        volumes,
        problem,
        nodes,
        weights_quad,
        include_strong_graph=include_strong_graph,
        include_weak_graph=include_weak_graph,
    )


def _require_finite(components: ConservativeLosses, where: str) -> None:
    logged = components.logged()
    bad = [name for name, value in logged.items() if not math.isfinite(value)]
    if bad:
        raise RuntimeError(f"non-finite loss components at {where}: {bad} values={logged}")


def _record(history: ConservativeHistory, loss: torch.Tensor, components: ConservativeLosses, stage: str) -> None:
    values = components.logged()
    history.total.append(float(loss.detach()))
    history.weak.append(values["weak"])
    history.weak_1.append(values["weak_1"])
    history.weak_2.append(values["weak_2"])
    history.strong.append(values["strong"])
    history.strong_1.append(values["strong_1"])
    history.strong_2.append(values["strong_2"])
    history.boundary.append(values["boundary"])
    history.interface_temperature.append(values["interface_temperature"])
    history.interface_flux.append(values["interface_flux"])
    history.stage.append(stage)


def _log(stage: str, epoch: int, history: ConservativeHistory, learning_rate: float, weights: dict[str, float]) -> None:
    print(
        f"{stage} {epoch:5d}  total={history.total[-1]:.3e}  "
        f"weak={history.weak[-1]:.3e}  strong={history.strong[-1]:.3e}  "
        f"bc={history.boundary[-1]:.3e}  "
        f"T={history.interface_temperature[-1]:.3e}  "
        f"q={history.interface_flux[-1]:.3e}  lr={learning_rate:.2e}",
        flush=True,
    )
    parts = (
        ("weak", history.weak[-1]),
        ("strong", history.strong[-1]),
        ("boundary", history.boundary[-1]),
        ("interface_temperature", history.interface_temperature[-1]),
        ("interface_flux", history.interface_flux[-1]),
    )
    text = "  ".join(f"{name}={weights[name] * value:.3e}" for name, value in parts)
    print(f"взвешенные вклады: {text}", flush=True)


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
