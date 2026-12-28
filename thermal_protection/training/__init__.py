"""Цикл Adam и LBFGS для прямой задачи."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.sampling import CollocationBatch
from thermal_protection.losses.heat import ComponentLosses, HeatProblem, balance_weights, compute_components


@dataclass
class TrainHistory:
    total: list[float] = field(default_factory=list)
    physics: list[float] = field(default_factory=list)
    boundary: list[float] = field(default_factory=list)
    initial: list[float] = field(default_factory=list)
    stage: list[str] = field(default_factory=list)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_heat_model(
    model: nn.Module,
    batch: CollocationBatch,
    problem: HeatProblem,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
) -> tuple[TrainHistory, dict[str, float]]:
    """Обучить сеть и вернуть историю вместе с зафиксированными весами потерь."""
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    model.train()
    weights = balance_weights(compute_components(model, batch, problem))
    model.zero_grad(set_to_none=True)
    history = TrainHistory()

    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(log_every, 1),
    )
    best_loss = float("inf")
    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    for epoch in range(adam_epochs):
        optimizer.zero_grad(set_to_none=True)
        components = compute_components(model, batch, problem)
        loss = components.weighted(weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.detach())
        _record(history, loss, components, "adam")
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch % log_every == 0 or epoch == adam_epochs - 1:
            _log("adam", epoch, history, optimizer.param_groups[0]["lr"])

    model.load_state_dict(best_state)
    if lbfgs_steps > 0:
        _train_lbfgs(model, batch, problem, weights, history, lbfgs_steps, log_every)
    return history, weights


def _train_lbfgs(
    model: nn.Module,
    batch: CollocationBatch,
    problem: HeatProblem,
    weights: dict[str, float],
    history: TrainHistory,
    steps: int,
    log_every: int,
) -> None:
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,
        history_size=50,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        components = compute_components(model, batch, problem)
        loss = components.weighted(weights)
        loss.backward()
        closure.last_components = components  # type: ignore[attr-defined]
        return loss

    for step in range(steps):
        loss = optimizer.step(closure)
        components: ComponentLosses = closure.last_components  # type: ignore[attr-defined]
        _record(history, loss, components, "lbfgs")
        if step % log_every == 0 or step == steps - 1:
            _log("lbfgs", step, history, 1.0)


def _record(history: TrainHistory, loss: torch.Tensor, components: ComponentLosses, stage: str) -> None:
    values = components.values()
    history.total.append(float(loss.detach()))
    history.physics.append(values["physics"])
    history.boundary.append(values["boundary"])
    history.initial.append(values["initial"])
    history.stage.append(stage)


def _log(stage: str, epoch: int, history: TrainHistory, learning_rate: float) -> None:
    print(
        f"{stage} {epoch:5d}  total={history.total[-1]:.3e}  "
        f"physics={history.physics[-1]:.3e}  boundary={history.boundary[-1]:.3e}  "
        f"initial={history.initial[-1]:.3e}  lr={learning_rate:.2e}",
        flush=True,
    )
