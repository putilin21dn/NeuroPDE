"""Совместное обучение двух стационарных сетей."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.two_layer import TwoLayerCollocation
from thermal_protection.losses.two_layer import TwoLayerLosses, balance_two_layer_weights, compute_two_layer_losses
from thermal_protection.physics.multilayer import TwoLayerSteady


@dataclass
class TwoLayerHistory:
    total: list[float] = field(default_factory=list)
    physics_1: list[float] = field(default_factory=list)
    physics_2: list[float] = field(default_factory=list)
    boundary: list[float] = field(default_factory=list)
    interface_temperature: list[float] = field(default_factory=list)
    interface_flux: list[float] = field(default_factory=list)
    stage: list[str] = field(default_factory=list)


def train_two_layer_steady(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TwoLayerCollocation,
    problem: TwoLayerSteady,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
) -> tuple[TwoLayerHistory, dict[str, float]]:
    """Обучить обе сети одним оптимизатором и вернуть веса компонент."""
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    model_layer_1.train()
    model_layer_2.train()
    weights = balance_two_layer_weights(compute_two_layer_losses(model_layer_1, model_layer_2, batch, problem))
    _zero_gradients(model_layer_1, model_layer_2)
    history = TwoLayerHistory()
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

    for epoch in range(adam_epochs):
        optimizer.zero_grad(set_to_none=True)
        components = compute_two_layer_losses(model_layer_1, model_layer_2, batch, problem)
        loss = components.weighted(weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.detach())
        _record(history, loss, components, "adam")
        if history.total[-1] < best_loss:
            best_loss = history.total[-1]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
        if epoch % log_every == 0 or epoch == adam_epochs - 1:
            _log("adam", epoch, history, optimizer.param_groups[0]["lr"])

    model_layer_1.load_state_dict(best_state[0])
    model_layer_2.load_state_dict(best_state[1])
    if lbfgs_steps > 0:
        _train_lbfgs(
            model_layer_1,
            model_layer_2,
            batch,
            problem,
            weights,
            history,
            lbfgs_steps,
            log_every,
        )
    return history, weights


def _train_lbfgs(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TwoLayerCollocation,
    problem: TwoLayerSteady,
    weights: dict[str, float],
    history: TwoLayerHistory,
    steps: int,
    log_every: int,
) -> None:
    parameters = list(model_layer_1.parameters()) + list(model_layer_2.parameters())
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
        components = compute_two_layer_losses(model_layer_1, model_layer_2, batch, problem)
        loss = components.weighted(weights)
        loss.backward()
        closure.last_components = components  # type: ignore[attr-defined]
        return loss

    for step in range(steps):
        loss = optimizer.step(closure)
        if loss is None:
            break
        components: TwoLayerLosses = closure.last_components  # type: ignore[attr-defined]
        _record(history, loss, components, "lbfgs")
        if step % log_every == 0 or step == steps - 1:
            _log("lbfgs", step, history, 1.0)


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _zero_gradients(model_layer_1: nn.Module, model_layer_2: nn.Module) -> None:
    model_layer_1.zero_grad(set_to_none=True)
    model_layer_2.zero_grad(set_to_none=True)


def _record(history: TwoLayerHistory, loss: torch.Tensor, components: TwoLayerLosses, stage: str) -> None:
    values = components.values()
    history.total.append(float(loss.detach()))
    history.physics_1.append(values["physics_1"])
    history.physics_2.append(values["physics_2"])
    history.boundary.append(values["boundary"])
    history.interface_temperature.append(values["interface_temperature"])
    history.interface_flux.append(values["interface_flux"])
    history.stage.append(stage)


def _log(stage: str, epoch: int, history: TwoLayerHistory, learning_rate: float) -> None:
    print(
        f"{stage} {epoch:5d}  total={history.total[-1]:.3e}  "
        f"p1={history.physics_1[-1]:.3e}  p2={history.physics_2[-1]:.3e}  "
        f"bc={history.boundary[-1]:.3e}  "
        f"T={history.interface_temperature[-1]:.3e}  "
        f"flux={history.interface_flux[-1]:.3e}  lr={learning_rate:.2e}",
        flush=True,
    )


def history_arrays(history: TwoLayerHistory) -> dict[str, np.ndarray]:
    return {
        "total": np.asarray(history.total),
        "physics_1": np.asarray(history.physics_1),
        "physics_2": np.asarray(history.physics_2),
        "boundary": np.asarray(history.boundary),
        "interface_temperature": np.asarray(history.interface_temperature),
        "interface_flux": np.asarray(history.interface_flux),
    }
