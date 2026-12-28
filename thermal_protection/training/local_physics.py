"""Продолжение E4.8 с добавленной локальной потерей.

Базовая коллокация и веса не меняются. Оптимизатор новый: в checkpoint нет
моментов Adam. Норма градиента пишется до обрезки. Поле конечных разностей
в обучение не передаётся.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from thermal_protection.collocation.local_band import LocalPoints, validate_local_points
from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.losses.local_physics import local_physics_loss, total_loss
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.physics.multilayer import TwoLayerTransient

CLIP_NORM = 1.0


@dataclass
class LocalContinuationHistory:
    total: list[float] = field(default_factory=list)
    base: list[float] = field(default_factory=list)
    local: list[float] = field(default_factory=list)
    local_weighted: list[float] = field(default_factory=list)
    physics_1: list[float] = field(default_factory=list)
    physics_2: list[float] = field(default_factory=list)
    boundary: list[float] = field(default_factory=list)
    interface_temperature: list[float] = field(default_factory=list)
    interface_flux: list[float] = field(default_factory=list)
    parameter_grad_norm: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    stage: list[str] = field(default_factory=list)

    def as_arrays(self) -> dict[str, object]:
        import numpy as np

        payload: dict[str, object] = {}
        for name, values in (
            ("total", self.total),
            ("base", self.base),
            ("local", self.local),
            ("local_weighted", self.local_weighted),
            ("physics_1", self.physics_1),
            ("physics_2", self.physics_2),
            ("boundary", self.boundary),
            ("interface_temperature", self.interface_temperature),
            ("interface_flux", self.interface_flux),
            ("parameter_grad_norm", self.parameter_grad_norm),
            ("learning_rate", self.learning_rate),
        ):
            payload[name] = np.asarray(values, dtype=np.float64)
        payload["stage"] = np.asarray(self.stage)
        return payload


@dataclass
class LocalContinuationResult:
    history: LocalContinuationHistory
    best_state: tuple[dict[str, Tensor], dict[str, Tensor]]
    final_state: tuple[dict[str, Tensor], dict[str, Tensor]]
    best_index: int
    best_stage: str
    best_total: float
    opening: dict[str, float]
    lambda_local: float
    weights: dict[str, float]
    finite: bool
    lbfgs_error: str | None = None


def train_local_continuation(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
    include_initial: bool = False,
) -> LocalContinuationResult:
    """Дообучить обе сети. Лучшим считается минимум ``L_base + λ L_local``.

    Индекс ``-1`` значит, что ни один шаг не улучшил старт и веса возвращены
    к checkpoint. ``include_initial=False`` повторяет жёсткое условие E4.8:
    начальная невязка в базовую потерю не входит.
    """
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    if lbfgs_steps < 0:
        raise ValueError("lbfgs_steps must be non-negative")
    if not math.isfinite(adam_lr) or adam_lr <= 0.0:
        raise ValueError("adam_lr must be finite and positive")
    if not math.isfinite(lambda_local) or lambda_local < 0.0:
        raise ValueError("lambda_local must be finite and non-negative")
    validate_local_points(points, problem)
    _reject_aliased_points(batch, points)
    model_layer_1.train()
    model_layer_2.train()
    parameters = [parameter for parameter in list(model_layer_1.parameters()) + list(model_layer_2.parameters()) if parameter.requires_grad]
    opening = _evaluate_terms(model_layer_1, model_layer_2, batch, points, problem, weights, lambda_local, include_initial)
    if not all(math.isfinite(value) for value in opening.values()):
        raise RuntimeError("opening loss is not finite")
    history = LocalContinuationHistory()
    best_total = opening["total"]
    best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
    best_index = -1
    best_stage = "checkpoint"
    optimizer = torch.optim.Adam(parameters, lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(log_every, 1),
    )
    for epoch in range(adam_epochs):
        step = _adam_step(
            model_layer_1,
            model_layer_2,
            batch,
            points,
            problem,
            weights,
            lambda_local,
            include_initial,
            parameters,
            optimizer,
            scheduler,
        )
        _append(history, step, "adam")
        if step["total"] < best_total:
            best_total = step["total"]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = epoch
            best_stage = "adam"
        if epoch % log_every == 0 or epoch == adam_epochs - 1:
            print(
                f"adam {epoch}: total {step['total']:.6e}, base {step['base']:.6e}, "
                f"local {step['local']:.6e}, grad {step['parameter_grad_norm']:.3e}, lr {step['learning_rate']:.3e}",
                flush=True,
            )
    lbfgs_error = None
    final_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
    if lbfgs_steps > 0:
        try:
            best_total, best_state, best_index, best_stage = _lbfgs_steps(
                model_layer_1,
                model_layer_2,
                batch,
                points,
                problem,
                weights,
                lambda_local,
                include_initial,
                parameters,
                history,
                lbfgs_steps,
                log_every,
                best_total,
                best_state,
                best_index,
                best_stage,
                adam_epochs,
            )
            final_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
        except RuntimeError as exc:
            text = str(exc).lower()
            if "line search" not in text and "non-finite" not in text and "nan" not in text:
                raise
            lbfgs_error = str(exc)
            print(f"LBFGS остановлен: {exc}", flush=True)
    model_layer_1.load_state_dict(best_state[0])
    model_layer_2.load_state_dict(best_state[1])
    finite = _history_finite(history)
    return LocalContinuationResult(
        history=history,
        best_state=best_state,
        final_state=final_state,
        best_index=best_index,
        best_stage=best_stage,
        best_total=best_total,
        opening=opening,
        lambda_local=float(lambda_local),
        weights={key: float(value) for key, value in weights.items()},
        finite=finite,
        lbfgs_error=lbfgs_error,
    )


def parameter_grad_norm(model_layer_1: nn.Module, model_layer_2: nn.Module, loss: Tensor) -> float:
    """Норма градиента по параметрам. Шага оптимизатора нет, градиент затем стирается."""
    parameters = [parameter for parameter in list(model_layer_1.parameters()) + list(model_layer_2.parameters()) if parameter.requires_grad]
    for parameter in parameters:
        parameter.grad = None
    if not bool(torch.isfinite(loss.detach())):
        raise RuntimeError("loss is not finite before backward")
    loss.backward()
    square = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise RuntimeError("parameter gradient is not finite")
        square += float(parameter.grad.detach().square().sum())
    for parameter in parameters:
        parameter.grad = None
    norm = math.sqrt(square)
    if not math.isfinite(norm):
        raise RuntimeError("gradient norm is not finite")
    return norm


def max_state_gap(left: dict[str, Tensor], right: dict[str, Tensor]) -> float:
    """Максимальный модуль разности одноимённых плавающих тензоров."""
    if set(left) != set(right):
        raise KeyError("state dicts do not have the same keys")
    gap = 0.0
    seen = False
    for key, value in left.items():
        other = right[key]
        if not torch.is_tensor(value) or not value.dtype.is_floating_point:
            continue
        seen = True
        gap = max(gap, float((value.detach().cpu() - other.detach().cpu()).abs().max()))
    if not seen:
        raise RuntimeError("state dicts have no floating tensors")
    return gap


def state_fingerprint(state: dict[str, Tensor]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if not torch.is_tensor(value) or not value.dtype.is_floating_point:
            continue
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _evaluate_terms(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    include_initial: bool,
) -> dict[str, float]:
    components = compute_transient_losses(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        include_initial=include_initial,
    )
    local = local_physics_loss(model_layer_1, model_layer_2, points, problem)
    total = total_loss(components, weights, local, lambda_local)
    base = components.weighted(weights)
    values = components.values()
    return {
        "total": float(total.detach()),
        "base": float(base.detach()),
        "local": float(local.detach()),
        "local_weighted": float(lambda_local) * float(local.detach()),
        "physics_1": values["physics_1"],
        "physics_2": values["physics_2"],
        "boundary": values["boundary"],
        "interface_temperature": values["interface_temperature"],
        "interface_flux": values["interface_flux"],
    }


def _adam_step(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    include_initial: bool,
    parameters: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    components = compute_transient_losses(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        include_initial=include_initial,
    )
    local = local_physics_loss(model_layer_1, model_layer_2, points, problem)
    loss = total_loss(components, weights, local, lambda_local)
    values = components.values()
    local_value = float(local.detach())
    base_value = float(components.weighted(weights).detach())
    total_value = float(loss.detach())
    loss.backward()
    _raise_if_grad_nonfinite(parameters)
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=CLIP_NORM)
    learning_rate = float(optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step(loss.detach())
    return {
        "total": total_value,
        "base": base_value,
        "local": local_value,
        "local_weighted": float(lambda_local) * local_value,
        "physics_1": values["physics_1"],
        "physics_2": values["physics_2"],
        "boundary": values["boundary"],
        "interface_temperature": values["interface_temperature"],
        "interface_flux": values["interface_flux"],
        "parameter_grad_norm": float(grad_norm.detach()),
        "learning_rate": learning_rate,
    }


def _lbfgs_steps(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    include_initial: bool,
    parameters: list[nn.Parameter],
    history: LocalContinuationHistory,
    steps: int,
    log_every: int,
    best_total: float,
    best_state: tuple[dict[str, Tensor], dict[str, Tensor]],
    best_index: int,
    best_stage: str,
    adam_epochs: int,
) -> tuple[float, tuple[dict[str, Tensor], dict[str, Tensor]], int, str]:
    optimizer = torch.optim.LBFGS(
        parameters,
        lr=1.0,
        max_iter=20,
        history_size=50,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        components = compute_transient_losses(
            model_layer_1,
            model_layer_2,
            batch,
            problem,
            include_initial=include_initial,
        )
        local = local_physics_loss(model_layer_1, model_layer_2, points, problem)
        loss = total_loss(components, weights, local, lambda_local)
        loss.backward()
        _raise_if_grad_nonfinite(parameters)
        square = 0.0
        for parameter in parameters:
            if parameter.grad is not None:
                square += float(parameter.grad.detach().square().sum())
        closure.last_grad_norm = math.sqrt(square)  # type: ignore[attr-defined]
        closure.last_components = components  # type: ignore[attr-defined]
        closure.last_local = local  # type: ignore[attr-defined]
        return loss

    for step in range(steps):
        loss = optimizer.step(closure)
        if loss is None or not bool(torch.isfinite(loss.detach())):
            raise RuntimeError(f"non-finite LBFGS loss at step {step}")
        components = closure.last_components  # type: ignore[attr-defined]
        local = closure.last_local  # type: ignore[attr-defined]
        values = components.values()
        recorded = {
            "total": float(loss.detach()),
            "base": float(components.weighted(weights).detach()),
            "local": float(local.detach()),
            "local_weighted": float(lambda_local) * float(local.detach()),
            "physics_1": values["physics_1"],
            "physics_2": values["physics_2"],
            "boundary": values["boundary"],
            "interface_temperature": values["interface_temperature"],
            "interface_flux": values["interface_flux"],
            "parameter_grad_norm": float(closure.last_grad_norm),  # type: ignore[attr-defined]
            "learning_rate": 1.0,
        }
        _append(history, recorded, "lbfgs")
        if recorded["total"] < best_total:
            best_total = recorded["total"]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = adam_epochs + step
            best_stage = "lbfgs"
        if step % log_every == 0 or step == steps - 1:
            print(
                f"lbfgs {step}: total {recorded['total']:.6e}, base {recorded['base']:.6e}, local {recorded['local']:.6e}",
                flush=True,
            )
    return best_total, best_state, best_index, best_stage


def _append(history: LocalContinuationHistory, step: dict[str, float], stage: str) -> None:
    for name in (
        "total",
        "base",
        "local",
        "local_weighted",
        "physics_1",
        "physics_2",
        "boundary",
        "interface_temperature",
        "interface_flux",
        "parameter_grad_norm",
        "learning_rate",
    ):
        value = float(step[name])
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite history value {name}")
        getattr(history, name).append(value)
    history.stage.append(stage)


def _history_finite(history: LocalContinuationHistory) -> bool:
    rows = (
        history.total,
        history.base,
        history.local,
        history.parameter_grad_norm,
    )
    return all(math.isfinite(value) for row in rows for value in row)


def _raise_if_grad_nonfinite(parameters: list[nn.Parameter]) -> None:
    for parameter in parameters:
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            raise RuntimeError("parameter gradient is not finite")


def _reject_aliased_points(batch: TransientTwoLayerCollocation, points: LocalPoints) -> None:
    base_ids = {
        batch.x_interior_1.data_ptr(),
        batch.t_interior_1.data_ptr(),
        batch.x_interior_2.data_ptr(),
        batch.t_interior_2.data_ptr(),
    }
    local_ids = {points.x_1.data_ptr(), points.t_1.data_ptr(), points.x_2.data_ptr(), points.t_2.data_ptr()}
    if base_ids & local_ids:
        raise RuntimeError("local points alias the base collocation batch")


def _clone_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
