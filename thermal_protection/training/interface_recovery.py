"""Дообучение E4.10 B дополнительными интерфейсными членами.

Базовая потеря — та же, что у E4.10: взвешенные члены E4.8 без начального
условия и локальная strong-form с замороженным λ. Новый Adam не читает
моменты предыдущего прогона: в checkpoint их нет. Норма градиента пишется
до обрезки. Поле конечных разностей в обучение не передаётся.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from thermal_protection.collocation.interface_times import InterfaceSample, validate_interface_sample
from thermal_protection.collocation.local_band import LocalPoints, validate_local_points
from thermal_protection.collocation.transient_two_layer import TransientTwoLayerCollocation
from thermal_protection.losses.interface_recovery import interface_penalties, recovery_total
from thermal_protection.losses.local_physics import local_physics_loss, total_loss
from thermal_protection.losses.transient_two_layer import compute_transient_losses
from thermal_protection.physics.multilayer import TwoLayerTransient

CLIP_NORM = 1.0


@dataclass
class RecoveryHistory:
    total: list[float] = field(default_factory=list)
    base: list[float] = field(default_factory=list)
    local: list[float] = field(default_factory=list)
    local_weighted: list[float] = field(default_factory=list)
    temperature: list[float] = field(default_factory=list)
    temperature_weighted: list[float] = field(default_factory=list)
    flux: list[float] = field(default_factory=list)
    flux_weighted: list[float] = field(default_factory=list)
    temperature_early: list[float] = field(default_factory=list)
    temperature_late: list[float] = field(default_factory=list)
    flux_early: list[float] = field(default_factory=list)
    flux_late: list[float] = field(default_factory=list)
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
        for name in _HISTORY_FLOATS:
            payload[name] = np.asarray(getattr(self, name), dtype=np.float64)
        payload["stage"] = np.asarray(self.stage)
        return payload


@dataclass
class RecoveryResult:
    history: RecoveryHistory
    best_state: tuple[dict[str, Tensor], dict[str, Tensor]]
    final_state: tuple[dict[str, Tensor], dict[str, Tensor]]
    best_index: int
    best_stage: str
    best_total: float
    opening: dict[str, float]
    lambda_temperature: float
    lambda_flux: float
    lambda_local: float
    weights: dict[str, float]
    finite: bool
    lbfgs_error: str | None = None


def train_interface_recovery(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    sample: InterfaceSample,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    lambda_temperature: float,
    lambda_flux: float,
    adam_epochs: int,
    adam_lr: float,
    lbfgs_steps: int,
    log_every: int,
    include_initial: bool = False,
) -> RecoveryResult:
    """Дообучить обе сети с одного и того же checkpoint.

    Лучшая точка — минимум ``L_base + λ_T L_T + λ_q L_q``, не последний шаг.
    Индекс ``-1`` значит, что шаг не улучшил старт и веса возвращены к checkpoint.
    """
    if adam_epochs < 1:
        raise ValueError("adam_epochs must be positive")
    if lbfgs_steps < 0:
        raise ValueError("lbfgs_steps must be non-negative")
    if not math.isfinite(adam_lr) or adam_lr <= 0.0:
        raise ValueError("adam_lr must be finite and positive")
    if lambda_temperature <= 0.0 and lambda_flux <= 0.0:
        raise ValueError("at least one interface coefficient must be positive")
    if not math.isfinite(lambda_local) or lambda_local < 0.0:
        raise ValueError("lambda_local must be finite and non-negative")
    validate_local_points(points, problem)
    validate_interface_sample(sample, problem)
    _reject_aliased_sample(batch, points, sample)
    model_layer_1.train()
    model_layer_2.train()
    parameters = [parameter for parameter in list(model_layer_1.parameters()) + list(model_layer_2.parameters()) if parameter.requires_grad]
    opening = _evaluate_terms(
        model_layer_1,
        model_layer_2,
        batch,
        points,
        sample,
        problem,
        weights,
        lambda_local,
        lambda_temperature,
        lambda_flux,
        include_initial,
    )
    if not all(math.isfinite(value) for value in opening.values()):
        raise RuntimeError("opening loss is not finite")
    history = RecoveryHistory()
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
            sample,
            problem,
            weights,
            lambda_local,
            lambda_temperature,
            lambda_flux,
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
                f"T {step['temperature']:.6e}, q {step['flux']:.6e}, grad {step['parameter_grad_norm']:.3e}",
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
                sample,
                problem,
                weights,
                lambda_local,
                lambda_temperature,
                lambda_flux,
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
    return RecoveryResult(
        history=history,
        best_state=best_state,
        final_state=final_state,
        best_index=best_index,
        best_stage=best_stage,
        best_total=best_total,
        opening=opening,
        lambda_temperature=float(lambda_temperature),
        lambda_flux=float(lambda_flux),
        lambda_local=float(lambda_local),
        weights={key: float(value) for key, value in weights.items()},
        finite=finite,
        lbfgs_error=lbfgs_error,
    )


def _evaluate_terms(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    sample: InterfaceSample,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    lambda_temperature: float,
    lambda_flux: float,
    include_initial: bool,
) -> dict[str, float]:
    components, local, base, penalty, total = _losses(
        model_layer_1,
        model_layer_2,
        batch,
        points,
        sample,
        problem,
        weights,
        lambda_local,
        lambda_temperature,
        lambda_flux,
        include_initial,
    )
    values = components.values()
    return _record_values(total, base, local, penalty, values, lambda_local, lambda_temperature, lambda_flux)


def _adam_step(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    sample: InterfaceSample,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    lambda_temperature: float,
    lambda_flux: float,
    include_initial: bool,
    parameters: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    components, local, base, penalty, total = _losses(
        model_layer_1,
        model_layer_2,
        batch,
        points,
        sample,
        problem,
        weights,
        lambda_local,
        lambda_temperature,
        lambda_flux,
        include_initial,
    )
    recorded = _record_values(total, base, local, penalty, components.values(), lambda_local, lambda_temperature, lambda_flux)
    total.backward()
    _clear_coordinate_grad(sample)
    _raise_if_grad_nonfinite(parameters)
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=CLIP_NORM)
    learning_rate = float(optimizer.param_groups[0]["lr"])
    optimizer.step()
    scheduler.step(total.detach())
    recorded["parameter_grad_norm"] = float(grad_norm.detach())
    recorded["learning_rate"] = learning_rate
    return recorded


def _lbfgs_steps(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    sample: InterfaceSample,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    lambda_temperature: float,
    lambda_flux: float,
    include_initial: bool,
    parameters: list[nn.Parameter],
    history: RecoveryHistory,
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
        components, local, base, penalty, total = _losses(
            model_layer_1,
            model_layer_2,
            batch,
            points,
            sample,
            problem,
            weights,
            lambda_local,
            lambda_temperature,
            lambda_flux,
            include_initial,
        )
        total.backward()
        _clear_coordinate_grad(sample)
        _raise_if_grad_nonfinite(parameters)
        square = 0.0
        for parameter in parameters:
            if parameter.grad is not None:
                square += float(parameter.grad.detach().square().sum())
        closure.last_grad_norm = math.sqrt(square)  # type: ignore[attr-defined]
        closure.last_components = components  # type: ignore[attr-defined]
        closure.last_local = local  # type: ignore[attr-defined]
        closure.last_base = base  # type: ignore[attr-defined]
        closure.last_penalty = penalty  # type: ignore[attr-defined]
        return total

    for step in range(steps):
        loss = optimizer.step(closure)
        if loss is None or not bool(torch.isfinite(loss.detach())):
            raise RuntimeError(f"non-finite LBFGS loss at step {step}")
        components = closure.last_components  # type: ignore[attr-defined]
        recorded = _record_values(
            loss,
            closure.last_base,  # type: ignore[attr-defined]
            closure.last_local,  # type: ignore[attr-defined]
            closure.last_penalty,  # type: ignore[attr-defined]
            components.values(),
            lambda_local,
            lambda_temperature,
            lambda_flux,
        )
        recorded["parameter_grad_norm"] = float(closure.last_grad_norm)  # type: ignore[attr-defined]
        recorded["learning_rate"] = 1.0
        _append(history, recorded, "lbfgs")
        if recorded["total"] < best_total:
            best_total = recorded["total"]
            best_state = (_clone_state(model_layer_1), _clone_state(model_layer_2))
            best_index = adam_epochs + step
            best_stage = "lbfgs"
        if step % log_every == 0 or step == steps - 1:
            print(
                f"lbfgs {step}: total {recorded['total']:.6e}, base {recorded['base']:.6e}, "
                f"T {recorded['temperature']:.6e}, q {recorded['flux']:.6e}",
                flush=True,
            )
    return best_total, best_state, best_index, best_stage


def _losses(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    batch: TransientTwoLayerCollocation,
    points: LocalPoints,
    sample: InterfaceSample,
    problem: TwoLayerTransient,
    weights: dict[str, float],
    lambda_local: float,
    lambda_temperature: float,
    lambda_flux: float,
    include_initial: bool,
):
    components = compute_transient_losses(
        model_layer_1,
        model_layer_2,
        batch,
        problem,
        include_initial=include_initial,
    )
    local = local_physics_loss(model_layer_1, model_layer_2, points, problem)
    base = total_loss(components, weights, local, lambda_local)
    penalty = interface_penalties(model_layer_1, model_layer_2, sample, problem)
    total = recovery_total(base, penalty.temperature, penalty.flux, lambda_temperature, lambda_flux)
    return components, local, base, penalty, total


def _record_values(total, base, local, penalty, values: dict[str, float], lambda_local: float, lambda_temperature: float, lambda_flux: float) -> dict[str, float]:
    temperature = float(penalty.temperature.detach())
    flux = float(penalty.flux.detach())
    return {
        "total": float(total.detach()),
        "base": float(base.detach()),
        "local": float(local.detach()),
        "local_weighted": float(lambda_local) * float(local.detach()),
        "temperature": temperature,
        "temperature_weighted": float(lambda_temperature) * temperature,
        "flux": flux,
        "flux_weighted": float(lambda_flux) * flux,
        "temperature_early": float(penalty.temperature_early.detach()),
        "temperature_late": float(penalty.temperature_late.detach()),
        "flux_early": float(penalty.flux_early.detach()),
        "flux_late": float(penalty.flux_late.detach()),
        "physics_1": values["physics_1"],
        "physics_2": values["physics_2"],
        "boundary": values["boundary"],
        "interface_temperature": values["interface_temperature"],
        "interface_flux": values["interface_flux"],
    }


_HISTORY_FLOATS = (
    "total",
    "base",
    "local",
    "local_weighted",
    "temperature",
    "temperature_weighted",
    "flux",
    "flux_weighted",
    "temperature_early",
    "temperature_late",
    "flux_early",
    "flux_late",
    "physics_1",
    "physics_2",
    "boundary",
    "interface_temperature",
    "interface_flux",
    "parameter_grad_norm",
    "learning_rate",
)


def _append(history: RecoveryHistory, step: dict[str, float], stage: str) -> None:
    for name in _HISTORY_FLOATS:
        value = float(step[name])
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite history value {name}")
        getattr(history, name).append(value)
    history.stage.append(stage)


def _history_finite(history: RecoveryHistory) -> bool:
    rows = (history.total, history.base, history.temperature, history.flux, history.parameter_grad_norm)
    return all(math.isfinite(value) for row in rows for value in row)


def _clear_coordinate_grad(sample: InterfaceSample) -> None:
    if sample.x.grad is not None:
        sample.x.grad = None


def _raise_if_grad_nonfinite(parameters: list[nn.Parameter]) -> None:
    for parameter in parameters:
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            raise RuntimeError("parameter gradient is not finite")


def _reject_aliased_sample(batch: TransientTwoLayerCollocation, points: LocalPoints, sample: InterfaceSample) -> None:
    protected = {
        batch.x_interior_1.data_ptr(),
        batch.t_interior_1.data_ptr(),
        batch.x_interior_2.data_ptr(),
        batch.t_interior_2.data_ptr(),
        batch.x_interface.data_ptr(),
        batch.t_interface.data_ptr(),
        points.x_1.data_ptr(),
        points.t_1.data_ptr(),
        points.x_2.data_ptr(),
        points.t_2.data_ptr(),
    }
    if sample.x.data_ptr() in protected or sample.t.data_ptr() in protected:
        raise RuntimeError("interface sample aliases the base collocation or the local band")


def _clone_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
