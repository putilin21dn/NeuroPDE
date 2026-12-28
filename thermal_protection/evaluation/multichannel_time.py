"""Проверка производных и чувствительность двух временных каналов.

Сдвиг канала — диагностика обученной сети. Физическая модель и обучение
его не используют: множитель начального условия остаётся физическим ``t``,
а каналы в ``forward`` по-прежнему считаются из этого ``t``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.models.multichannel_time import MultichannelLayer, first_layer_column_norms
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient

CHANNEL_SHIFT = 0.05
PROBE_COUNT = 32


def derivative_probe(
    model: nn.Module,
    problem: TwoLayerTransient,
    x_min: float,
    x_max: float,
    conductivity: float,
    density: float,
    specific_heat: float,
    device: torch.device,
) -> dict[str, dict[str, float | bool]]:
    """Конечность ``T``, ``T_x``, ``T_xx``, ``T_t`` и невязки при ``t = 0`` и на случайных точках."""
    material = ConstantMaterial(conductivity, density, specific_heat)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    span = x_max - x_min
    x_random = (x_min + span * torch.rand(PROBE_COUNT, 1, generator=generator)).to(device=device)
    t_random = ((problem.t_final - problem.t_min) * torch.rand(PROBE_COUNT, 1, generator=generator)).to(device=device)
    x_zero = torch.linspace(x_min, x_max, PROBE_COUNT, device=device).view(-1, 1)
    t_zero = torch.full_like(x_zero, float(problem.t_min))
    return {
        "t0": _one_probe(model, material, x_zero, t_zero),
        "random": _one_probe(model, material, x_random, t_random),
    }


def channel_sensitivity(
    layer_1: MultichannelLayer,
    layer_2: MultichannelLayer,
    problem: TwoLayerTransient,
    device: torch.device,
) -> dict[str, object]:
    """Отклик температуры на сдвиг одного канала при фиксированном втором.

    Сдвиг равен 0.05 внутрь отрезка ``[-1, 1]``. ``ΔT / t`` — отклик самой сети,
    без множителя жёсткого начального условия.
    """
    times = _sensitivity_times(problem, device)
    early = times.reshape(-1) < 0.01
    late = times.reshape(-1) >= 0.02
    left = _layer_response(layer_1, problem.x_left, problem.interface, times, device)
    right = _layer_response(layer_2, problem.interface, problem.x_right, times, device)
    summary = {
        "shift": CHANNEL_SHIFT,
        "time_count": float(times.numel()),
        "weight_l2_tau_linear": _rss(
            first_layer_column_norms(layer_1)["tau_linear"],
            first_layer_column_norms(layer_2)["tau_linear"],
        ),
        "weight_l2_tau_log": _rss(
            first_layer_column_norms(layer_1)["tau_log"],
            first_layer_column_norms(layer_2)["tau_log"],
        ),
        "weight_l2_x": _rss(first_layer_column_norms(layer_1)["x"], first_layer_column_norms(layer_2)["x"]),
    }
    summary.update(_pooled(left, right, early, late))
    curves = {
        "t": times.detach().cpu().reshape(-1).numpy(),
        "temperature_rmse_tau_linear": _per_time(left["temperature_linear"], right["temperature_linear"]),
        "temperature_rmse_tau_log": _per_time(left["temperature_log"], right["temperature_log"]),
        "network_rmse_tau_linear": _per_time(left["network_linear"], right["network_linear"]),
        "network_rmse_tau_log": _per_time(left["network_log"], right["network_log"]),
    }
    summary["mean_abs_dN_d_tau_linear"] = _mean_pair(left["grad_linear"], right["grad_linear"])
    summary["mean_abs_dN_d_tau_log"] = _mean_pair(left["grad_log"], right["grad_log"])
    return {"summary": summary, "curves": curves, "columns": {"layer_1": first_layer_column_norms(layer_1), "layer_2": first_layer_column_norms(layer_2)}}


def _one_probe(model: nn.Module, material: ConstantMaterial, x: Tensor, t: Tensor) -> dict[str, float | bool]:
    x_leaf = x.detach().clone().requires_grad_(True)
    t_leaf = t.detach().clone().requires_grad_(True)
    temperature = model(x_leaf, t_leaf)
    slope = partial(temperature, x_leaf)
    curvature = partial(slope, x_leaf)
    rate = partial(temperature, t_leaf)
    residual = layer_residual(
        model,
        x.detach().clone().requires_grad_(True),
        t.detach().clone().requires_grad_(True),
        material,
    )
    rows = {
        "temperature": temperature.detach(),
        "temperature_x": slope.detach(),
        "temperature_xx": curvature.detach(),
        "temperature_t": rate.detach(),
        "residual": residual.detach(),
    }
    result: dict[str, float | bool] = {}
    for name, value in rows.items():
        finite = bool(torch.isfinite(value).all())
        result[f"{name}_finite"] = finite
        result[f"{name}_max_abs"] = float(value.abs().max()) if finite else math.nan
    return result


def _layer_response(model: MultichannelLayer, x_min: float, x_max: float, times: Tensor, device: torch.device) -> dict[str, Tensor]:
    x_axis = torch.linspace(float(x_min), float(x_max), 24, device=device)
    x_axis = x_axis[1:-1]
    time_axis = times.reshape(-1)
    time_grid, space_grid = torch.meshgrid(time_axis, x_axis, indexing="ij")
    x = space_grid.reshape(-1, 1)
    t = time_grid.reshape(-1, 1)
    tau_linear = model.linear_map.tau(t)
    tau_log = model.log_map.tau(t)
    with torch.no_grad():
        base = model.forward_channels(x, t, tau_linear, tau_log)
        shifted_linear = model.forward_channels(x, t, _inward(tau_linear, CHANNEL_SHIFT), tau_log)
        shifted_log = model.forward_channels(x, t, tau_linear, _inward(tau_log, CHANNEL_SHIFT))
    temperature_linear = (shifted_linear - base).reshape(time_axis.numel(), x_axis.numel())
    temperature_log = (shifted_log - base).reshape(time_axis.numel(), x_axis.numel())
    scale = t.reshape(time_axis.numel(), x_axis.numel()).clamp_min(1e-8)
    leaf_linear = tau_linear.detach().requires_grad_(True)
    leaf_log = tau_log.detach().requires_grad_(True)
    temperature = model.forward_channels(x.detach(), t.detach(), leaf_linear, leaf_log)
    grad_linear = (partial(temperature, leaf_linear).detach() / t.detach().clamp_min(1e-8)).reshape(time_axis.numel(), -1)
    grad_log = (partial(temperature, leaf_log).detach() / t.detach().clamp_min(1e-8)).reshape(time_axis.numel(), -1)
    return {
        "temperature_linear": temperature_linear,
        "temperature_log": temperature_log,
        "network_linear": temperature_linear / scale,
        "network_log": temperature_log / scale,
        "grad_linear": grad_linear,
        "grad_log": grad_log,
    }


def _pooled(left: dict[str, Tensor], right: dict[str, Tensor], early: Tensor, late: Tensor) -> dict[str, float]:
    names = ("temperature_linear", "temperature_log", "network_linear", "network_log")
    labels = {
        "temperature_linear": "temperature_shift_rmse_tau_linear",
        "temperature_log": "temperature_shift_rmse_tau_log",
        "network_linear": "network_shift_rmse_tau_linear",
        "network_log": "network_shift_rmse_tau_log",
    }
    result: dict[str, float] = {}
    for name in names:
        values = torch.cat((left[name], right[name]), dim=1)
        result[labels[name]] = _rmse(values)
        result[labels[name] + "_early"] = _rmse(values[early])
        result[labels[name] + "_late"] = _rmse(values[late])
    return result


def _per_time(left: Tensor, right: Tensor) -> np.ndarray:
    values = torch.cat((left, right), dim=1)
    return torch.sqrt(torch.mean(values.square(), dim=1)).detach().cpu().numpy()


def _mean_pair(left: Tensor, right: Tensor) -> float:
    values = torch.cat((left, right), dim=1)
    return float(values.abs().mean())


def _rmse(values: Tensor) -> float:
    if values.numel() == 0 or not torch.isfinite(values).all():
        return math.nan
    return float(torch.sqrt(torch.mean(values.square())))


def _inward(tau: Tensor, delta: float) -> Tensor:
    step = torch.where(tau > 0, -torch.full_like(tau, delta), torch.full_like(tau, delta))
    return tau + step


def _sensitivity_times(problem: TwoLayerTransient, device: torch.device) -> Tensor:
    grid = torch.logspace(-4, -1, 12, device=device)
    grid = grid[(grid > problem.t_min) & (grid <= problem.t_final)]
    extra = torch.tensor([0.02, 0.05, problem.t_final], device=device)
    return torch.unique(torch.cat((grid, extra))).sort().values


def _rss(left: float, right: float) -> float:
    return math.sqrt(left * left + right * right)
