"""PINN для профиля ``R_c(y)``: две сети поля и узловые ``ln R_c`` обучаются вместе.

Узлы, априорное распределение и данные те же, что у ``fit_classic``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from thermal_protection.inverse.contact_resistance import PROPERTY_PRIOR, contact_problem
from thermal_protection.inverse.debond import (
    NODES_MM,
    PRIOR_MEAN,
    SENSOR_DEPTHS_MM,
    SENSOR_Y_MM,
    TIMES,
    WIDTH_MM,
    prior_factor,
)
from thermal_protection.inverse.estimators import PROPERTY_LR, ScaledMaterial, remove_common_scale
from thermal_protection.models.insulated_side_mlp import InsulatedSideMLP
from thermal_protection.physics.derivatives import partial
from thermal_protection.training.layered_heating import TrainConfig, initial_weights, optimize

PROFILE_LR = 1e-2


@dataclass(frozen=True)
class DebondConfig:
    hidden_dim: int = 64
    num_hidden_layers: int = 4
    n_interior: int = 8192
    n_boundary: int = 1024
    n_interface: int = 4096
    adam_epochs: int = 6000
    lbfgs_steps: int = 600  # на пробных прогонах профиль и после 200 шагов заметно улучшался
    second_stage_steps: int = 0  # LBFGS с весом уравнений, умноженным на physics_boost
    physics_boost: float = 100.0

    def schedule(self) -> TrainConfig:
        return TrainConfig(adam_epochs=self.adam_epochs, lbfgs_steps=self.lbfgs_steps)


def fit_pinn_debond(
    kelvin: np.ndarray, noise_kelvin: float, config: DebondConfig, seed: int, device: torch.device, fit_properties: bool
):
    """``kelvin`` имеет форму ``(время, глубина, y)``."""
    problem = contact_problem(0.0)
    info = problem.info
    length_mm, unit = info["length_m"] * 1e3, float(info["contact_resistance_unit"])
    width, xi = WIDTH_MM / length_mm, problem.interface
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    network = lambda low, high: InsulatedSideMLP(  # noqa: E731
        config.hidden_dim, config.num_hidden_layers, low, high, width, problem.t_final
    ).to(device)
    layer_1, layer_2 = network(0.0, xi), network(xi, 1.0)

    generator = torch.Generator().manual_seed(seed)

    def uniform(count: int, low: float, high: float, grad: bool = False) -> Tensor:
        values = low + (high - low) * torch.rand(count, 1, generator=generator)
        return values.to(device).requires_grad_(grad)

    interior = [
        tuple(uniform(config.n_interior, *bounds, grad=True) for bounds in ((low, high), (0.0, width), (0.0, 1.0)))
        for low, high in ((0.0, xi), (xi, 1.0))
    ]
    y_edge, t_edge = uniform(config.n_boundary, 0.0, width), uniform(config.n_boundary, 0.0, 1.0)
    left_target = problem.left(t_edge)
    y_face, t_face = uniform(config.n_interface, 0.0, width), uniform(config.n_interface, 0.0, 1.0)
    x_face = torch.full_like(y_face, xi).requires_grad_(True)

    # Линейная интерполяция ln R между узлами в точках стыка.
    spacing = NODES_MM[1] - NODES_MM[0]
    position = y_face.detach().reshape(-1) * length_mm / spacing
    cell = position.floor().long().clamp(0, NODES_MM.size - 2)
    share = position - cell
    factor = torch.tensor(prior_factor(), dtype=torch.float32, device=device)
    latent = torch.nn.Parameter(torch.zeros(NODES_MM.size, device=device))
    names = list(PROPERTY_PRIOR)
    raw_scales = torch.nn.Parameter(torch.zeros(len(names), device=device))
    prior = torch.tensor(list(PROPERTY_PRIOR.values()), device=device)

    tt, yy = np.meshgrid(TIMES / info["duration_seconds"], SENSOR_Y_MM / length_mm, indexing="ij")
    tensor = lambda values: torch.tensor(values.reshape(-1, 1), dtype=torch.float32, device=device)  # noqa: E731
    t_data, y_data = tensor(tt), tensor(yy)
    observed = [
        (layer_1 if layer == 1 else layer_2, torch.full_like(t_data, depth / length_mm),
         tensor((kelvin[:, index] - info["initial_kelvin"]) / info["temperature_scale_kelvin"]))
        for index, (depth, layer) in enumerate(SENSOR_DEPTHS_MM)
    ]

    def log_nodes() -> Tensor:
        return PRIOR_MEAN + factor @ latent

    def components() -> dict[str, Tensor]:
        materials, log_r = (problem.material_1, problem.material_2), log_nodes()
        scales = remove_common_scale(raw_scales, prior)
        if fit_properties:
            scale = dict(zip(names, scales, strict=True))
            gauge = scale["tile_c"]
            materials = (
                ScaledMaterial(problem.material_1, scale["tile_k"] - gauge, torch.zeros_like(gauge)),
                ScaledMaterial(problem.material_2, scale["pad_k"] - gauge, scale["pad_c"] - gauge),
            )
            log_r = log_r + gauge
        resistance = torch.exp(log_r[cell] * (1.0 - share) + log_r[cell + 1] * share).view(-1, 1) / unit
        losses = {}
        for index, (layer, material, points) in enumerate(zip((layer_1, layer_2), materials, interior, strict=True), 1):
            losses[f"physics_{index}"] = residual(layer, material, *points).square().mean()
        losses["boundary"] = (layer_1(torch.zeros_like(y_edge), y_edge, t_edge) - left_target).square().mean() + (
            layer_2(torch.ones_like(y_edge), y_edge, t_edge)
        ).square().mean()
        value_1, value_2 = layer_1(x_face, y_face, t_face), layer_2(x_face, y_face, t_face)
        flux_1 = materials[0].thermal_conductivity(value_1) * partial(value_1, x_face)
        flux_2 = materials[1].thermal_conductivity(value_2) * partial(value_2, x_face)
        losses["interface_temperature"] = (value_1 - value_2 + resistance * 0.5 * (flux_1 + flux_2)).square().mean()
        losses["interface_flux"] = (flux_1 - flux_2).square().mean()
        losses["sensors"] = sum((layer(x, y_data, t_data) - theta).square().mean() for layer, x, theta in observed)
        losses["prior"] = latent.square().sum() + (scales / prior).square().sum() * float(fit_properties)
        return losses

    opening, weights = initial_weights(components())
    # Отношение весов как в наименьших квадратах: сумма (ΔT/σ)² плюс априорная сумма квадратов.
    weights["prior"] = weights["sensors"] * (noise_kelvin / info["temperature_scale_kelvin"]) ** 2 / t_data.numel()

    def total():
        losses = components()
        return sum(weights[name] * value for name, value in losses.items()), losses

    groups = [
        {"params": [*layer_1.parameters(), *layer_2.parameters()]},
        {"params": [latent], "lr": PROFILE_LR},
    ]
    if fit_properties:
        groups.append({"params": [raw_scales], "lr": PROPERTY_LR})
    trajectory: list[Tensor] = []
    history, report = optimize(
        total, groups, config.schedule(), device, observe=lambda: trajectory.append(log_nodes().detach().clone())
    )
    if config.second_stage_steps:
        first = report
        for name in ("physics_1", "physics_2"):
            weights[name] *= config.physics_boost
        more, report = optimize(
            total, groups, TrainConfig(adam_epochs=0, lbfgs_steps=config.second_stage_steps), device,
            observe=lambda: trajectory.append(log_nodes().detach().clone()),
        )
        history = np.concatenate((history, more))
        report = {**report, "first_stage": first, "seconds": first["seconds"] + report["seconds"]}
    path = torch.stack(trajectory).cpu().numpy()
    with torch.no_grad():
        misfit = math.sqrt(
            sum(float((layer(x, y_data, t_data) - theta).square().mean()) for layer, x, theta in observed) / len(observed)
        ) * info["temperature_scale_kelvin"]
        logs = log_nodes().cpu().numpy()
        scales = remove_common_scale(raw_scales, prior).cpu().tolist()
    result = {
        "nodes_mm": NODES_MM.tolist(), "log_resistance": logs.tolist(),
        "log_scales": dict(zip(names, scales, strict=True)) if fit_properties else {},
        "misfit_rms_kelvin": misfit,
        "log_profile_drift_last_20_steps": float(np.ptp(path[-20:], axis=0).max()),
        "opening_losses": opening, "weights": weights, **report,
    }
    return (layer_1, layer_2), history, path, result


def residual(layer, material, x: Tensor, y: Tensor, t: Tensor) -> Tensor:
    """``C T_t - ∂x(k T_x) - ∂y(k T_y)``."""
    temperature = layer(x, y, t)
    conductivity = material.thermal_conductivity(temperature)
    divergence = partial(conductivity * partial(temperature, x), x) + partial(conductivity * partial(temperature, y), y)
    return material.volumetric_heat_capacity(temperature) * partial(temperature, t) - divergence
