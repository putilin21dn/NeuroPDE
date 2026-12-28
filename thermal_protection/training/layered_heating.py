"""Обучение и оценка PINN серии 5.

Протокол тот же, что у E4.3 B: жёсткое начальное условие, две независимые
``CoordinateMLP``, Adam, затем LBFGS, веса ``clip(1/L_i, 0.01, 100)``
фиксируются один раз на старте. Эталон в обучение не входит.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.layered_heating import LayeredProblem
from thermal_protection.solvers.nonlinear_two_layer import NonlinearReference

BEST_CHECK_EVERY = 25


@dataclass(frozen=True)
class TrainConfig:
    hidden_dim: int = 64
    num_hidden_layers: int = 4
    n_interior: int = 4096
    n_boundary: int = 512
    n_interface: int = 512
    adam_epochs: int = 6000
    adam_lr: float = 1e-3
    lbfgs_steps: int = 40
    plateau_patience: int = 500


class HardStartLayer(nn.Module):
    """``T(x, t) = T_0(x) + (t / gate_scale) N(x, t)``."""

    def __init__(self, initial, gate_scale: float, network: CoordinateMLP) -> None:
        super().__init__()
        self.initial = initial
        self.gate_scale = gate_scale
        self.network = network

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.initial(x) + (t / self.gate_scale) * self.network(x, t)


@dataclass
class Points:
    x_1: Tensor
    t_1: Tensor
    s_1: Tensor
    x_2: Tensor
    t_2: Tensor
    s_2: Tensor
    x_left: Tensor
    x_right: Tensor
    t_edge: Tensor
    left_target: Tensor
    right_target: Tensor | None
    x_interface: Tensor
    t_interface: Tensor


def build_layers(problem: LayeredProblem, config: TrainConfig, device: torch.device) -> tuple[HardStartLayer, HardStartLayer]:
    def layer(initial, x_min: float, x_max: float) -> HardStartLayer:
        network = CoordinateMLP(config.hidden_dim, config.num_hidden_layers, x_min, x_max, 0.0, problem.t_final)
        return HardStartLayer(initial, problem.gate_scale, network).to(device)

    return layer(problem.initial_1, 0.0, problem.interface), layer(problem.initial_2, problem.interface, 1.0)


def sample_points(problem: LayeredProblem, config: TrainConfig, seed: int, device: torch.device) -> Points:
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def uniform(low: float, high: float) -> Tensor:
        return low + (high - low) * torch.rand(config.n_interior, 1, generator=generator, dtype=torch.float64)

    def source(function, x: Tensor, t: Tensor) -> Tensor:
        return torch.zeros_like(x) if function is None else function(x, t)

    x_1, t_1 = uniform(0.0, problem.interface), uniform(0.0, problem.t_final)
    x_2, t_2 = uniform(problem.interface, 1.0), uniform(0.0, problem.t_final)
    t_edge = torch.linspace(0.0, problem.t_final, config.n_boundary, dtype=torch.float64).view(-1, 1)
    t_interface = torch.linspace(0.0, problem.t_final, config.n_interface, dtype=torch.float64).view(-1, 1)

    def ready(value: Tensor, grad: bool = False) -> Tensor:
        return value.to(device=device, dtype=torch.float32).requires_grad_(grad)

    return Points(
        x_1=ready(x_1, True), t_1=ready(t_1, True), s_1=ready(source(problem.source_1, x_1, t_1)),
        x_2=ready(x_2, True), t_2=ready(t_2, True), s_2=ready(source(problem.source_2, x_2, t_2)),
        x_left=ready(torch.zeros_like(t_edge)),
        x_right=ready(torch.ones_like(t_edge), True),
        t_edge=ready(t_edge),
        left_target=ready(problem.left(t_edge)),
        right_target=None if problem.right is None else ready(problem.right(t_edge)),
        x_interface=ready(torch.full_like(t_interface, problem.interface), True),
        t_interface=ready(t_interface),
    )


def loss_components(
    layer_1: nn.Module, layer_2: nn.Module, problem: LayeredProblem, points: Points, resistance: Tensor | None = None
) -> dict[str, Tensor]:
    """Потери прямой задачи; ``resistance`` заменяет ``problem.contact_resistance`` обучаемым значением."""
    residual_1 = layer_residual(layer_1, points.x_1, points.t_1, problem.material_1) - points.s_1
    residual_2 = layer_residual(layer_2, points.x_2, points.t_2, problem.material_2) - points.s_2
    boundary = (layer_1(points.x_left, points.t_edge) - points.left_target).square().mean()
    losses = {"physics_1": residual_1.square().mean(), "physics_2": residual_2.square().mean()}
    if points.right_target is None:
        losses["right_flux"] = state_and_flux(layer_2, points.x_right, points.t_edge, problem.material_2)[1].square().mean()
    else:
        boundary = boundary + (layer_2(points.x_right, points.t_edge) - points.right_target).square().mean()
    losses["boundary"] = boundary
    value_1, flux_1 = state_and_flux(layer_1, points.x_interface, points.t_interface, problem.material_1)
    value_2, flux_2 = state_and_flux(layer_2, points.x_interface, points.t_interface, problem.material_2)
    contact = problem.contact_resistance if resistance is None else resistance
    losses["interface_temperature"] = (value_1 - value_2 + contact * 0.5 * (flux_1 + flux_2)).square().mean()
    losses["interface_flux"] = (flux_1 - flux_2).square().mean()
    return losses


def state_and_flux(layer: nn.Module, x: Tensor, t: Tensor, material) -> tuple[Tensor, Tensor]:
    temperature = layer(x, t)
    return temperature, material.thermal_conductivity(temperature) * partial(temperature, x)


def initial_weights(losses: dict[str, Tensor]) -> tuple[dict[str, float], dict[str, float]]:
    opening = {name: float(value.detach()) for name, value in losses.items()}
    return opening, {name: float(np.clip(1.0 / max(value, 1e-4), 0.01, 100.0)) for name, value in opening.items()}


def train(problem: LayeredProblem, config: TrainConfig, seed: int, device: torch.device, log_every: int = 1000):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    layer_1, layer_2 = build_layers(problem, config, device)
    points = sample_points(problem, config, seed, device)
    opening, weights = initial_weights(loss_components(layer_1, layer_2, problem, points))
    parameters = [*layer_1.parameters(), *layer_2.parameters()]

    def total() -> tuple[Tensor, dict[str, Tensor]]:
        losses = loss_components(layer_1, layer_2, problem, points)
        return sum(weights[name] * value for name, value in losses.items()), losses

    history, report = optimize(total, [{"params": parameters}], config, device, log_every)
    return layer_1, layer_2, history, {**report, "weights": weights, "opening_losses": opening}


def optimize(total, groups: list[dict], config: TrainConfig, device: torch.device, log_every: int = 1000, observe=None):
    """Adam, затем LBFGS; возвращается к состоянию с наименьшей потерей. ``observe()`` вызывается после каждого шага."""
    parameters = [parameter for group in groups for parameter in group["params"]]
    history: list[float] = []
    best = {"loss": float("inf"), "stage": "start", "state": None}

    def remember(value: float, stage: str) -> None:
        if value < best["loss"]:
            best.update(loss=value, stage=stage, state=[p.detach().clone() for p in parameters])

    started = time.perf_counter()
    optimizer = torch.optim.Adam(groups, lr=config.adam_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=config.plateau_patience)
    for epoch in range(config.adam_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = total()
        loss.backward()
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite loss at Adam step {epoch}")
        if epoch % BEST_CHECK_EVERY == 0 or epoch == config.adam_epochs - 1:
            remember(value, "adam")
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step(value)
        history.append(value)
        if observe is not None:
            observe()
        if epoch % log_every == 0:
            print(f"  adam {epoch:5d} {value:.3e} lr {optimizer.param_groups[0]['lr']:.1e}", flush=True)
    if best["state"] is not None:  # при adam_epochs = 0 продолжается уже обученное состояние
        _restore(parameters, best["state"])

    lbfgs = torch.optim.LBFGS(
        parameters, lr=1.0, max_iter=20, history_size=50,
        tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        lbfgs.zero_grad(set_to_none=True)
        loss, _ = total()
        loss.backward()
        return loss

    for _ in range(config.lbfgs_steps):
        lbfgs.step(closure)
        loss, _ = total()
        value = float(loss.detach())
        if not np.isfinite(value):
            break
        remember(value, "lbfgs")
        history.append(value)
        if observe is not None:
            observe()
    _restore(parameters, best["state"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    final = {name: float(value.detach()) for name, value in total()[1].items()}
    report = {"seconds": seconds, "best_stage": best["stage"], "best_loss": best["loss"], "final_losses": final}
    return np.asarray(history), report

def _restore(parameters: list[nn.Parameter], state: list[Tensor]) -> None:
    with torch.no_grad():
        for parameter, value in zip(parameters, state, strict=True):
            parameter.copy_(value)


def evaluate(
    layer_1: nn.Module,
    layer_2: nn.Module,
    problem: LayeredProblem,
    reference: NonlinearReference,
    device: torch.device,
    stride: int = 10,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Метрики на сетке конечных объёмов. Эталон — точное решение, если оно есть."""
    rows = np.arange(0, reference.t.size, stride)
    t = reference.t[rows]
    mask = reference.x < problem.interface
    pieces = []
    for layer, material, source, exact, columns in (
        (layer_1, problem.material_1, problem.source_1, problem.exact_1, mask),
        (layer_2, problem.material_2, problem.source_2, problem.exact_2, ~mask),
    ):
        pieces.append(_grid(layer, material, source, exact, reference.x[columns], t, device))
    predicted = np.hstack([piece["temperature"] for piece in pieces])
    fd = reference.temperature[rows]
    target = np.hstack([piece["exact"] for piece in pieces]) if problem.has_exact else fd
    error = predicted - target
    residuals = [piece["residual"] for piece in pieces]
    storage = [piece["storage"] for piece in pieces]

    x_face = torch.full((t.size, 1), problem.interface, device=device, dtype=torch.float32, requires_grad=True)
    t_face = torch.tensor(t.reshape(-1, 1), device=device, dtype=torch.float32)
    value_1, flux_1 = (v.detach().cpu().numpy().reshape(-1) for v in state_and_flux(layer_1, x_face, t_face, problem.material_1))
    value_2, flux_2 = (v.detach().cpu().numpy().reshape(-1) for v in state_and_flux(layer_2, x_face, t_face, problem.material_2))
    flux_fd = reference.interface_flux[rows]
    flux_scale = max(float(np.max(np.abs(flux_fd))), 1e-12)
    residual_rmse = [_rms(value) for value in residuals]
    metrics = {
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(target - target.mean())),
        "rmse": _rms(error),
        "max_abs": float(np.max(np.abs(error))),
        "relative_l2_layer_1": _centered(predicted[:, mask], target[:, mask]),
        "relative_l2_layer_2": _centered(predicted[:, ~mask], target[:, ~mask]),
        "temperature_jump_max": float(np.max(np.abs(value_1 - value_2))),
        "flux_jump_max_over_scale": float(np.max(np.abs(flux_1 - flux_2)) / flux_scale),
        "interface_flux_rmse_over_scale": _rms(0.5 * (flux_1 + flux_2) - flux_fd) / flux_scale,
        "interface_temperature_rmse": _rms(0.5 * (value_1 + value_2) - reference.interface_temperature[rows]),
        "residual_rmse_1": residual_rmse[0],
        "residual_rmse_2": residual_rmse[1],
        "residual_rmse_mean": 0.5 * sum(residual_rmse),
        "residual_max": float(max(np.max(np.abs(value)) for value in residuals)),
        "residual_over_storage": _rms(np.hstack(residuals)) / _rms(np.hstack(storage)),
        "corner_residual_rmse": _corner_residual(layer_1, layer_2, problem, device),
    }
    if problem.has_exact:
        metrics["fd_vs_exact_relative_l2"] = float(np.linalg.norm(fd - target) / np.linalg.norm(target - target.mean()))
    arrays = {
        "x": reference.x, "t": t, "predicted": predicted, "target": target,
        "residual": np.hstack(residuals), "flux_1": flux_1, "flux_2": flux_2, "flux_fd": flux_fd,
        "interface_1": value_1, "interface_2": value_2, "interface_fd": reference.interface_temperature[rows],
    }
    return metrics, arrays


def _corner_residual(layer_1, layer_2, problem: LayeredProblem, device: torch.device) -> float:
    """RMSE невязки у стыка сразу после старта: 1 % ширины слоя, время [0.001, 0.01] t_final."""
    t = np.linspace(1e-3, 1e-2, 40) * problem.t_final
    unit = (np.arange(20) + 0.5) / 20 * 0.01
    left = problem.interface - unit * problem.interface
    right = problem.interface + unit * (1.0 - problem.interface)
    values = [
        _grid(layer_1, problem.material_1, problem.source_1, None, left, t, device)["residual"],
        _grid(layer_2, problem.material_2, problem.source_2, None, right, t, device)["residual"],
    ]
    return 0.5 * sum(_rms(value) for value in values)


def _grid(layer, material, source, exact, x: np.ndarray, t: np.ndarray, device: torch.device, batch: int = 65536):
    tt, xx = np.meshgrid(t, x, indexing="ij")
    flat_x, flat_t = xx.reshape(-1, 1), tt.reshape(-1, 1)
    out = {name: np.empty(flat_x.shape[0]) for name in ("temperature", "residual", "storage", "exact")}
    for start in range(0, flat_x.shape[0], batch):
        part = slice(start, start + batch)
        x64, t64 = torch.from_numpy(flat_x[part].copy()), torch.from_numpy(flat_t[part].copy())
        x32 = x64.to(device=device, dtype=torch.float32).requires_grad_(True)
        t32 = t64.to(device=device, dtype=torch.float32).requires_grad_(True)
        temperature = layer(x32, t32)
        storage = material.volumetric_heat_capacity(temperature) * partial(temperature, t32)
        residual = layer_residual(layer, x32, t32, material).detach().cpu().double()
        if source is not None:
            residual = residual - source(x64, t64)
        out["temperature"][part] = temperature.detach().cpu().numpy().reshape(-1)
        out["storage"][part] = storage.detach().cpu().numpy().reshape(-1)
        out["residual"][part] = residual.numpy().reshape(-1)
        if exact is not None:
            out["exact"][part] = exact(x64, t64).numpy().reshape(-1)
    return {name: value.reshape(tt.shape) for name, value in out.items()}


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _centered(predicted: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(predicted - target) / np.linalg.norm(target - target.mean()))
