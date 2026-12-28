"""Два временных канала на входе сети при жёстком начальном условии.

Физическое время ``t`` остаётся множителем ``sin(πx) + t N`` и переменной,
по которой autograd считает ``T_t``. В первый слой попадают уже готовые

``τ_linear = 2t/t_max − 1``,
``τ_log = 2 ln(1 + 99 t/t_max) / ln(100) − 1``.

Оба лежат в ``[-1, 1]``. Перед слоем стоит то же аффинное отображение, что у
``CoordinateMLP`` с границами ``[-1, 1]``: в точной арифметике оно тождественно
и делает перенос линейных весов побитово согласованным. ``CoordinateMLP``
не изменяется.

Производные уравнения берутся по физическим ``x`` и ``t``. Каналы зависят от
``t`` внутри ``forward``, поэтому цепное правило autograd даёт

``dT/dt = ∂T/∂t + ∂T/∂τ_linear · dτ_linear/dt + ∂T/∂τ_log · dτ_log/dt``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from thermal_protection.models.time_parameterization import (
    LOG_ALPHA,
    TimeMap,
    linear_map,
    logarithmic_map,
)
from thermal_protection.physics.multilayer import TwoLayerTransient

COLUMN_NAMES = ("x", "tau_linear", "tau_log")


class MultichannelMLP(nn.Module):
    """MLP ``[x_normalized, τ_linear, τ_log] -> N`` с ``tanh``.

    Ширина, глубина и инициализация совпадают с ``CoordinateMLP``.
    Отличие только во входной размерности: 3 вместо 2.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        x_min: float = 0.0,
        x_max: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or num_hidden_layers < 1:
            raise ValueError("hidden_dim and num_hidden_layers must be positive")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        blocks: list[nn.Module] = []
        in_features = 3
        for _ in range(num_hidden_layers):
            blocks.append(nn.Linear(in_features, hidden_dim))
            blocks.append(nn.Tanh())
            in_features = hidden_dim
        blocks.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*blocks)
        self._initialize()
        self.register_buffer("x_min", torch.tensor(float(x_min)))
        self.register_buffer("x_span", torch.tensor(float(x_max - x_min)))
        self.register_buffer("channel_min", torch.tensor(-1.0))
        self.register_buffer("channel_span", torch.tensor(2.0))

    def _initialize(self) -> None:
        linears = [module for module in self.network if isinstance(module, nn.Linear)]
        tanh_gain = nn.init.calculate_gain("tanh")
        for layer in linears[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=tanh_gain)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(linears[-1].weight, gain=1.0)
        nn.init.zeros_(linears[-1].bias)

    def forward(self, x: Tensor, tau_linear: Tensor, tau_log: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 1 or tau_linear.shape != x.shape or tau_log.shape != x.shape:
            raise ValueError(
                "x, tau_linear and tau_log must share shape (N, 1), "
                f"got {tuple(x.shape)}, {tuple(tau_linear.shape)}, {tuple(tau_log.shape)}"
            )
        x_unit = 2.0 * (x - self.x_min) / self.x_span - 1.0
        linear_unit = 2.0 * (tau_linear - self.channel_min) / self.channel_span - 1.0
        log_unit = 2.0 * (tau_log - self.channel_min) / self.channel_span - 1.0
        return self.network(torch.cat((x_unit, linear_unit, log_unit), dim=1))


class MultichannelLayer(nn.Module):
    """``T = sin(πx) + t N(x, τ_linear(t), τ_log(t))`` на одном слое."""

    def __init__(
        self,
        problem: TwoLayerTransient,
        x_min: float,
        x_max: float,
        linear: TimeMap,
        logarithmic: TimeMap,
        *,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if problem.initial_profile != "sine":
            raise ValueError("hard initial condition is implemented for the sine profile")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        if network is None:
            network = MultichannelMLP(
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                x_min=x_min,
                x_max=x_max,
            )
        self.problem = problem
        self.linear_map = _copy_time_map(linear)
        self.log_map = _copy_time_map(logarithmic)
        self.network = network

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        _check_pair(x, t)
        return self.forward_channels(x, t, self.linear_map.tau(t), self.log_map.tau(t))

    def forward_channels(self, x: Tensor, t: Tensor, tau_linear: Tensor, tau_log: Tensor) -> Tensor:
        """Поле при заданных каналах. Множитель по-прежнему физическое ``t``.

        Диагностика чувствительности подставляет каналы отдельно от ``t``.
        Обучение и невязка этот метод не вызывают: им нужен ``forward``.
        """
        _check_pair(x, t)
        if tau_linear.shape != x.shape or tau_log.shape != x.shape:
            raise ValueError("time channels must have the same shape as x")
        gate = t - self.linear_map.t_min
        return self.problem.initial_temperature(x) + gate * self.network(x, tau_linear, tau_log)


def build_multichannel_pair(
    problem: TwoLayerTransient,
    *,
    hidden_dim: int = 64,
    num_hidden_layers: int = 4,
    alpha: float = LOG_ALPHA,
    device: torch.device | None = None,
) -> tuple[MultichannelLayer, MultichannelLayer]:
    """Две независимые сети, по одной на слой, с общими законами каналов."""
    common = {
        "problem": problem,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": num_hidden_layers,
        "alpha": alpha,
    }
    layer_1 = _one_layer(problem.x_left, problem.interface, **common)
    layer_2 = _one_layer(problem.interface, problem.x_right, **common)
    if device is not None:
        layer_1 = layer_1.to(device)
        layer_2 = layer_2.to(device)
    return layer_1, layer_2


def transplant_linear_weights(target: MultichannelLayer, source_state: dict[str, Tensor]) -> None:
    """Перенести линейную сеть и обнулить столбец ``τ_log``.

    Скрытые слои, смещения и столбцы ``x``, ``τ_linear`` копируются.
    Новый столбец первого слоя равен нулю, поэтому при любой ``τ_log``,
    и в частности при ``τ_log = 0``, поле совпадает с линейной моделью.
    Это стартовое состояние, а не результат обучения.
    """
    if not isinstance(target.network, MultichannelMLP):
        raise TypeError("transplant expects a MultichannelMLP")
    current = target.state_dict()
    src_weight = source_state.get("network.network.0.weight")
    src_bias = source_state.get("network.network.0.bias")
    dst_weight = current.get("network.network.0.weight")
    if src_weight is None or src_bias is None or dst_weight is None:
        raise KeyError("linear checkpoint is missing the first-layer parameters")
    if src_weight.ndim != 2 or src_weight.shape[1] != 2:
        raise ValueError(f"source first layer must have shape (H, 2), got {tuple(src_weight.shape)}")
    if dst_weight.shape != (src_weight.shape[0], 3):
        raise ValueError(
            f"target first layer must have shape {(src_weight.shape[0], 3)}, got {tuple(dst_weight.shape)}"
        )
    channel_min = float(source_state["network.t_min"])
    channel_span = float(source_state["network.t_span"])
    if abs(channel_min + 1.0) > 1e-6 or abs(channel_span - 2.0) > 1e-6:
        raise RuntimeError("linear network time bounds are not the identity map on [-1, 1]")
    for key in ("network.x_min", "network.x_span"):
        if key not in source_state or key not in current:
            raise KeyError(key)
        if not torch.allclose(current[key].cpu(), source_state[key].detach().cpu().to(current[key].dtype)):
            raise RuntimeError(f"{key} of the multichannel layer does not match the linear checkpoint")

    updated = dst_weight.detach().clone()
    updated.zero_()
    updated[:, :2] = src_weight.to(dtype=updated.dtype, device=updated.device)
    current["network.network.0.weight"] = updated
    current["network.network.0.bias"] = src_bias.detach().to(dtype=current["network.network.0.bias"].dtype, device=updated.device)

    source_keys = {key for key in source_state if key.startswith("network.network.")}
    target_keys = {key for key in current if key.startswith("network.network.")}
    first = {"network.network.0.weight", "network.network.0.bias"}
    if source_keys - first != target_keys - first:
        raise RuntimeError("hidden-layer parameter names do not match the linear checkpoint")
    for key in source_keys - first:
        value = source_state[key].detach()
        if current[key].shape != value.shape:
            raise ValueError(f"{key} shape {tuple(value.shape)} does not match {tuple(current[key].shape)}")
        current[key] = value.to(dtype=current[key].dtype, device=current[key].device)
    target.load_state_dict(current)
    column = target.network.network[0].weight[:, 2]
    if torch.count_nonzero(column) != 0:
        raise RuntimeError("tau_log column is not exactly zero after transplant")


def first_layer_column_norms(layer: MultichannelLayer) -> dict[str, float]:
    """Евклидовы нормы столбцов первого слоя: ``x``, ``τ_linear``, ``τ_log``."""
    if not isinstance(layer.network, MultichannelMLP):
        raise TypeError("column norms are defined for MultichannelMLP")
    weight = layer.network.network[0].weight.detach()
    return {name: float(torch.linalg.vector_norm(weight[:, index]).cpu()) for index, name in enumerate(COLUMN_NAMES)}


def _one_layer(
    x_min: float,
    x_max: float,
    *,
    problem: TwoLayerTransient,
    hidden_dim: int,
    num_hidden_layers: int,
    alpha: float,
) -> MultichannelLayer:
    return MultichannelLayer(
        problem,
        x_min,
        x_max,
        linear_map(problem),
        logarithmic_map(problem, alpha),
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers,
    )


def _copy_time_map(time_map: TimeMap) -> TimeMap:
    return TimeMap(
        time_map.kind,
        float(time_map.t_min),
        float(time_map.t_max),
        alpha=float(time_map.alpha),
        gamma=float(time_map.gamma),
    )


def _check_pair(x: Tensor, t: Tensor) -> None:
    if x.ndim != 2 or x.shape[1] != 1 or t.shape != x.shape:
        raise ValueError(f"x and t must both have shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}")
