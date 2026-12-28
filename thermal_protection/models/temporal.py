"""Четыре сети временной декомпозиции.

Каждая сеть — существующая ``CoordinateMLP``. Класс не меняется и эксперименты
1–4 продолжают создавать его с прежними границами. Локальное время сегмента
отображается в ``[-1, 1]`` буферами ``t_min`` и ``t_span``:

``τ = (t - t_a) / (t_b - t_a)`` лежит в ``[0, 1]``,
а вход сети равен ``2τ - 1``.

Пространственный слой масштабируется так же, на своём отрезке. Фиктивных
физических переменных нет: вход по-прежнему ``(x, t)``.
"""

from __future__ import annotations

from torch import nn

from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.multilayer import TwoLayerTransient


class TemporalDecomposition(nn.Module):
    """Две сети на раннем отрезке времени и две на позднем.

    ``early_*`` определены на ``[t_min, t_cut]``, ``late_*`` — на ``[t_cut, t_final]``.
    На самом разрезе ранний вход времени равен ``+1``, поздний равен ``-1``.
    """

    def __init__(
        self,
        problem: TwoLayerTransient,
        t_cut: float,
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
    ) -> None:
        super().__init__()
        if not problem.t_min < float(t_cut) < problem.t_final:
            raise ValueError("t_cut must lie strictly inside the time interval")
        self.t_cut = float(t_cut)
        self.early_layer_1 = _network(
            problem.x_left,
            problem.interface,
            problem.t_min,
            self.t_cut,
            hidden_dim,
            num_hidden_layers,
        )
        self.early_layer_2 = _network(
            problem.interface,
            problem.x_right,
            problem.t_min,
            self.t_cut,
            hidden_dim,
            num_hidden_layers,
        )
        self.late_layer_1 = _network(
            problem.x_left,
            problem.interface,
            self.t_cut,
            problem.t_final,
            hidden_dim,
            num_hidden_layers,
        )
        self.late_layer_2 = _network(
            problem.interface,
            problem.x_right,
            self.t_cut,
            problem.t_final,
            hidden_dim,
            num_hidden_layers,
        )

    def named_networks(self) -> dict[str, nn.Module]:
        return {
            "early_layer_1": self.early_layer_1,
            "early_layer_2": self.early_layer_2,
            "late_layer_1": self.late_layer_1,
            "late_layer_2": self.late_layer_2,
        }

    def early_parameters(self) -> list[nn.Parameter]:
        return list(self.early_layer_1.parameters()) + list(self.early_layer_2.parameters())

    def late_parameters(self) -> list[nn.Parameter]:
        return list(self.late_layer_1.parameters()) + list(self.late_layer_2.parameters())


def _network(
    x_min: float,
    x_max: float,
    t_min: float,
    t_max: float,
    hidden_dim: int,
    num_hidden_layers: int,
) -> CoordinateMLP:
    return CoordinateMLP(
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers,
        x_min=x_min,
        x_max=x_max,
        t_min=t_min,
        t_max=t_max,
    )
