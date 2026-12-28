"""Метрики стационарного двухслойного поля на независимой сетке."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from thermal_protection.evaluation import FieldMetrics, field_metrics
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerSteady

_FLUX_EPSILON = 1e-12


@dataclass
class TwoLayerEvaluation:
    x: np.ndarray
    predicted: np.ndarray
    exact: np.ndarray
    x_1: np.ndarray
    temperature_1: np.ndarray
    derivative_1: np.ndarray
    flux_1: np.ndarray
    x_2: np.ndarray
    temperature_2: np.ndarray
    derivative_2: np.ndarray
    flux_2: np.ndarray
    field: FieldMetrics
    temperature_jump: float
    relative_temperature_jump: float
    flux_1_interface: float
    flux_2_interface: float
    relative_flux_mismatch: float
    left_boundary_abs: float
    right_boundary_abs: float
    flux_1_max_abs_error: float
    flux_2_max_abs_error: float

    def as_dict(self) -> dict[str, object]:
        return {
            "field": self.field.as_dict(),
            "temperature_jump": self.temperature_jump,
            "relative_temperature_jump": self.relative_temperature_jump,
            "flux_1_interface": self.flux_1_interface,
            "flux_2_interface": self.flux_2_interface,
            "relative_flux_mismatch": self.relative_flux_mismatch,
            "left_boundary_abs": self.left_boundary_abs,
            "right_boundary_abs": self.right_boundary_abs,
            "flux_1_max_abs_error": self.flux_1_max_abs_error,
            "flux_2_max_abs_error": self.flux_2_max_abs_error,
        }


def evaluate_two_layer(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerSteady,
    device: torch.device,
    n_points: int = 401,
) -> TwoLayerEvaluation:
    """Сравнить обе сети с кусочно-линейным эталоном.

    Сетка включает стык. Слева от стыка ответ берётся у первой сети, справа —
    у второй. Значение ровно на стыке в полевой метрике — среднее двух сетей,
    а скачок температур считается отдельно и в это среднее не прячется.
    """
    if n_points < 5:
        raise ValueError("n_points must be at least 5")
    x = np.linspace(problem.x_left, problem.x_right, n_points)
    exact = problem.temperature_numpy(x)
    on_left = x < problem.interface
    on_right = x > problem.interface
    on_interface = np.isclose(x, problem.interface)
    predicted = np.empty_like(exact)
    predicted[on_left] = _predict(model_layer_1, x[on_left], device)
    predicted[on_right] = _predict(model_layer_2, x[on_right], device)

    x_1 = np.linspace(problem.x_left, problem.interface, n_points // 2)
    x_2 = np.linspace(problem.interface, problem.x_right, n_points // 2)
    derivative_1, value_1 = _differentiate(model_layer_1, x_1, device)
    derivative_2, value_2 = _differentiate(model_layer_2, x_2, device)
    flux_1 = problem.conductivity_1 * derivative_1
    flux_2 = problem.conductivity_2 * derivative_2
    predicted[on_interface] = 0.5 * (float(value_1[-1]) + float(value_2[0]))

    interface = _interface_state(model_layer_1, model_layer_2, problem, device)
    left_boundary = abs(_predict(model_layer_1, np.asarray([problem.x_left]), device)[0] - problem.temperature_left)
    right_boundary = abs(_predict(model_layer_2, np.asarray([problem.x_right]), device)[0] - problem.temperature_right)
    return TwoLayerEvaluation(
        x=x,
        predicted=predicted,
        exact=exact,
        x_1=x_1,
        temperature_1=value_1,
        derivative_1=derivative_1,
        flux_1=flux_1,
        x_2=x_2,
        temperature_2=value_2,
        derivative_2=derivative_2,
        flux_2=flux_2,
        field=field_metrics(predicted, exact),
        temperature_jump=interface["temperature_jump"],
        relative_temperature_jump=interface["relative_temperature_jump"],
        flux_1_interface=interface["flux_1"],
        flux_2_interface=interface["flux_2"],
        relative_flux_mismatch=interface["relative_flux_mismatch"],
        left_boundary_abs=float(left_boundary),
        right_boundary_abs=float(right_boundary),
        flux_1_max_abs_error=float(np.max(np.abs(flux_1 - problem.flux))),
        flux_2_max_abs_error=float(np.max(np.abs(flux_2 - problem.flux))),
    )


def _predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1, 1), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        return model(tensor).detach().cpu().numpy().reshape(-1)


def _differentiate(model: nn.Module, x: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    tensor = torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1, 1), dtype=torch.float32, device=device)
    tensor = tensor.requires_grad_(True)
    model.eval()
    value = model(tensor)
    gradient = partial(value, tensor)
    return gradient.detach().cpu().numpy().reshape(-1), value.detach().cpu().numpy().reshape(-1)


def _interface_state(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerSteady,
    device: torch.device,
) -> dict[str, float]:
    x = torch.tensor([[problem.interface]], dtype=torch.float32, device=device, requires_grad=True)
    model_layer_1.eval()
    model_layer_2.eval()
    temperature_1 = model_layer_1(x)
    temperature_2 = model_layer_2(x)
    flux_1 = problem.conductivity_1 * partial(temperature_1, x)
    flux_2 = problem.conductivity_2 * partial(temperature_2, x)
    jump = torch.abs(temperature_1 - temperature_2)
    delta = abs(problem.temperature_right - problem.temperature_left)
    scale = torch.maximum(torch.maximum(torch.abs(flux_1), torch.abs(flux_2)), torch.tensor(_FLUX_EPSILON, device=device))
    mismatch = torch.abs(flux_1 - flux_2) / scale
    return {
        "temperature_jump": float(jump.detach().cpu()),
        "relative_temperature_jump": float((jump / delta).detach().cpu()) if delta > 0.0 else float("inf"),
        "flux_1": float(flux_1.detach().cpu()),
        "flux_2": float(flux_2.detach().cpu()),
        "relative_flux_mismatch": float(mismatch.detach().cpu()),
    }
