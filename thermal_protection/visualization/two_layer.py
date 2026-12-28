"""Графики стационарной двухслойной задачи."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.evaluation.two_layer import TwoLayerEvaluation
from thermal_protection.physics.multilayer import TwoLayerSteady
from thermal_protection.training.two_layer import TwoLayerHistory


def save_two_layer_temperature(result: TwoLayerEvaluation, problem: TwoLayerSteady, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    _mark_interface(axis, problem.interface)
    axis.plot(result.x_1, problem.temperature_numpy(result.x_1), color="black", linewidth=1.8, label="эталон")
    axis.plot(result.x_2, problem.temperature_numpy(result.x_2), color="black", linewidth=1.8)
    axis.plot(result.x_1, result.temperature_1, linestyle="--", label="PINN, слой 1")
    axis.plot(result.x_2, result.temperature_2, linestyle="--", label="PINN, слой 2")
    axis.set_xlabel("x")
    axis.set_ylabel("T")
    axis.set_title("Температура двух слоёв")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_two_layer_error(result: TwoLayerEvaluation, problem: TwoLayerSteady, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    _mark_interface(axis, problem.interface)
    axis.plot(result.x, np.abs(result.predicted - result.exact), color="tab:red")
    axis.set_xlabel("x")
    axis.set_ylabel("|T_pred − T_exact|")
    axis.set_title("Абсолютная ошибка температуры")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_two_layer_derivative(result: TwoLayerEvaluation, problem: TwoLayerSteady, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    _mark_interface(axis, problem.interface)
    axis.plot(result.x_1, np.full_like(result.x_1, problem.slope_1), color="black", linewidth=1.5, label="эталон")
    axis.plot(result.x_2, np.full_like(result.x_2, problem.slope_2), color="black", linewidth=1.5)
    axis.plot(result.x_1, result.derivative_1, linestyle="--", label="dT1/dx")
    axis.plot(result.x_2, result.derivative_2, linestyle="--", label="dT2/dx")
    axis.set_xlabel("x")
    axis.set_ylabel("dT/dx")
    axis.set_title("Производная по слоям")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_two_layer_flux(result: TwoLayerEvaluation, problem: TwoLayerSteady, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    _mark_interface(axis, problem.interface)
    axis.plot(result.x_1, np.full_like(result.x_1, problem.flux), color="black", linewidth=1.5, label="эталон A")
    axis.plot(result.x_2, np.full_like(result.x_2, problem.flux), color="black", linewidth=1.5)
    axis.plot(result.x_1, result.flux_1, linestyle="--", label="k1 dT1/dx")
    axis.plot(result.x_2, result.flux_2, linestyle="--", label="k2 dT2/dx")
    axis.set_xlabel("x")
    axis.set_ylabel("k dT/dx")
    axis.set_title("Тепловой поток")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_two_layer_history(history: TwoLayerHistory, path: Path) -> None:
    epochs = np.arange(len(history.total))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    series = (
        ("взвешенная сумма", history.total),
        ("уравнение, слой 1", history.physics_1),
        ("уравнение, слой 2", history.physics_2),
        ("границы", history.boundary),
        ("стык температуры", history.interface_temperature),
        ("стык потока", history.interface_flux),
    )
    for label, values in series:
        axis.semilogy(epochs, _positive(values), label=label)
    axis.set_xlabel("шаг")
    axis.set_ylabel("потеря")
    axis.set_title("Компоненты функции потерь")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _mark_interface(axis: plt.Axes, interface: float) -> None:
    axis.axvline(interface, color="gray", linestyle=":", linewidth=1.2, label="стык")


def _positive(values: list[float]) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=np.float64), 1e-16)
