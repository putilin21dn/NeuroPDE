"""Сохранение графиков обучения и ошибки."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermal_protection.training import TrainHistory


def save_loss_history(history: TrainHistory, path: Path) -> None:
    epochs = np.arange(len(history.total))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.semilogy(epochs, _positive(history.total), label="взвешенная сумма")
    axis.semilogy(epochs, _positive(history.physics), label="уравнение")
    axis.semilogy(epochs, _positive(history.boundary), label="граница")
    axis.semilogy(epochs, _positive(history.initial), label="начальное условие")
    axis.set_xlabel("шаг")
    axis.set_ylabel("потеря")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_time_slices(
    x: np.ndarray,
    t: np.ndarray,
    predicted: np.ndarray,
    reference: np.ndarray,
    path: Path,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for time_value in (t[0], t[len(t) // 3], t[2 * len(t) // 3], t[-1]):
        index = int(np.argmin(np.abs(t - time_value)))
        axis.plot(x, reference[index], color="black", linewidth=1.5)
        axis.plot(x, predicted[index], linestyle="--", label=f"t = {t[index]:.2f}")
    axis.plot([], [], color="black", label="эталон")
    axis.set_xlabel("x")
    axis.set_ylabel("T")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_error_heatmap(x: np.ndarray, t: np.ndarray, error: np.ndarray, path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    image = axis.pcolormesh(x, t, error, shading="auto", cmap="coolwarm")
    axis.set_xlabel("x")
    axis.set_ylabel("t")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="T_pred − T_ref")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _positive(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.maximum(array, 1e-16)
