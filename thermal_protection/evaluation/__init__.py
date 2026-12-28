"""Метрики поля температуры на независимой сетке."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class FieldMetrics:
    mae: float
    rmse: float
    max_abs: float
    relative_l2: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def field_metrics(predicted: np.ndarray, reference: np.ndarray) -> FieldMetrics:
    predicted_flat = np.asarray(predicted, dtype=np.float64).ravel()
    reference_flat = np.asarray(reference, dtype=np.float64).ravel()
    if predicted_flat.shape != reference_flat.shape:
        raise ValueError(
            f"predicted and reference shapes differ: {predicted_flat.shape} vs {reference_flat.shape}"
        )
    error = predicted_flat - reference_flat
    centered = reference_flat - reference_flat.mean()
    denominator = np.linalg.norm(centered)
    relative = float(np.linalg.norm(error) / denominator) if denominator > 0.0 else float(np.linalg.norm(error))
    return FieldMetrics(
        mae=float(np.mean(np.abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        max_abs=float(np.max(np.abs(error))),
        relative_l2=relative,
    )


def predict_field(model: nn.Module, x: np.ndarray, t: np.ndarray, device: torch.device) -> np.ndarray:
    """Вернуть ``T`` формы ``(len(t), len(x))``."""
    time_grid, space_grid = np.meshgrid(t, x, indexing="ij")
    x_tensor = torch.tensor(space_grid.reshape(-1, 1), dtype=torch.float32, device=device)
    t_tensor = torch.tensor(time_grid.reshape(-1, 1), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        predicted = model(x_tensor, t_tensor).detach().cpu().numpy()
    return predicted.reshape(time_grid.shape)
