"""Производные сети и аналитических полей через autograd."""

from __future__ import annotations

import torch
from torch import Tensor


def partial(outputs: Tensor, inputs: Tensor) -> Tensor:
    """Вернуть d(outputs)/d(inputs), сохраняя граф для второй производной.

    ``inputs`` обязан быть листом с ``requires_grad``. Форма результата
    совпадает с формой ``inputs``.
    """
    if outputs.shape[0] != inputs.shape[0]:
        raise ValueError(
            "outputs and inputs must have the same batch size, "
            f"got {outputs.shape} and {inputs.shape}"
        )
    if not inputs.requires_grad:
        raise ValueError("partial expects inputs.requires_grad=True")
    (derivative,) = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )
    return derivative
