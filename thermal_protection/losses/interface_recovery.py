"""Дополнительные интерфейсные члены поверх неизменной потери E4.10.

``L = L_base + λ_T MSE(T1 - T2) + λ_q MSE(k1 T1_x - k2 T2_x)``.

``L_base`` сюда только прибавляется. Непрерывности ``T_t``, контактного
сопротивления и новых материальных параметров нет. Поток ``q = k ∂T/∂x``
считается autograd и на стыке знак не меняет. FD-поле в модуль не входит.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from thermal_protection.collocation.interface_times import InterfaceSample
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerTransient


@dataclass
class InterfacePenalty:
    temperature: Tensor
    flux: Tensor
    temperature_early: Tensor
    temperature_late: Tensor
    flux_early: Tensor
    flux_late: Tensor


def interface_mse(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    x: Tensor,
    t: Tensor,
    problem: TwoLayerTransient,
) -> tuple[Tensor, Tensor]:
    """``MSE(T1 - T2)`` и ``MSE(k1 T1_x - k2 T2_x)`` на одном и том же ``(x, t)``.

    Обе сети вызываются с этим же тензором ``x``. Производная — ``partial``,
    то есть ``autograd.grad`` с сохранённым графом.
    """
    _require_interface_coordinate(x, t, problem)
    temperature_1 = model_layer_1(x, t)
    temperature_2 = model_layer_2(x, t)
    if temperature_1.shape != temperature_2.shape:
        raise RuntimeError("interface temperatures have different shapes")
    temperature = torch.mean((temperature_1 - temperature_2).square())
    flux_1 = float(problem.conductivity_1) * partial(temperature_1, x)
    flux_2 = float(problem.conductivity_2) * partial(temperature_2, x)
    flux = torch.mean((flux_1 - flux_2).square())
    if not bool(torch.isfinite(temperature.detach())) or not bool(torch.isfinite(flux.detach())):
        raise RuntimeError("interface penalty is not finite")
    return temperature, flux


def interface_penalties(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    sample: InterfaceSample,
    problem: TwoLayerTransient,
) -> InterfacePenalty:
    """Полный MSE и его ранний и поздний блоки. В потерю обучения входит только полный MSE.

    Прямой проход один: ранние блоки — срезы тех же разностей, а не новая выборка.
    """
    if sample.x.shape[0] != sample.n_early + sample.n_late:
        raise RuntimeError("interface gap length does not match the sample")
    _require_interface_coordinate(sample.x, sample.t, problem)
    temperature_1 = model_layer_1(sample.x, sample.t)
    temperature_2 = model_layer_2(sample.x, sample.t)
    if temperature_1.shape != temperature_2.shape:
        raise RuntimeError("interface temperatures have different shapes")
    temperature_gap = temperature_1 - temperature_2
    flux_gap = float(problem.conductivity_1) * partial(temperature_1, sample.x) - float(problem.conductivity_2) * partial(
        temperature_2, sample.x
    )
    temperature = torch.mean(temperature_gap.square())
    flux = torch.mean(flux_gap.square())
    if not bool(torch.isfinite(temperature.detach())) or not bool(torch.isfinite(flux.detach())):
        raise RuntimeError("interface penalty is not finite")
    return InterfacePenalty(
        temperature=temperature,
        flux=flux,
        temperature_early=_block_mse(temperature_gap, 0, sample.n_early),
        temperature_late=_block_mse(temperature_gap, sample.n_early, temperature_gap.shape[0]),
        flux_early=_block_mse(flux_gap, 0, sample.n_early),
        flux_late=_block_mse(flux_gap, sample.n_early, flux_gap.shape[0]),
    )


def recovery_total(
    base: Tensor,
    temperature: Tensor,
    flux: Tensor,
    lambda_temperature: float,
    lambda_flux: float,
) -> Tensor:
    """``L_base`` плюс те дополнительные члены, у которых коэффициент положительный.

    Нулевой коэффициент член не подключает: вариант температуры не гоняет
    граф потока, и наоборот. Отрицательные коэффициенты запрещены.
    """
    if base.ndim != 0 or temperature.ndim != 0 or flux.ndim != 0:
        raise ValueError("recovery terms must be scalar losses")
    if not math.isfinite(lambda_temperature) or lambda_temperature < 0.0:
        raise ValueError("lambda_temperature must be finite and non-negative")
    if not math.isfinite(lambda_flux) or lambda_flux < 0.0:
        raise ValueError("lambda_flux must be finite and non-negative")
    if not bool(torch.isfinite(base.detach())):
        raise RuntimeError("base loss is not finite")
    total = base
    if lambda_temperature > 0.0:
        if not bool(torch.isfinite(temperature.detach())):
            raise RuntimeError("temperature penalty is not finite")
        if temperature.device != base.device or temperature.dtype != base.dtype:
            raise RuntimeError("temperature penalty does not match the base loss")
        total = total + float(lambda_temperature) * temperature
    if lambda_flux > 0.0:
        if not bool(torch.isfinite(flux.detach())):
            raise RuntimeError("flux penalty is not finite")
        if flux.device != base.device or flux.dtype != base.dtype:
            raise RuntimeError("flux penalty does not match the base loss")
        total = total + float(lambda_flux) * flux
    if not bool(torch.isfinite(total.detach())):
        raise RuntimeError("recovery loss is not finite")
    return total


def lambda_from_gradient_fraction(fraction: float, grad_base: float, grad_component: float) -> float:
    """``λ``, при котором ``||∇(λ L)|| = fraction * ||∇ L_base||`` на линейном члене.

    Для постоянного ``λ`` норма градиента однородна, поэтому
    ``λ = fraction * ||∇ L_base|| / ||∇ L||``. Коэффициент замораживается.
    ``log_sigma`` и пересчёт по ходу обучения здесь не используются.
    """
    if not math.isfinite(fraction) or fraction <= 0.0:
        raise ValueError("fraction must be finite and positive")
    if not math.isfinite(grad_base) or grad_base <= 0.0:
        raise ValueError("base gradient norm must be finite and positive")
    if not math.isfinite(grad_component) or grad_component <= 0.0:
        raise ValueError("component gradient norm must be finite and positive")
    value = float(fraction) * float(grad_base) / float(grad_component)
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError("lambda from the gradient fraction is not finite and positive")
    return value


def _require_interface_coordinate(x: Tensor, t: Tensor, problem: TwoLayerTransient) -> None:
    if x.shape != t.shape or x.ndim != 2 or x.shape[1] != 1:
        raise ValueError(f"x and t must have shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}")
    if not x.requires_grad:
        raise ValueError("interface flux needs x.requires_grad")
    if x.device != t.device or x.dtype != t.dtype:
        raise RuntimeError("interface x and t disagree on device or dtype")
    if not bool(torch.isfinite(x.detach()).all()) or not bool(torch.isfinite(t.detach()).all()):
        raise RuntimeError("interface coordinates are not finite")
    gap = float((x.detach() - float(problem.interface)).abs().max())
    if gap != 0.0:
        raise RuntimeError("interface loss received coordinates that are not ξ")


def _block_mse(gap: Tensor, start: int, stop: int) -> Tensor:
    block = gap[start:stop]
    if block.numel() == 0:
        raise RuntimeError("interface block is empty")
    value = torch.mean(block.square())
    if not bool(torch.isfinite(value.detach())):
        raise RuntimeError("interface block MSE is not finite")
    return value
