"""Невязка одномерного уравнения теплопроводности.

Запись постановки:

    ρ c T_t = ∂_x(k(T) T_x) + q

При k = k(T) дивергенция раскрывается полностью:

    ∂_x(k T_x) = k T_xx + (dk/dT) (T_x)^2

Второе слагаемое удерживается и в явной формуле, и в форме потока
``σ = k(T) T_x``, ``∂_x σ``.
"""

from __future__ import annotations

from torch import Tensor

from thermal_protection.physics.derivatives import partial


def conduction_divergence(temperature_x: Tensor, temperature_xx: Tensor, conductivity: Tensor, conductivity_derivative: Tensor) -> Tensor:
    """Раскрытая дивергенция ``∂_x(k(T) T_x)``."""
    return conductivity * temperature_xx + conductivity_derivative * temperature_x.square()


def flux_divergence(temperature: Tensor, temperature_x: Tensor, coordinate: Tensor, conductivity: Tensor) -> Tensor:
    """Дивергенция потока ``σ = k(T) T_x`` одним дифференцированием.

    Если ``conductivity`` зависит от ``temperature``, autograd сам добавляет
    член ``(dk/dT) (T_x)^2``.
    """
    flux = conductivity * temperature_x
    return partial(flux, coordinate)


def linear_heat_residual(temperature_t: Tensor, temperature_xx: Tensor, diffusivity: float, source: Tensor | None = None) -> Tensor:
    """Невязка ``T_t - a T_xx - q`` при постоянной температуропроводности."""
    residual = temperature_t - diffusivity * temperature_xx
    if source is not None:
        residual = residual - source
    return residual


def nonlinear_heat_residual(
    temperature_t: Tensor,
    flux_div: Tensor,
    volumetric_heat_capacity: float,
    source: Tensor | None = None,
) -> Tensor:
    """Невязка ``ρ c T_t - ∂_x(k T_x) - q``."""
    residual = volumetric_heat_capacity * temperature_t - flux_div
    if source is not None:
        residual = residual - source
    return residual
