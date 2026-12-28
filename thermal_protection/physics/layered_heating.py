"""Постановки серии 5 для двух слоёв с известными ``k_i(T)`` и ``C_i(T)``.

Уравнение каждого слоя: ``C_i(T) T_t = ∂_x(k_i(T) T_x) + s_i(x, t)``.
Поток проекта ``q = k T_x``, знак на стыке не переворачивается.
Правый торец — Дирихле либо теплоизоляция (``right is None``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import brentq
from torch import Tensor

from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.tps_materials import (
    INCH,
    LI900_CONDUCTIVITY,
    LI900_DENSITY,
    LI900_SPECIFIC_HEAT,
    SIP_CONDUCTIVITY,
    SIP_DENSITY,
    SIP_SPECIFIC_HEAT,
    PolynomialMaterial,
    fit_table,
)

SpaceField = Callable[[Tensor], Tensor]
SpaceTimeField = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class LayeredProblem:
    name: str
    interface: float
    t_final: float
    material_1: PolynomialMaterial
    material_2: PolynomialMaterial
    initial_1: SpaceField
    initial_2: SpaceField
    left: Callable[[Tensor], Tensor]
    right: Callable[[Tensor], Tensor] | None
    n_cells: int
    gate_scale: float
    source_1: SpaceTimeField | None = None
    source_2: SpaceTimeField | None = None
    exact_1: SpaceTimeField | None = None
    exact_2: SpaceTimeField | None = None
    contact_resistance: float = 0.0
    info: dict[str, object] = field(default_factory=dict)

    @property
    def has_exact(self) -> bool:
        return self.exact_1 is not None and self.exact_2 is not None


def quintic_ramp(t: Tensor, duration: float) -> Tensor:
    """Гладкий подъём от 0 до 1: первая и вторая производные в нуле равны нулю."""
    s = torch.clamp(t / duration, 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def sine_problem(k1: float = 1.0, k2: float = 5.0) -> LayeredProblem:
    """Постановка эксперимента 4: угол ``(ξ, 0)`` несовместен при ``k1 ≠ k2``."""

    def initial(x: Tensor) -> Tensor:
        return torch.sin(math.pi * x)

    return LayeredProblem(
        name="sine",
        interface=0.5,
        t_final=0.1,
        material_1=PolynomialMaterial((k1,)),
        material_2=PolynomialMaterial((k2,)),
        initial_1=initial,
        initial_2=initial,
        left=torch.zeros_like,
        right=torch.zeros_like,
        n_cells=800,
        gate_scale=1.0,
        info={"k1": k1, "k2": k2},
    )


def eigenmode_problem(k1: float = 1.0, k2: float = 5.0) -> LayeredProblem:
    """Та же область и те же ``k``, начальное поле — первая мода пакета.

    ``(k φ')' = -μ φ`` с непрерывными ``φ`` и ``k φ'``. Поэтому ``T_t``
    непрерывна на стыке уже при ``t = 0``, и ``T = e^{-μ t} φ(x)`` — точное решение.
    """

    def condition(a: float) -> float:
        b = a * math.sqrt(k1 / k2)
        return k1 * a / math.tan(a / 2.0) + k2 * b / math.tan(b / 2.0)

    a = float(brentq(condition, math.pi * 1e-3, 2.0 * math.pi - 1e-9, xtol=1e-14))
    b = a * math.sqrt(k1 / k2)
    mu = k1 * a * a
    ratio = math.sin(a / 2.0) / math.sin(b / 2.0)

    def mode_1(x: Tensor) -> Tensor:
        return torch.sin(a * x)

    def mode_2(x: Tensor) -> Tensor:
        return ratio * torch.sin(b * (1.0 - x))

    return LayeredProblem(
        name="eigenmode",
        interface=0.5,
        t_final=0.1,
        material_1=PolynomialMaterial((k1,)),
        material_2=PolynomialMaterial((k2,)),
        initial_1=mode_1,
        initial_2=mode_2,
        left=torch.zeros_like,
        right=torch.zeros_like,
        n_cells=800,
        gate_scale=1.0,
        exact_1=lambda x, t: mode_1(x) * torch.exp(-mu * t),
        exact_2=lambda x, t: mode_2(x) * torch.exp(-mu * t),
        info={"k1": k1, "k2": k2, "mu": mu},
    )


def truncated_sine_problem(k1: float = 1.0, k2: float = 5.0, n_modes: int = 5) -> LayeredProblem:
    """``sin(πx)``, спроецированный на первые моды пакета.

    Поле близко к старту ``sine_problem``, но конечная сумма мод согласована на
    стыке. Так влияние несовместности отделяется от сложности решения.
    """
    ratio = math.sqrt(k1 / k2)

    def condition(a: float) -> float:
        b = a * ratio
        return k1 * a * math.cos(a / 2) * math.sin(b / 2) + k2 * b * math.cos(b / 2) * math.sin(a / 2)

    grid = np.linspace(0.1, 4.0 * math.pi * (n_modes + 1), 4000)
    values = [condition(a) for a in grid]
    roots = [
        float(brentq(condition, low, high, xtol=1e-14))
        for low, high, f_low, f_high in zip(grid[:-1], grid[1:], values[:-1], values[1:])
        if f_low * f_high < 0.0
    ][:n_modes]

    nodes, node_weights = np.polynomial.legendre.leggauss(200)
    left_x, right_x = 0.25 * (nodes + 1.0), 0.5 + 0.25 * (nodes + 1.0)
    modes = []
    for a in roots:
        b = a * ratio
        scale_1, scale_2 = math.sin(b / 2), math.sin(a / 2)
        phi_1, phi_2 = scale_1 * np.sin(a * left_x), scale_2 * np.sin(b * (1.0 - right_x))
        projection = np.sum(node_weights * (phi_1 * np.sin(np.pi * left_x) + phi_2 * np.sin(np.pi * right_x)))
        amplitude = float(projection / np.sum(node_weights * (phi_1**2 + phi_2**2)))
        modes.append((a, b, amplitude * scale_1, amplitude * scale_2, k1 * a * a))

    def exact_1(x: Tensor, t: Tensor) -> Tensor:
        return sum(c * torch.sin(a * x) * torch.exp(-mu * t) for a, _, c, _, mu in modes)

    def exact_2(x: Tensor, t: Tensor) -> Tensor:
        return sum(c * torch.sin(b * (1.0 - x)) * torch.exp(-mu * t) for _, b, _, c, mu in modes)

    return LayeredProblem(
        name=f"sine_modes_{n_modes}",
        interface=0.5,
        t_final=0.1,
        material_1=PolynomialMaterial((k1,)),
        material_2=PolynomialMaterial((k2,)),
        initial_1=lambda x: exact_1(x, torch.zeros_like(x)),
        initial_2=lambda x: exact_2(x, torch.zeros_like(x)),
        left=torch.zeros_like,
        right=torch.zeros_like,
        n_cells=800,
        gate_scale=1.0,
        exact_1=exact_1,
        exact_2=exact_2,
        info={"k1": k1, "k2": k2, "n_modes": n_modes, "mu": [mode[-1] for mode in modes]},
    )


def heating_problem(contrast: float = 5.0, beta: float = 0.0) -> LayeredProblem:
    """Плавный нагрев левого торца, холодный правый, ``k_i = k_i0 (1 + β T)``."""
    t_final = 0.3
    ramp = 0.15
    return LayeredProblem(
        name=f"heating_c{contrast:g}_b{beta:g}",
        interface=0.5,
        t_final=t_final,
        material_1=PolynomialMaterial((1.0, beta)),
        material_2=PolynomialMaterial((contrast, contrast * beta)),
        initial_1=torch.zeros_like,
        initial_2=torch.zeros_like,
        left=lambda t: quintic_ramp(t, ramp),
        right=torch.zeros_like,
        n_cells=800,
        gate_scale=t_final,
        info={"contrast": contrast, "beta": beta, "ramp": ramp},
    )


def manufactured_problem() -> LayeredProblem:
    """Точное кусочное поле при ``k1 = 1 + 0.5 T`` и ``k2 = 5 (1 - 0.3 T)``.

    Общие след ``T_ξ(t)`` и поток ``q_ξ(t)`` заданы, наклон каждого слоя равен
    ``q_ξ / k_i(T_ξ)``. Источник получается подстановкой поля в уравнение.
    """
    xi = 0.5
    material_1 = PolynomialMaterial((1.0, 0.5))
    material_2 = PolynomialMaterial((5.0, -1.5))

    def trace(t: Tensor) -> Tensor:
        return 0.4 + 0.3 * torch.sin(math.pi * t)

    def flux(t: Tensor) -> Tensor:
        return -(1.0 + t)

    def exact(material: PolynomialMaterial, x: Tensor, t: Tensor, curvature: Tensor) -> Tensor:
        level = trace(t)
        distance = x - xi
        slope = flux(t) / material.thermal_conductivity(level)
        return level + slope * torch.sin(math.pi * distance) / math.pi + curvature * distance**2

    def exact_1(x: Tensor, t: Tensor) -> Tensor:
        return exact(material_1, x, t, 0.4 * torch.cos(2.0 * t))

    def exact_2(x: Tensor, t: Tensor) -> Tensor:
        return exact(material_2, x, t, torch.full_like(t, -0.2))

    return LayeredProblem(
        name="manufactured",
        interface=xi,
        t_final=0.5,
        material_1=material_1,
        material_2=material_2,
        initial_1=lambda x: exact_1(x, torch.zeros_like(x)),
        initial_2=lambda x: exact_2(x, torch.zeros_like(x)),
        left=lambda t: exact_1(torch.zeros_like(t), t),
        right=lambda t: exact_2(torch.ones_like(t), t),
        n_cells=800,
        gate_scale=0.5,
        source_1=source_from_field(exact_1, material_1),
        source_2=source_from_field(exact_2, material_2),
        exact_1=exact_1,
        exact_2=exact_2,
        info={"k1": "1 + 0.5 T", "k2": "5 (1 - 0.3 T)"},
    )


def source_from_field(solution: SpaceTimeField, material: PolynomialMaterial) -> SpaceTimeField:
    """``s = C(T) T_t - ∂_x(k(T) T_x)`` через autograd в ``float64``."""

    def source(x: Tensor, t: Tensor) -> Tensor:
        with torch.enable_grad():
            x64 = x.detach().to(torch.float64).requires_grad_(True)
            t64 = t.detach().to(torch.float64).requires_grad_(True)
            temperature = solution(x64, t64)
            temperature_t = partial(temperature, t64)
            flux = material.thermal_conductivity(temperature) * partial(temperature, x64)
            value = material.volumetric_heat_capacity(temperature) * temperature_t - partial(flux, x64)
        return value.detach().to(x.dtype)

    return source


def tps_problem(
    tile_inches: float = 2.0,
    pad_inches: float = 0.16,
    initial_kelvin: float = 300.0,
    peak_kelvin: float = 1300.0,
    duration_seconds: float = 2000.0,
    ramp_seconds: float = 600.0,
    insulated_back: bool = False,
) -> LayeredProblem:
    """Плитка LI-900 на подложке SIP, нагрев поверхности, конструкция держит 300 К.

    ``θ = (T - T_init) / (T_peak - T_init)``, ``x̂ = x / L``, ``t̂ = t / t_final``.
    Коэффициент при диффузии: ``k t_final / (C_ref L²)``.

    С теплоизолированной тыльной стороной (``insulated_back``) стык при этих
    параметрах нагревается до 927 К: это выше таблиц SIP (700 К) и его предела 506 К.
    """
    length = (tile_inches + pad_inches) * INCH
    scale = peak_kelvin - initial_kelvin
    fits = {
        "tile_k": fit_table(LI900_CONDUCTIVITY, 3, 250.0, 1650.0, initial_kelvin, scale),
        "tile_c": fit_table(LI900_SPECIFIC_HEAT, 4, 250.0, 1540.0, initial_kelvin, scale),
        "pad_k": fit_table(SIP_CONDUCTIVITY, 2, 250.0, 700.0, initial_kelvin, scale),
        "pad_c": fit_table(SIP_SPECIFIC_HEAT, 1, 250.0, 700.0, initial_kelvin, scale),
    }
    capacity_reference = LI900_DENSITY * 1150.0
    diffusion_scale = duration_seconds / (capacity_reference * length**2)

    def material(prefix: str, density: float) -> PolynomialMaterial:
        return PolynomialMaterial(
            conductivity=tuple(value * diffusion_scale for value in fits[f"{prefix}_k"].coefficients),
            capacity=tuple(value * density / capacity_reference for value in fits[f"{prefix}_c"].coefficients),
            name=prefix,
        )

    tile = material("tile", LI900_DENSITY)
    pad = material("pad", SIP_DENSITY)
    tile.require_positive(0.0, 1.0)
    pad.require_positive(0.0, 0.4)
    ramp = ramp_seconds / duration_seconds
    return LayeredProblem(
        name="li900_sip",
        interface=tile_inches / (tile_inches + pad_inches),
        t_final=1.0,
        material_1=tile,
        material_2=pad,
        initial_1=torch.zeros_like,
        initial_2=torch.zeros_like,
        left=lambda t: quintic_ramp(t, ramp),
        right=None if insulated_back else torch.zeros_like,
        n_cells=810,
        gate_scale=1.0,
        info={
            "tile": "LI-900",
            "pad": "SIP (Nomex felt)",
            "source": "NASA Ames TPSX, id=1 and id=11, 1 atm",
            "tile_mm": tile_inches * INCH * 1e3,
            "pad_mm": pad_inches * INCH * 1e3,
            "length_m": length,
            "contact_resistance_unit": length * diffusion_scale,
            "initial_kelvin": initial_kelvin,
            "temperature_scale_kelvin": scale,
            "duration_seconds": duration_seconds,
            "ramp_seconds": ramp_seconds,
            "back_side": "insulated" if insulated_back else "held at initial temperature",
            "fit_max_relative_error": {key: fit.max_relative_error for key, fit in fits.items()},
            "fit_range_kelvin": {key: [fit.t_min, fit.t_max] for key, fit in fits.items()},
        },
    )


CASES: dict[str, Callable[[], LayeredProblem]] = {
    "E5.1_sine": sine_problem,
    "E5.1_eigenmode": eigenmode_problem,
    "E5.1_sine_5_modes": truncated_sine_problem,
    "E5.2_heating_const_k": lambda: heating_problem(5.0, 0.0),
    "E5.3_manufactured_k_of_T": manufactured_problem,
    "E5.4_li900_sip": tps_problem,
    "E5.5_c5_b0.5": lambda: heating_problem(5.0, 0.5),
    "E5.5_c5_b1": lambda: heating_problem(5.0, 1.0),
    "E5.5_c2_b0.5": lambda: heating_problem(2.0, 0.5),
    "E5.5_c20_b0.5": lambda: heating_problem(20.0, 0.5),
}
