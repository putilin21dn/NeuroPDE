"""Аналитический контроль гладкой двухслойной задачи.

Оба слоя имеют ``k = ρ = c = 1``. Интерфейс остаётся в разбиении сети,
но не создаёт скачка коэффициента. Точное поле

``T(x, t) = sin(π x) exp(-π² t)``

удовлетворяет уравнению ``T_t = T_xx``, нулевым торцам и начальному синусу.
Поток в постановке проекта — ``q = k ∂T/∂x``, без минуса закона Фурье.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from thermal_protection.collocation.control_volumes import sample_evaluation_volumes, volumes_cross_interface
from thermal_protection.evaluation.conservative import evaluate_conservation
from thermal_protection.evaluation.early_time import TIME_RANGES, range_mask
from thermal_protection.evaluation.local_residual import DISTANCE_BINS
from thermal_protection.losses.conservative import (
    global_energy_statement,
    material_for_layer,
    quadrature_rule,
    strong_residual_values,
)
from thermal_protection.numerics.quadrature import analytic_quadrature_errors
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerFiniteDifferenceResult,
    TwoLayerMedium,
    cell_centers,
)

QUADRATURE_ORDERS = (4, 8, 16)
QUADRATURE_TOLERANCE = 1e-4
PDE_TOLERANCE = 1e-8
POINTWISE_TOLERANCE = 1e-12
ENERGY_TOLERANCE = 1e-6
REFERENCE_CELLS = 800
REFERENCE_TIMES = 4001


def smooth_problem() -> TwoLayerTransient:
    """Постановка эксперимента 4.6. Геометрия совпадает с экспериментом 4.5."""
    problem = TwoLayerTransient(
        x_left=0.0,
        x_right=1.0,
        interface=0.5,
        t_min=0.0,
        t_final=0.1,
        conductivity_1=1.0,
        conductivity_2=1.0,
        density_1=1.0,
        density_2=1.0,
        specific_heat_1=1.0,
        specific_heat_2=1.0,
        temperature_left=0.0,
        temperature_right=0.0,
        initial_amplitude=1.0,
        initial_profile="sine",
    )
    if abs((problem.x_right - problem.x_left) - 1.0) > 0.0:
        raise ValueError("the closed form assumes the unit interval")
    if not problem.layers_are_identical:
        raise ValueError("the smooth control requires identical layers")
    return problem


class ExactSmoothTemperature(nn.Module):
    """Точное поле как модуль, чтобы проверить невязку тем же автодифференцированием."""

    def __init__(self, problem: TwoLayerTransient) -> None:
        super().__init__()
        self.problem = problem

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.problem.homogeneous_exact(x, t)


def exact_flux_numpy(problem: TwoLayerTransient, x: np.ndarray | float, t: np.ndarray | float) -> np.ndarray:
    """``q = π cos(π x) exp(-π² t)`` при ``k = 1`` на отрезке длины 1."""
    problem._require_homogeneous_exact()
    coordinates = np.asarray(x, dtype=np.float64)
    times = np.asarray(t, dtype=np.float64)
    decay = np.exp(-(np.pi**2) * (times - problem.t_min))
    return problem.conductivity_1 * np.pi * np.cos(np.pi * coordinates) * decay


def exact_energy_numpy(problem: TwoLayerTransient, t: np.ndarray | float) -> np.ndarray:
    """``∫_0^1 T dx = (2/π) exp(-π² t)``."""
    problem._require_homogeneous_exact()
    times = np.asarray(t, dtype=np.float64)
    decay = np.exp(-(np.pi**2) * (times - problem.t_min))
    return (2.0 / np.pi) * problem.initial_amplitude * decay


def analytical_reference(problem: TwoLayerTransient) -> TwoLayerFiniteDifferenceResult:
    """Точное поле на центрах ячеек сетки 800×4001.

    Это не решение конечной разности. Сетка нужна только потому, что
    сравнение поля и окон времени в проекте уже привязано к этим узлам.
    Энергия в объекте — точный интеграл, а не сумма по ячейкам, поэтому
    её дисбаланс равен нулю по замкнутой формуле.
    """
    medium = TwoLayerMedium(
        x_left=problem.x_left,
        x_right=problem.x_right,
        interface=problem.interface,
        conductivity_1=problem.conductivity_1,
        conductivity_2=problem.conductivity_2,
        density_1=problem.density_1,
        density_2=problem.density_2,
        specific_heat_1=problem.specific_heat_1,
        specific_heat_2=problem.specific_heat_2,
        n_cells=REFERENCE_CELLS,
    )
    coordinates = cell_centers(medium)
    times = np.linspace(problem.t_min, problem.t_final, REFERENCE_TIMES)
    temperature = problem.homogeneous_exact_numpy(coordinates[None, :], times[:, None])
    if temperature.shape != (times.size, coordinates.size):
        raise RuntimeError(f"analytical field has shape {temperature.shape}")
    interface_temperature = np.exp(-(np.pi**2) * (times - problem.t_min))
    return TwoLayerFiniteDifferenceResult(
        x=coordinates,
        t=times,
        temperature=temperature,
        interface_flux=exact_flux_numpy(problem, problem.interface, times),
        interface_temperature=interface_temperature,
        interface_temperature_gap=np.zeros(times.size, dtype=np.float64),
        left_boundary_flux=exact_flux_numpy(problem, problem.x_left, times),
        right_boundary_flux=exact_flux_numpy(problem, problem.x_right, times),
        energy=exact_energy_numpy(problem, times),
        energy_from_flux=exact_energy_numpy(problem, times),
        energy_balance_error=np.zeros(times.size - 1, dtype=np.float64),
        dx=float((problem.x_right - problem.x_left) / REFERENCE_CELLS),
        dt=float(times[1] - times[0]),
        n_left=REFERENCE_CELLS // 2,
        interface_conductivity=float(problem.conductivity_1),
        left_values=np.zeros(times.size, dtype=np.float64),
        right_values=np.zeros(times.size, dtype=np.float64),
    )


def verify_smooth_solution(problem: TwoLayerTransient, *, quadrature_order: int = 8) -> dict[str, object]:
    """Проверить точное решение до обучения. Числа, не флаги без значений."""
    model = ExactSmoothTemperature(problem).double()
    point = _point_sample(problem)
    pde = _pde_report(model, point)
    initial = _initial_report(problem, point)
    boundary = _boundary_report(problem, model)
    interface = _interface_report(problem, model)
    strong = _strong_report(problem, model, point)
    volumes = sample_evaluation_volumes(problem, dtype=torch.float64)
    weak = _weak_report(problem, model, volumes, quadrature_order)
    energy = _energy_report(problem, model, quadrature_order)
    flux = _flux_sign_report(problem, model)
    failures: list[str] = []
    _collect(failures, "pde", pde["max_abs"], PDE_TOLERANCE)
    _collect(failures, "initial", initial["max_abs"], POINTWISE_TOLERANCE)
    _collect(failures, "boundary", boundary["max_abs"], POINTWISE_TOLERANCE)
    _collect(failures, "interface_temperature", interface["temperature_jump_max"], POINTWISE_TOLERANCE)
    _collect(failures, "interface_temperature_formula", interface["temperature_formula_gap"], PDE_TOLERANCE)
    _collect(failures, "interface_flux", interface["flux_jump_max"], PDE_TOLERANCE)
    _collect(failures, "interface_flux_value", interface["flux_abs_max"], PDE_TOLERANCE)
    _collect(failures, "strong", strong["rmse"], PDE_TOLERANCE)
    _collect(failures, "weak", weak["rmse"], QUADRATURE_TOLERANCE)
    _collect(failures, "weak_max", weak["max_abs"], QUADRATURE_TOLERANCE)
    _collect(failures, "global_energy", energy["global_raw_max"], ENERGY_TOLERANCE)
    _collect(failures, "energy_closed_form", energy["storage_gap"], ENERGY_TOLERANCE)
    _collect(failures, "energy_identity", energy["identity_gap"], ENERGY_TOLERANCE)
    _collect(failures, "flux_formula", flux["formula_gap"], PDE_TOLERANCE)
    if not flux["left_positive"] or not flux["right_negative"] or not flux["interface_is_zero"]:
        failures.append("flux signs disagree with q = k dT/dx")
    if volumes_cross_interface(volumes, problem.interface):
        failures.append("evaluation volumes cross the interface")
    if float(energy["storage"]) >= 0.0 or float(energy["boundary_flow"]) >= 0.0:
        failures.append("energy must decrease: storage and boundary flow are negative")
    return {
        "pde": pde,
        "initial": initial,
        "boundary": boundary,
        "interface": interface,
        "strong": strong,
        "weak": weak,
        "energy": energy,
        "flux": flux,
        "volumes_cross_interface": volumes_cross_interface(volumes, problem.interface),
        "n_evaluation_volumes": len(volumes),
        "quadrature_order": quadrature_order,
        "failures": failures,
        "passed": not failures,
    }


def quadrature_study(problem: TwoLayerTransient) -> dict[str, object]:
    """Сравнить порядки 4, 8 и 16 на точном поле до обучения."""
    analytic = analytic_quadrature_errors(QUADRATURE_ORDERS)
    model = ExactSmoothTemperature(problem).double()
    volumes = sample_evaluation_volumes(problem, dtype=torch.float64)
    exact: dict[str, dict[str, float]] = {}
    for order in QUADRATURE_ORDERS:
        summary = evaluate_conservation(
            model,
            model,
            problem,
            quadrature_order=order,
            device=torch.device("cpu"),
            volumes=volumes,
        )["summary"]
        assert isinstance(summary, dict)
        exact[str(order)] = {
            "weak_rmse": float(summary["weak_rmse"]),
            "weak_max": float(summary["weak_max"]),
            "strong_inside_rmse": float(summary["strong_inside_rmse"]),
            "global_energy_error": float(summary["global_energy_error"]),
            "masking_ratio_rmse": float(summary["masking_ratio_rmse"]),
        }
    float32 = _float32_exact_residual(problem, volumes, order=4)
    decision = choose_smooth_quadrature_order({"analytic": analytic, "exact": exact})
    return {
        "analytic": analytic,
        "exact": exact,
        "float32_order_4": float32,
        "decision": decision,
        "volumes_cross_interface": volumes_cross_interface(volumes, problem.interface),
    }


def choose_smooth_quadrature_order(study: dict[str, object]) -> dict[str, object]:
    """Наименьший порядок, у которого и квадратура, и точный weak-остаток не больше ``1e-4``.

    Относительное сравнение с порядком 16 здесь не используется: на точном
    решении остаток близок к нулю, и относительный зазор между ``1e-6`` и
    ``1e-15`` не говорит о годности правила. Если порядок 4 не проходит,
    берётся следующий, и причина записывается до обучения.
    """
    analytic = study["analytic"]
    exact = study["exact"]
    if not isinstance(analytic, dict) or not isinstance(exact, dict):
        raise ValueError("quadrature study must contain analytic and exact sections")
    rows: list[dict[str, object]] = []
    chosen: int | None = None
    for order in QUADRATURE_ORDERS:
        analytic_row = analytic[str(order)]
        exact_row = exact[str(order)]
        if not isinstance(analytic_row, dict) or not isinstance(exact_row, dict):
            raise ValueError(f"quadrature study is missing order {order}")
        analytic_error = float(analytic_row["max_abs_error"])
        weak_rmse = float(exact_row["weak_rmse"])
        weak_max = float(exact_row["weak_max"])
        accepted = (
            analytic_error <= QUADRATURE_TOLERANCE
            and weak_rmse <= QUADRATURE_TOLERANCE
            and weak_max <= QUADRATURE_TOLERANCE
        )
        rows.append(
            {
                "order": order,
                "analytic_max_abs_error": analytic_error,
                "weak_rmse": weak_rmse,
                "weak_max": weak_max,
                "accepted": accepted,
            }
        )
        if accepted and chosen is None:
            chosen = order
    if chosen is None:
        chosen = QUADRATURE_ORDERS[-1]
        reason = (
            "Ни порядок 4, ни порядок 8 не уложились в абсолютный допуск "
            f"{QUADRATURE_TOLERANCE:.0e} по аналитической ошибке квадратуры и по "
            "weak-остатку точного решения. До обучения зафиксирован порядок 16."
        )
    elif chosen == 4:
        reason = (
            "Порядок 4 принят до обучения: аналитическая ошибка квадратуры и "
            "удельный weak-остаток точного решения не превышают "
            f"{QUADRATURE_TOLERANCE:.0e}. Увеличивать порядок нет основания."
        )
    else:
        rejected = [row for row in rows if int(row["order"]) < chosen and not bool(row["accepted"])]
        detail = ", ".join(
            (
                f"порядок {row['order']}: аналитическая ошибка {float(row['analytic_max_abs_error']):.3e}, "
                f"weak RMSE {float(row['weak_rmse']):.3e}, max {float(row['weak_max']):.3e}"
            )
            for row in rejected
        )
        reason = (
            f"Порядок {chosen} зафиксирован до обучения, потому что более грубые правила "
            f"не прошли допуск {QUADRATURE_TOLERANCE:.0e}. {detail}."
        )
    return {"order": chosen, "reason": reason, "rows": rows, "tolerance": QUADRATURE_TOLERANCE}


def flux_field_metrics(
    model_layer_1: nn.Module,
    model_layer_2: nn.Module,
    problem: TwoLayerTransient,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device,
) -> dict[str, object]:
    """Ошибка ``q = k ∂T/∂x`` против аналитического потока на центрах ячеек."""
    coordinates = np.asarray(x, dtype=np.float64)
    times = np.asarray(t, dtype=np.float64)
    exact = exact_flux_numpy(problem, coordinates[None, :], times[:, None])
    predicted = np.empty_like(exact)
    left = coordinates < problem.interface
    predicted[:, left] = _network_flux_field(
        model_layer_1,
        coordinates[left],
        times,
        problem.conductivity_1,
        device,
    )
    predicted[:, ~left] = _network_flux_field(
        model_layer_2,
        coordinates[~left],
        times,
        problem.conductivity_2,
        device,
    )
    error = predicted - exact
    windows = []
    for start, stop, right_closed in TIME_RANGES:
        mask = range_mask(times, start, stop, right_closed)
        label = f"[{start:g}, {stop:g}{']' if right_closed else ')'}"
        windows.append({"label": label, **_error_numbers(error[mask])})
    return {
        **_error_numbers(error),
        "rmse_t": np.sqrt(np.mean(error**2, axis=1)),
        "by_window": windows,
    }


def temperature_by_distance(predicted: np.ndarray, reference: np.ndarray, x: np.ndarray, interface: float) -> list[dict[str, float | str]]:
    """Локальная ошибка температуры по расстоянию до интерфейса."""
    error = np.abs(np.asarray(predicted, dtype=np.float64) - np.asarray(reference, dtype=np.float64))
    distance = np.abs(np.asarray(x, dtype=np.float64) - interface)
    rows: list[dict[str, float | str]] = []
    for low, high, label in DISTANCE_BINS:
        mask = distance >= low if math.isinf(high) else (distance >= low) & (distance < high)
        rows.append({"label": label, **_error_numbers(error[:, mask])})
    return rows


def _point_sample(problem: TwoLayerTransient) -> dict[str, Tensor]:
    x_axis = torch.linspace(problem.x_left, problem.x_right, 21, dtype=torch.float64)
    t_axis = torch.linspace(problem.t_min, problem.t_final, 11, dtype=torch.float64)
    x_grid, t_grid = torch.meshgrid(x_axis, t_axis, indexing="ij")
    return {
        "x": x_grid.reshape(-1, 1),
        "t": t_grid.reshape(-1, 1),
    }


def _pde_report(model: nn.Module, point: dict[str, Tensor]) -> dict[str, float]:
    x = point["x"].detach().requires_grad_(True)
    t = point["t"].detach().requires_grad_(True)
    temperature = model(x, t)
    rate = partial(temperature, t)
    slope = partial(temperature, x)
    curvature = partial(slope, x)
    residual = rate - curvature
    closed_rate = -(math.pi**2) * temperature.detach()
    closed_curvature = -(math.pi**2) * temperature.detach()
    return {
        "max_abs": float(residual.detach().abs().max()),
        "rmse": _tensor_rmse(residual.detach()),
        "time_derivative_gap": float((rate.detach() - closed_rate).abs().max()),
        "curvature_gap": float((curvature.detach() - closed_curvature).abs().max()),
    }


def _initial_report(problem: TwoLayerTransient, point: dict[str, Tensor]) -> dict[str, float]:
    x = point["x"]
    zero = torch.zeros_like(x)
    values = problem.homogeneous_exact(x, zero)
    target = problem.initial_temperature(x)
    gap = (values - target).abs()
    return {"max_abs": float(gap.max()), "rmse": _tensor_rmse(gap)}


def _boundary_report(problem: TwoLayerTransient, model: nn.Module) -> dict[str, float]:
    t = torch.linspace(problem.t_min, problem.t_final, 21, dtype=torch.float64).view(-1, 1)
    left = model(torch.full_like(t, problem.x_left), t)
    right = model(torch.full_like(t, problem.x_right), t)
    gap = torch.cat((left, right)).abs()
    return {"max_abs": float(gap.max()), "rmse": _tensor_rmse(gap)}


def _interface_report(problem: TwoLayerTransient, model: nn.Module) -> dict[str, float]:
    """Одно и то же гладкое поле, снятое двумя независимыми дифференцированиями."""
    t = torch.linspace(problem.t_min, problem.t_final, 21, dtype=torch.float64).view(-1, 1)
    x_left = torch.full_like(t, problem.interface).detach().requires_grad_(True)
    x_right = torch.full_like(t, problem.interface).detach().requires_grad_(True)
    temperature_left = model(x_left, t)
    temperature_right = model(x_right, t)
    flux_left = problem.conductivity_1 * partial(temperature_left, x_left)
    flux_right = problem.conductivity_2 * partial(temperature_right, x_right)
    expected_temperature = torch.exp(-(math.pi**2) * (t - problem.t_min))
    return {
        "temperature_jump_max": float((temperature_left - temperature_right).detach().abs().max()),
        "temperature_formula_gap": float((temperature_left.detach() - expected_temperature).abs().max()),
        "flux_jump_max": float((flux_left - flux_right).detach().abs().max()),
        "flux_abs_max": float(flux_left.detach().abs().max()),
        "temperature_at_zero": float(temperature_left.detach()[0]),
    }


def _strong_report(problem: TwoLayerTransient, model: nn.Module, point: dict[str, Tensor]) -> dict[str, float]:
    material = material_for_layer(problem, 0)
    residual = strong_residual_values(model, point["x"], point["t"], material)
    corner_x = torch.tensor([[problem.interface]], dtype=torch.float64)
    corner_t = torch.tensor([[problem.t_min]], dtype=torch.float64)
    corner = strong_residual_values(model, corner_x, corner_t, material)
    return {
        "rmse": _tensor_rmse(residual),
        "max_abs": float(residual.abs().max()),
        "corner": float(corner),
    }


def _weak_report(problem: TwoLayerTransient, model: nn.Module, volumes, order: int) -> dict[str, float]:
    summary = evaluate_conservation(
        model,
        model,
        problem,
        quadrature_order=order,
        device=torch.device("cpu"),
        volumes=volumes,
    )["summary"]
    assert isinstance(summary, dict)
    return {
        "rmse": float(summary["weak_rmse"]),
        "max_abs": float(summary["weak_max"]),
        "strong_inside_rmse": float(summary["strong_inside_rmse"]),
    }


def _energy_report(problem: TwoLayerTransient, model: nn.Module, order: int) -> dict[str, float]:
    nodes, weights = quadrature_rule(order, torch.device("cpu"), torch.float64)
    gaps = []
    storages = []
    flows = []
    identities = []
    raws = []
    for t_a, t_b in ((0.0, 0.1), (0.0, 0.01), (0.01, 0.05)):
        statement = global_energy_statement(model, model, problem, t_a, t_b, nodes, weights)
        storage = float(statement["storage"].detach())
        flow = float(statement["boundary_flow"].detach())
        raw = float(statement["raw"].detach())
        identity = float((statement["layer_1_raw"] + statement["layer_2_raw"] + statement["interface_flux_integral"]).detach())
        closed = float(exact_energy_numpy(problem, t_b) - exact_energy_numpy(problem, t_a))
        storages.append(storage)
        flows.append(flow)
        raws.append(abs(raw))
        identities.append(abs(identity - raw))
        gaps.append(abs(storage - closed))
    return {
        "storage": storages[0],
        "boundary_flow": flows[0],
        "global_raw_max": float(max(raws)),
        "storage_gap": float(max(gaps)),
        "identity_gap": float(max(identities)),
        "closed_form_delta_0_0_1": float(exact_energy_numpy(problem, 0.1) - exact_energy_numpy(problem, 0.0)),
    }


def _flux_sign_report(problem: TwoLayerTransient, model: nn.Module) -> dict[str, float | bool]:
    samples = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float64, requires_grad=True)
    times = torch.tensor([[0.0], [0.02], [0.1]], dtype=torch.float64)
    fluxes = []
    for moment in times:
        x = samples.detach().requires_grad_(True)
        t = torch.full_like(x, float(moment))
        slope = partial(model(x, t), x)
        fluxes.append((problem.conductivity_1 * slope).detach().reshape(-1))
    stacked = torch.stack(fluxes, dim=0)
    closed_numpy = exact_flux_numpy(
        problem,
        samples.detach().numpy().reshape(1, -1),
        times.numpy().reshape(-1, 1),
    )
    closed = torch.as_tensor(closed_numpy, dtype=torch.float64)
    left = stacked[:, 0]
    middle = stacked[:, 1]
    right = stacked[:, 2]
    return {
        "formula_gap": float((stacked - closed).abs().max()),
        "left_min": float(left.min()),
        "right_max": float(right.max()),
        "interface_abs_max": float(middle.abs().max()),
        "left_positive": bool(torch.all(left > 0.0)),
        "right_negative": bool(torch.all(right < 0.0)),
        "interface_is_zero": bool(torch.all(middle.abs() <= PDE_TOLERANCE)),
    }


def _float32_exact_residual(problem: TwoLayerTransient, volumes, order: int) -> dict[str, float]:
    model = ExactSmoothTemperature(problem)
    summary = evaluate_conservation(
        model,
        model,
        problem,
        quadrature_order=order,
        device=torch.device("cpu"),
        volumes=volumes.to(torch.device("cpu"), torch.float32),
    )["summary"]
    assert isinstance(summary, dict)
    return {
        "weak_rmse": float(summary["weak_rmse"]),
        "weak_max": float(summary["weak_max"]),
        "strong_inside_rmse": float(summary["strong_inside_rmse"]),
        "global_energy_error": float(summary["global_energy_error"]),
    }


def _network_flux_field(
    model: nn.Module,
    x: np.ndarray,
    t: np.ndarray,
    conductivity: float,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    model.eval()
    time_grid, space_grid = np.meshgrid(t, x, indexing="ij")
    flat_x = space_grid.reshape(-1)
    flat_t = time_grid.reshape(-1)
    values = np.empty(flat_x.size, dtype=np.float64)
    for start in range(0, flat_x.size, batch_size):
        stop = min(start + batch_size, flat_x.size)
        x_tensor = torch.tensor(flat_x[start:stop, None], dtype=torch.float32, device=device, requires_grad=True)
        t_tensor = torch.tensor(flat_t[start:stop, None], dtype=torch.float32, device=device)
        slope = partial(model(x_tensor, t_tensor), x_tensor)
        flux = conductivity * slope
        values[start:stop] = flux.detach().cpu().numpy().reshape(-1)
    return values.reshape(time_grid.shape)


def _error_numbers(error: np.ndarray) -> dict[str, float]:
    array = np.asarray(error, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("error sample is empty")
    return {
        "mae": float(np.mean(np.abs(array))),
        "rmse": float(np.sqrt(np.mean(array**2))),
        "max_abs": float(np.max(np.abs(array))),
    }


def _tensor_rmse(values: Tensor) -> float:
    return float(torch.sqrt(torch.mean(values.square())))


def _collect(failures: list[str], name: str, value: float, tolerance: float) -> None:
    if not math.isfinite(value) or abs(value) > tolerance:
        failures.append(f"{name} {value:.3e} exceeds {tolerance:.3e}")
