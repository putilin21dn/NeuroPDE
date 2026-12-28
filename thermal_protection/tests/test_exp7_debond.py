"""Проверки двумерного решателя, модели отслоения и PINN серии 7."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from thermal_protection.inverse.contact_resistance import Grid, Sensor, contact_problem, sensor_readings
from thermal_protection.inverse.debond import FIT_GRID, NODES_MM, TIMES, WIDTH_MM, Debond, profile_metrics, readings
from thermal_protection.inverse.debond_pinn import DebondConfig, fit_pinn_debond, residual
from thermal_protection.models.insulated_side_mlp import InsulatedSideMLP
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.tps_materials import PolynomialMaterial
from thermal_protection.solvers.contact_2d import Grid2D, solve_contact_2d

DEFECT = Debond(center_mm=85.0, size_mm=50.0)


def test_uniform_contact_matches_the_1d_solver() -> None:
    result = readings(Debond().resistance, None, Grid2D(100, 16, 4, 801))
    sensors = (Sensor("tile", 47.8, 1), Sensor("pad", 52.832, 2))
    expected = sensor_readings(contact_problem(3e-3), sensors, TIMES, Grid(540, 2001))
    assert np.max(np.abs(result - expected[:, :, None])) < 0.05


def test_grids_agree_well_below_the_noise() -> None:
    fine = readings(Debond().resistance, None, Grid2D(200, 30, 3, 1601))
    coarse = readings(Debond().resistance, None, replace(FIT_GRID, n_y=3))
    assert np.sqrt(np.mean((fine - coarse) ** 2)) < 0.02
    wide = readings(DEFECT.resistance, None, Grid2D(40, 8, 128, 201))
    narrow = readings(DEFECT.resistance, None, Grid2D(40, 8, FIT_GRID.n_y, 201))
    assert np.sqrt(np.mean((wide - narrow) ** 2)) < 0.02


def test_energy_balance_with_a_defect() -> None:
    """Приход через торцы равен приросту теплосодержания (постоянные свойства)."""
    problem = replace(
        contact_problem(0.0), material_1=PolynomialMaterial((0.5,)), material_2=PolynomialMaterial((0.2,))
    )
    grid = Grid2D(50, 8, 32, 2001)
    y = (np.arange(32) + 0.5) / 32
    solution = solve_contact_2d(problem, np.where(np.abs(y - 0.5) < 0.2, 0.2, 0.01), 2.0, grid)
    dx = np.concatenate((np.full(50, problem.interface / 50), np.full(8, (1 - problem.interface) / 8)))
    stored = (solution.temperature[-1] * dx).sum(axis=1).mean()
    left = problem.left(torch.from_numpy(solution.t.reshape(-1, 1))).numpy().reshape(-1)
    inflow = 0.5 * (left[:, None] - solution.temperature[:, :, 0]) / (0.5 * dx[0])
    outflow = 0.2 * solution.temperature[:, :, -1] / (0.5 * dx[-1])
    net = np.trapezoid((inflow - outflow).mean(axis=1), solution.t)
    assert stored == pytest.approx(net, rel=1e-3)


def test_metrics_of_the_true_profile() -> None:
    metrics = profile_metrics(np.log(DEFECT.resistance(NODES_MM)), DEFECT)
    assert metrics["overlap"] > 0.9
    assert abs(metrics["center_error_mm"]) < 1.0
    empty = profile_metrics(np.log(Debond().resistance(NODES_MM)), Debond())
    assert empty["found_size_mm"] == 0.0 and empty["log_rmse"] < 1e-12


def test_defect_stays_inside_the_tile() -> None:
    assert 0.0 < DEFECT.center_mm - 0.5 * DEFECT.size_mm < DEFECT.center_mm + 0.5 * DEFECT.size_mm < WIDTH_MM


def test_network_has_insulated_sides_and_zero_start() -> None:
    torch.manual_seed(0)
    network = InsulatedSideMLP(8, 2, 0.0, 0.9, 2.7, 1.0)
    x, t = torch.rand(16, 1), torch.rand(16, 1)

    def slope(position: float) -> torch.Tensor:
        y = torch.full_like(x, position, requires_grad=True)
        return partial(network(x, y, t), y).abs().max()

    # На стенках остаётся только округление float32 в аргументе косинуса.
    for side in (0.0, 2.7):
        assert slope(side) < 1e-4 * slope(1.0)
    assert torch.equal(network(x, t, torch.zeros_like(t)), torch.zeros_like(t))


def test_residual_of_a_known_field() -> None:
    """``T = t (x² + y²)``, ``k = 1 + T``, ``C = 2``: невязка считается вручную."""
    x, y, t = (torch.rand(32, 1, dtype=torch.float64, requires_grad=True) for _ in range(3))
    material = PolynomialMaterial((1.0, 1.0), (2.0,))
    radius = x**2 + y**2
    expected = 2.0 * radius - (4.0 * t * (1.0 + t * radius) + 4.0 * t**2 * radius)
    assert torch.allclose(residual(lambda x, y, t: t * (x**2 + y**2), material, x, y, t), expected)


@pytest.mark.parametrize("fit_properties", [False, True])
def test_pinn_fit_moves_the_profile(fit_properties: bool) -> None:
    config = DebondConfig(8, 2, 64, 16, 64, adam_epochs=4, lbfgs_steps=1)
    kelvin = np.full((TIMES.size, 2, 8), 350.0)
    _, _, path, result = fit_pinn_debond(kelvin, 0.5, config, 0, torch.device("cpu"), fit_properties)
    assert path.shape == (5, NODES_MM.size)
    assert np.isfinite(result["log_resistance"]).all() and np.ptp(path[-1]) > 0.0
    assert bool(result["log_scales"]) is fit_properties


def test_second_stage_continues_with_heavier_equations() -> None:
    config = DebondConfig(8, 2, 64, 16, 64, adam_epochs=4, lbfgs_steps=1, second_stage_steps=2)
    kelvin = np.full((TIMES.size, 2, 8), 350.0)
    _, history, path, result = fit_pinn_debond(kelvin, 0.5, config, 0, torch.device("cpu"), False)
    assert path.shape[0] == history.size == 7
    assert result["weights"]["physics_1"] >= 1.0
