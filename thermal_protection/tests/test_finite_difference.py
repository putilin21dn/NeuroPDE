"""Проверка конечных разностей на задачах с известным ответом."""

from __future__ import annotations

import numpy as np

from thermal_protection.evaluation import field_metrics
from thermal_protection.physics.problems import ConstantDiffusivityHeat, LinearConductivityHeat
from thermal_protection.solvers.finite_difference import (
    backward_euler_nonlinear_dirichlet,
    crank_nicolson_dirichlet,
)


def test_crank_nicolson_preserves_linear_steady_state() -> None:
    x = np.linspace(0.0, 1.0, 21)
    t = np.linspace(0.0, 1.0, 11)
    initial = x.copy()
    left = np.zeros_like(t)
    right = np.ones_like(t)
    solution = crank_nicolson_dirichlet(0.1, x, t, initial, left, right)
    assert np.max(np.abs(solution - x[None, :])) < 1e-10


def test_crank_nicolson_matches_constant_diffusivity_solution() -> None:
    problem = ConstantDiffusivityHeat()
    x = np.linspace(problem.domain.x_min, problem.domain.x_max, 161)
    t = np.linspace(problem.domain.t_min, problem.domain.t_max, 161)
    solution = crank_nicolson_dirichlet(
        problem.diffusivity,
        x,
        t,
        problem.initial_numpy(x),
        problem.left_numpy(t),
        problem.right_numpy(t),
    )
    exact = problem.exact_numpy(x[None, :], t[:, None])
    metrics = field_metrics(solution, exact)
    assert metrics.relative_l2 < 1e-4
    assert metrics.max_abs < 1e-4


def test_nonlinear_scheme_matches_manufactured_solution() -> None:
    problem = LinearConductivityHeat()
    x = np.linspace(0.0, 1.0, 121)
    t = np.linspace(0.0, 1.0, 401)
    solution = backward_euler_nonlinear_dirichlet(
        x,
        t,
        problem.initial_numpy(x),
        problem.left_numpy(t),
        problem.right_numpy(t),
        conductivity=problem.conductivity_numpy,
        source=problem.source_numpy,
        volumetric_heat_capacity=problem.volumetric_heat_capacity,
    )
    exact = problem.exact_numpy(x[None, :], t[:, None])
    metrics = field_metrics(solution, exact)
    assert metrics.relative_l2 < 5e-3
    assert metrics.max_abs < 5e-3
