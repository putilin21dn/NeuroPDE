"""Постановка, выборка и потери нестационарных двух слоёв. Полное обучение сюда не входит."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.transient_two_layer import evaluate_transient, select_time_indices
from thermal_protection.losses.transient_two_layer import (
    balance_transient_weights,
    compute_transient_losses,
)
from thermal_protection.models.mlp import CoordinateMLP
from thermal_protection.physics.materials import LinearConductivityMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.solvers.finite_difference import (
    TwoLayerMedium,
    cell_centers,
    solve_two_layer_backward_euler,
)
from thermal_protection.visualization.transient_two_layer import save_transient_figures
from thermal_protection.training.transient_two_layer import TransientHistory


def test_sine_profile_matches_dirichlet_corners() -> None:
    problem = TwoLayerTransient()
    assert problem.length_1 == 0.5
    assert problem.length_2 == 0.5
    assert abs(float(problem.initial_numpy(0.0))) < 1e-15
    assert abs(float(problem.initial_numpy(1.0))) < 1e-15
    assert abs(float(problem.initial_numpy(0.5)) - 1.0) < 1e-15
    try:
        TwoLayerTransient(temperature_left=1.0)
    except ValueError as exc:
        assert "corner" in str(exc)
    else:
        raise AssertionError("a conflicting corner must be rejected")


def test_collocation_stays_inside_layers_and_interface_times_are_unique() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(
        problem,
        n_interior=300,
        n_boundary=11,
        n_initial=9,
        n_interface=13,
        seed=4,
        device=torch.device("cpu"),
    )
    assert torch.all(batch.x_interior_1 >= problem.x_left)
    assert torch.all(batch.x_interior_1 < problem.interface)
    assert torch.all(batch.x_interior_2 >= problem.interface)
    assert torch.all(batch.x_interior_2 < problem.x_right)
    assert torch.all(batch.t_interior_1 >= problem.t_min)
    assert torch.all(batch.t_interior_1 < problem.t_final)
    assert torch.all(batch.x_interface == problem.interface)
    assert torch.unique(batch.t_interface).shape[0] == 13
    assert torch.isclose(batch.t_interface[0], torch.tensor(problem.t_min))
    assert torch.isclose(batch.t_interface[-1], torch.tensor(problem.t_final))
    assert torch.isclose(batch.t_left[0], torch.tensor(problem.t_min))
    assert torch.isclose(batch.t_left[-1], torch.tensor(problem.t_final))
    assert batch.x_interior_1.requires_grad and batch.t_interior_1.requires_grad
    assert batch.x_interface.requires_grad
    pairs = torch.cat((batch.x_interface, batch.t_interface), dim=1)
    assert torch.unique(pairs, dim=0).shape[0] == 13


def test_exact_homogeneous_field_makes_every_loss_small() -> None:
    problem = TwoLayerTransient(conductivity_2=1.0)
    batch = sample_transient_two_layer(
        problem,
        n_interior=32,
        n_boundary=8,
        n_initial=8,
        n_interface=8,
        seed=1,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    model = _Exact(problem)
    losses = compute_transient_losses(model, model, batch, problem)
    for name, value in losses.values().items():
        assert value < 1e-8, name


def test_interface_losses_see_a_temperature_shift_and_a_flux_gap() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(
        problem,
        n_interior=16,
        n_boundary=4,
        n_initial=4,
        n_interface=6,
        seed=2,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    base = _Slope()
    shifted = _Slope(offset=0.1)
    losses = compute_transient_losses(base, shifted, batch, problem)
    assert abs(losses.values()["interface_temperature"] - 0.01) < 1e-8
    assert losses.values()["interface_flux"] > 1.0


def test_different_conductivity_laws_change_the_interface_flux() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(
        problem,
        n_interior=8,
        n_boundary=4,
        n_initial=4,
        n_interface=5,
        seed=3,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    model = _Slope()
    linear = LinearConductivityMaterial(k0=1.0, alpha=0.2, name="layer_1")
    other = LinearConductivityMaterial(k0=5.0, alpha=-0.1, name="layer_2")
    mixed = compute_transient_losses(model, model, batch, problem, material_1=linear, material_2=other)
    same = compute_transient_losses(
        model,
        model,
        batch,
        problem,
        material_1=LinearConductivityMaterial(k0=2.0, alpha=0.0),
        material_2=LinearConductivityMaterial(k0=2.0, alpha=0.0),
    )
    assert mixed.values()["interface_flux"] > 1e-3
    assert same.values()["interface_flux"] < 1e-8
    assert same.values()["interface_temperature"] < 1e-8


def test_physics_weight_floor_is_reported() -> None:
    problem = TwoLayerTransient()
    batch = sample_transient_two_layer(
        problem,
        n_interior=8,
        n_boundary=4,
        n_initial=4,
        n_interface=4,
        seed=0,
        device=torch.device("cpu"),
    )
    huge = compute_transient_losses(_HugeSecondDerivative(), _HugeSecondDerivative(), batch, problem)
    report = balance_transient_weights(huge)
    assert report.physics_on_floor == ("physics_1", "physics_2")
    assert "physics_1" in report.components_on_floor
    assert report.weights["physics_1"] == report.weight_floor


def test_one_optimizer_step_updates_both_networks() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(0)
    model_1 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.0, x_max=0.5, t_min=0.0, t_max=0.1)
    model_2 = CoordinateMLP(hidden_dim=8, num_hidden_layers=2, x_min=0.5, x_max=1.0, t_min=0.0, t_max=0.1)
    before_1 = [parameter.detach().clone() for parameter in model_1.parameters()]
    before_2 = [parameter.detach().clone() for parameter in model_2.parameters()]
    batch = sample_transient_two_layer(
        problem,
        n_interior=24,
        n_boundary=6,
        n_initial=6,
        n_interface=6,
        seed=0,
        device=torch.device("cpu"),
    )
    optimizer = torch.optim.Adam(list(model_1.parameters()) + list(model_2.parameters()), lr=0.05)
    optimizer.zero_grad(set_to_none=True)
    loss = compute_transient_losses(model_1, model_2, batch, problem).weighted(
        {name: 1.0 for name in ("physics_1", "physics_2", "boundary", "initial", "interface_temperature", "interface_flux")}
    )
    loss.backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model_1.parameters())
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model_2.parameters())
    optimizer.step()
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before_1, model_1.parameters(), strict=True))
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before_2, model_2.parameters(), strict=True))


def test_evaluation_on_an_exact_homogeneous_pair_is_finite(tmp_path) -> None:
    problem = TwoLayerTransient(conductivity_2=1.0, t_final=0.05)
    medium = TwoLayerMedium(
        conductivity_1=1.0,
        conductivity_2=1.0,
        n_cells=24,
    )
    t = np.linspace(0.0, problem.t_final, 21)
    x = cell_centers(medium)
    reference = solve_two_layer_backward_euler(
        medium,
        t,
        problem.initial_numpy(x),
        np.zeros(t.size),
        np.zeros(t.size),
    )
    model = _Exact(problem)
    snapshots = np.array([0.0, 0.025, 0.05])
    indices = select_time_indices(reference.t, stride=5, snapshot_times=snapshots)
    evaluation = evaluate_transient(model, model, problem, reference, indices, snapshots, torch.device("cpu"))
    assert math.isfinite(evaluation.metrics["field"]["relative_l2"])
    assert evaluation.metrics["temperature_jump_max"] < 1e-5
    assert evaluation.metrics["flux_mismatch_max"] < 1e-4
    assert evaluation.metrics["boundary_left_max"] < 1e-5
    assert evaluation.metrics["field"]["relative_l2"] < 5e-2
    history = TransientHistory(total=[1.0, 0.1], physics_1=[1.0, 0.1], physics_2=[1.0, 0.1], boundary=[1.0, 0.1], initial=[1.0, 0.1], interface_temperature=[1.0, 0.1], interface_flux=[1.0, 0.1], stage=["adam", "adam"])
    names = save_transient_figures(tmp_path, evaluation, history, problem)
    assert len(names) == 9
    for name in names:
        assert (tmp_path / name).stat().st_size > 0


class _Exact(nn.Module):
    def __init__(self, problem: TwoLayerTransient) -> None:
        super().__init__()
        self.problem = problem

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.problem.homogeneous_exact(x, t)


class _Slope(nn.Module):
    def __init__(self, offset: float = 0.0) -> None:
        super().__init__()
        self.offset = offset

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.sin(2.0 * math.pi * x) * torch.exp(-t) + self.offset


class _HugeSecondDerivative(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return 50.0 * torch.sin(8.0 * math.pi * x) * torch.sin(8.0 * math.pi * t / 0.1)
