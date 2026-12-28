"""Проверки интегрального баланса до полного обучения."""

from __future__ import annotations

import math

import torch
from torch import nn

from thermal_protection.collocation.control_volumes import (
    DX_VALUES,
    FAR_CLEARANCE,
    TEMPORAL_INITIAL,
    TEMPORAL_LATE,
    TEMPORAL_RANDOM,
    sample_evaluation_volumes,
    sample_training_volumes,
    volumes_cross_interface,
)
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.experiments.exp4_5_selection import (
    choose_quadrature_order,
    composite_score,
    select_full_runs,
)
from thermal_protection.evaluation.conservative import evaluate_conservation
from thermal_protection.losses.conservative import (
    boundary_loss,
    compute_conservative_losses,
    energy_statement,
    global_energy_statement,
    interface_losses,
    material_for_layer,
    quadrature_rule,
    resolve_weights,
    strong_mean_square,
    weak_balance,
)
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.models.hard_initial import build_hard_pair
from thermal_protection.numerics.quadrature import analytic_quadrature_errors, gauss_legendre, integrate_nodes, map_interval
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.conservative import train_conservative


class _QuadraticTime(nn.Module):
    def __init__(self, amplitude: float) -> None:
        super().__init__()
        self.amplitude = nn.Parameter(torch.tensor(amplitude, dtype=torch.float64))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.amplitude * x.square() * t


class _LinearField(nn.Module):
    def __init__(self, slope: float, offset: float) -> None:
        super().__init__()
        self.slope = slope
        self.offset = offset

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.slope * x + self.offset + 0.0 * t


class _ExactDecay(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.sin(math.pi * x) * torch.exp(-(math.pi**2) * t)


def test_gauss_quadrature_matches_analytic_integrals() -> None:
    report = analytic_quadrature_errors((4, 8, 16))
    assert report["4"]["x3"] < 1e-12
    assert report["8"]["sine"] < 1e-10
    assert report["16"]["space_time"] < 1e-12
    assert report["4"]["max_abs_error"] < 1e-4


def test_every_quadrature_node_receives_a_gradient() -> None:
    nodes, weights = gauss_legendre(4, dtype=torch.float64, device=torch.device("cpu"))
    left = torch.tensor([[0.1]], dtype=torch.float64)
    right = torch.tensor([[0.7]], dtype=torch.float64)
    samples = map_interval(left, right, nodes).detach().requires_grad_(True)
    integral = integrate_nodes(samples.pow(3), weights, left, right)
    integral.backward()
    assert samples.grad is not None
    assert int(torch.count_nonzero(samples.grad)) == int(samples.numel())
    length = right - left
    expected = 0.5 * length * weights.view(1, -1) * 3.0 * samples.detach().square()
    assert torch.allclose(samples.grad, expected, atol=1e-12, rtol=1e-12)


def test_weak_residual_matches_the_manufactured_balance_and_its_gradient() -> None:
    problem = TwoLayerTransient()
    model = _QuadraticTime(0.4).double()
    x_a = torch.tensor([[0.1], [0.2]], dtype=torch.float64)
    x_b = torch.tensor([[0.3], [0.4]], dtype=torch.float64)
    t_a = torch.tensor([[0.01], [0.02]], dtype=torch.float64)
    t_b = torch.tensor([[0.03], [0.05]], dtype=torch.float64)
    volumes = _manual_volumes(x_a, x_b, t_a, t_b)
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float64)
    material = material_for_layer(problem, 0)
    raw, specific = weak_balance(model, volumes, material, nodes, weights)
    amplitude = model.amplitude.detach()
    expected = _manufactured_raw(amplitude, x_a, x_b, t_a, t_b, material.conductivity)
    assert torch.allclose(raw, expected, atol=1e-10, rtol=1e-10)
    assert torch.allclose(specific, expected / ((x_b - x_a) * (t_b - t_a)), atol=1e-10, rtol=1e-10)
    specific.square().sum().backward()
    assert model.amplitude.grad is not None
    numerical = _numerical_amplitude_gradient(problem, x_a, x_b, t_a, t_b, nodes, weights)
    assert math.isclose(float(model.amplitude.grad), numerical, rel_tol=1e-6, abs_tol=1e-8)


def test_flux_sign_follows_k_times_temperature_slope() -> None:
    problem = TwoLayerTransient()
    model = _LinearField(slope=-2.0, offset=0.3).double()
    volumes = _manual_volumes(
        torch.tensor([[0.1]], dtype=torch.float64),
        torch.tensor([[0.4]], dtype=torch.float64),
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([[0.02]], dtype=torch.float64),
    )
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float64)
    material = material_for_layer(problem, 0)
    statement = energy_statement(model, volumes.x_a, volumes.x_b, volumes.t_a, volumes.t_b, material, nodes, weights)
    assert float(statement["flow"]) == 0.0
    raw_positive = _endpoint_flux(model, 0.2, 0.01, material)
    assert float(raw_positive) < 0.0
    assert math.isclose(float(raw_positive), material.conductivity * -2.0, rel_tol=1e-10, abs_tol=1e-10)


def test_control_volumes_stay_inside_their_layer() -> None:
    problem = TwoLayerTransient()
    training = sample_training_volumes(problem, per_dx=3, seed=0)
    evaluation = sample_evaluation_volumes(problem)
    for volumes in (training, evaluation):
        assert not volumes_cross_interface(volumes, problem.interface)
        layer_1 = volumes.layer(0)
        layer_2 = volumes.layer(1)
        assert torch.all(layer_1.x_a >= problem.x_left - 1e-8)
        assert torch.all(layer_1.x_b <= problem.interface + 1e-8)
        assert torch.all(layer_2.x_a >= problem.interface - 1e-8)
        assert torch.all(layer_2.x_b <= problem.x_right + 1e-8)
        assert len(layer_1) == len(layer_2)
    far = [index for index, name in enumerate(training.spatial_class) if name == "far"]
    assert far
    assert float(torch.min(training.distance_to_interface[far])) >= FAR_CLEARANCE - 1e-6
    assert set(DX_VALUES).issuperset({round(float(value), 5) for value in training.dx.view(-1)})
    assert {TEMPORAL_INITIAL, TEMPORAL_LATE, TEMPORAL_RANDOM}.issubset(set(training.temporal_class))
    counts = {dx: int(torch.sum(torch.isclose(training.dx.view(-1), torch.tensor(dx))).item()) for dx in DX_VALUES}
    assert len(set(counts.values())) == 1


def test_exact_decay_has_zero_layer_and_global_balance() -> None:
    problem = TwoLayerTransient(conductivity_2=1.0)
    model = _ExactDecay().double()
    nodes, weights = quadrature_rule(8, torch.device("cpu"), torch.float64)
    statement = global_energy_statement(model, model, problem, 0.0, 0.05, nodes, weights)
    _assert_small(statement["raw"])
    _assert_small(statement["layer_1_raw"])
    _assert_small(statement["layer_2_raw"])
    _assert_small(statement["interface_flux_integral"])
    identity = statement["layer_1_raw"] + statement["layer_2_raw"] + statement["interface_flux_integral"]
    assert torch.allclose(identity, statement["raw"], atol=1e-10, rtol=1e-8)


def test_global_balance_identity_holds_for_unequal_layers() -> None:
    problem = TwoLayerTransient()
    left = _LinearField(1.5, 0.2).double()
    right = _LinearField(-0.4, 0.7).double()
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float64)
    statement = global_energy_statement(left, right, problem, 0.01, 0.04, nodes, weights)
    identity = statement["layer_1_raw"] + statement["layer_2_raw"] + statement["interface_flux_integral"]
    assert torch.allclose(identity, statement["raw"], atol=1e-10, rtol=1e-8)
    assert abs(float(statement["interface_flux_integral"])) > 1e-3


def test_hard_initial_condition_survives_a_weak_form_step() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(0)
    model_1, model_2 = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    model_1 = model_1.double()
    model_2 = model_2.double()
    x = torch.linspace(0.05, 0.95, 7, dtype=torch.float64).view(-1, 1)
    zero = torch.zeros_like(x)
    expected = problem.initial_temperature(x)
    assert torch.allclose(model_1(x, zero), expected, atol=1e-12, rtol=1e-12)
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=torch.device("cpu"), dtype=torch.float64)
    volumes = sample_training_volumes(problem, per_dx=1, seed=0, dtype=torch.float64)
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float64)
    train_conservative(
        model_1,
        model_2,
        batch,
        volumes,
        problem,
        nodes,
        weights,
        weak_fraction=1.0,
        adam_epochs=1,
        adam_lr=1e-3,
        lbfgs_steps=0,
        log_every=1,
    )
    assert torch.allclose(model_1(x, zero), expected, atol=1e-12, rtol=1e-12)
    assert torch.allclose(model_2(x, zero), expected, atol=1e-12, rtol=1e-12)


def test_interface_losses_match_a_hand_calculation() -> None:
    problem = TwoLayerTransient()
    left = _LinearField(1.0, 0.0).double()
    right = _LinearField(2.0, 0.1).double()
    x = torch.full((3, 1), problem.interface, dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.0], [0.02], [0.1]], dtype=torch.float64)
    temperature, flux = interface_losses(left, right, x, t, problem)
    assert math.isclose(float(temperature.detach()), 0.36, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(float(flux.detach()), 81.0, rel_tol=1e-10, abs_tol=1e-10)


def test_strong_form_matches_the_existing_residual() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(2)
    model, _other = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    x = torch.rand(5, 1, requires_grad=True)
    t = torch.rand(5, 1, requires_grad=True)
    material = material_for_layer(problem, 0)
    existing = torch.mean(layer_residual(model, x, t, material).square())
    reproduced = strong_mean_square(model, x, t, material, create_graph=True)
    assert torch.allclose(reproduced, existing, atol=1e-6, rtol=1e-5)


def test_weight_split_is_fixed_before_training_and_keeps_the_fraction() -> None:
    report = resolve_weights(
        {
            "weak": 1000.0,
            "strong": 1000.0,
            "boundary": 0.05,
            "interface_temperature": 0.02,
            "interface_flux": 0.2,
        },
        0.75,
    )
    weighted = report["initial_weighted"]
    assert isinstance(weighted, dict)
    physics = float(weighted["weak"]) + float(weighted["strong"])
    assert math.isclose(float(weighted["weak"]) / physics, 0.75, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(weighted["strong"]) / physics, 0.25, rel_tol=1e-12, abs_tol=1e-12)
    pure = resolve_weights(
        {
            "weak": 1000.0,
            "strong": 1000.0,
            "boundary": 0.05,
            "interface_temperature": 0.02,
            "interface_flux": 0.2,
        },
        1.0,
    )
    assert float(pure["weights"]["strong"]) == 0.0
    assert math.isclose(float(pure["initial_weighted"]["weak"]), float(report["physics_budget"]), rel_tol=0.0, abs_tol=1e-12)


def test_losses_do_not_add_an_initial_penalty() -> None:
    problem = TwoLayerTransient()
    torch.manual_seed(1)
    model_1, model_2 = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=1, device=torch.device("cpu"))
    volumes = sample_training_volumes(problem, per_dx=1, seed=1)
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float32)
    components = compute_conservative_losses(
        model_1,
        model_2,
        batch,
        volumes,
        problem,
        nodes,
        weights,
        include_strong_graph=True,
    )
    assert set(components.logged()) == {
        "weak_1",
        "weak_2",
        "weak",
        "strong_1",
        "strong_2",
        "strong",
        "boundary",
        "interface_temperature",
        "interface_flux",
    }
    boundary = boundary_loss(model_1, model_2, batch, problem)
    assert torch.allclose(components.boundary, boundary)


def test_exact_decay_conservation_diagnostic_is_small() -> None:
    problem = TwoLayerTransient(conductivity_2=1.0)
    model = _ExactDecay().double()
    volumes = sample_training_volumes(problem, per_dx=1, seed=0, dtype=torch.float64)
    result = evaluate_conservation(
        model,
        model,
        problem,
        quadrature_order=4,
        device=torch.device("cpu"),
        volumes=volumes,
    )
    summary = result["summary"]
    assert float(summary["weak_rmse"]) < 1e-5
    assert float(summary["global_energy_error"]) < 1e-6
    assert float(summary["layer_1_energy_error"]) < 1e-6
    assert float(summary["layer_2_energy_error"]) < 1e-6


def test_quadrature_order_rule_rejects_a_coarse_rule_that_moves_the_residual() -> None:
    study = {
        "analytic": {
            "4": {"max_abs_error": 1e-8},
            "8": {"max_abs_error": 1e-12},
            "16": {"max_abs_error": 1e-14},
        },
        "model": {
            "4": {"mean_abs": 1.2, "max_abs": 5.0},
            "8": {"mean_abs": 1.001, "max_abs": 4.02},
            "16": {"mean_abs": 1.0, "max_abs": 4.0},
        },
    }
    assert choose_quadrature_order(study) == 8
    coarse = {
        "analytic": study["analytic"],
        "model": {
            "4": {"mean_abs": 1.2, "max_abs": 9.0},
            "8": {"mean_abs": 1.05, "max_abs": 4.5},
            "16": {"mean_abs": 1.0, "max_abs": 4.0},
        },
    }
    assert choose_quadrature_order(coarse) == 16


def test_screen_selection_keeps_two_families_when_nobody_passes() -> None:
    reference = {key: 1.0 for key in (
        "relative_l2",
        "flux_rmse_0_01",
        "mean_residual_rmse",
        "late_relative_l2",
        "flux_mismatch_over_scale",
        "temperature_jump_max",
        "global_energy_error",
    )}
    rows = [
        {"name": "hybrid_75", "family": "hybrid", "passes_gates": False, "finite": True, "score": 3.0, "initial_condition_max": 0.0},
        {"name": "hybrid_50", "family": "hybrid", "passes_gates": False, "finite": True, "score": 2.0, "initial_condition_max": 0.0},
        {"name": "weak", "family": "weak", "passes_gates": False, "finite": True, "score": 2.5, "initial_condition_max": 0.0},
    ]
    selected = select_full_runs(rows)
    assert [row["name"] for row in selected] == ["hybrid_50", "weak"]
    assert all(row["used_fallback_without_gates"] for row in selected)
    assert composite_score(reference, reference) == float(len(reference))


def _manual_volumes(x_a, x_b, t_a, t_b):
    from thermal_protection.collocation.control_volumes import ControlVolumes

    count = x_a.shape[0]
    return ControlVolumes(
        x_a=x_a,
        x_b=x_b,
        t_a=t_a,
        t_b=t_b,
        layer_index=torch.zeros(count, dtype=torch.long),
        dx=x_b - x_a,
        dt=t_b - t_a,
        distance_to_interface=torch.zeros_like(x_a),
        spatial_class=tuple("custom" for _ in range(count)),
        temporal_class=tuple("custom" for _ in range(count)),
    )


def _manufactured_raw(amplitude, x_a, x_b, t_a, t_b, conductivity: float) -> torch.Tensor:
    storage = amplitude * (t_b - t_a) * (x_b.pow(3) - x_a.pow(3)) / 3.0
    flow = conductivity * amplitude * (x_b - x_a) * (t_b.square() - t_a.square())
    return storage - flow


def _numerical_amplitude_gradient(problem, x_a, x_b, t_a, t_b, nodes, weights) -> float:
    step = 1e-6
    losses = []
    for amplitude in (0.4 - step, 0.4 + step):
        model = _QuadraticTime(amplitude).double()
        volumes = _manual_volumes(x_a, x_b, t_a, t_b)
        _raw, specific = weak_balance(model, volumes, material_for_layer(problem, 0), nodes, weights)
        losses.append(float(specific.square().sum().detach()))
    return (losses[1] - losses[0]) / (2.0 * step)


def _endpoint_flux(model: nn.Module, x_value: float, t_value: float, material) -> torch.Tensor:
    from thermal_protection.losses.conservative import _evaluate_flux

    x_end = torch.tensor([[x_value]], dtype=torch.float64)
    t_quad = torch.tensor([[t_value]], dtype=torch.float64)
    nodes = torch.tensor([0.0], dtype=torch.float64)
    mapped = map_interval(torch.tensor([[t_value]], dtype=torch.float64), torch.tensor([[t_value + 1.0]], dtype=torch.float64), nodes)
    del mapped
    return _evaluate_flux(model, x_end, t_quad, material)


def _assert_small(value: torch.Tensor) -> None:
    assert float(torch.max(torch.abs(value)).detach()) < 1e-8
