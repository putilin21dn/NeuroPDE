"""Аналитический контроль эксперимента 4.6 до полного обучения."""

from __future__ import annotations

import math

import numpy as np
import torch

from thermal_protection.collocation.control_volumes import sample_evaluation_volumes, sample_training_volumes, volumes_cross_interface
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.hard_initial import _face_flux, _faces
from thermal_protection.evaluation.smooth_control import (
    ExactSmoothTemperature,
    analytical_reference,
    choose_smooth_quadrature_order,
    exact_energy_numpy,
    exact_flux_numpy,
    quadrature_study,
    smooth_problem,
    verify_smooth_solution,
)
from thermal_protection.experiments.exp4_6_report import RUN_NAMES, answers
from thermal_protection.losses.conservative import compute_conservative_losses, quadrature_rule, resolve_weights
from thermal_protection.models.hard_initial import build_hard_pair
from thermal_protection.training.conservative import train_conservative


def test_exact_solution_satisfies_pde_boundaries_interface_and_balance() -> None:
    problem = smooth_problem()
    report = verify_smooth_solution(problem, quadrature_order=8)
    assert report["passed"], report["failures"]
    assert report["flux"]["left_positive"]
    assert report["flux"]["right_negative"]
    assert report["flux"]["interface_is_zero"]
    assert float(report["energy"]["storage"]) < 0.0
    assert float(report["energy"]["boundary_flow"]) < 0.0
    assert abs(float(report["interface"]["temperature_at_zero"]) - 1.0) < 1e-12
    assert not report["volumes_cross_interface"]


def test_quadrature_order_four_is_accurate_on_the_exact_solution() -> None:
    problem = smooth_problem()
    study = quadrature_study(problem)
    decision = study["decision"]
    assert decision["order"] == 4
    assert "Порядок 4 принят" in decision["reason"]
    assert study["exact"]["4"]["weak_rmse"] < 1e-4
    assert study["exact"]["4"]["weak_max"] < 1e-4
    assert study["analytic"]["4"]["max_abs_error"] < 1e-4
    assert not study["volumes_cross_interface"]


def test_coarse_quadrature_is_rejected_before_training() -> None:
    study = {
        "analytic": {
            "4": {"max_abs_error": 1e-3},
            "8": {"max_abs_error": 1e-8},
            "16": {"max_abs_error": 1e-12},
        },
        "exact": {
            "4": {"weak_rmse": 1e-3, "weak_max": 1e-2},
            "8": {"weak_rmse": 1e-8, "weak_max": 1e-8},
            "16": {"weak_rmse": 1e-12, "weak_max": 1e-12},
        },
    }
    decision = choose_smooth_quadrature_order(study)
    assert decision["order"] == 8
    assert "порядок 4" in decision["reason"]


def test_control_volumes_do_not_cross_the_smooth_interface() -> None:
    problem = smooth_problem()
    training = sample_training_volumes(problem, per_dx=2, seed=0)
    evaluation = sample_evaluation_volumes(problem)
    assert not volumes_cross_interface(training, problem.interface)
    assert not volumes_cross_interface(evaluation, problem.interface)
    assert torch.all(training.layer(0).x_b <= problem.interface + 1e-8)
    assert torch.all(training.layer(1).x_a >= problem.interface - 1e-8)


def test_analytical_reference_matches_the_closed_form_and_the_face_flux() -> None:
    problem = smooth_problem()
    reference = analytical_reference(problem)
    exact = problem.homogeneous_exact_numpy(reference.x[None, :], reference.t[:, None])
    assert np.max(np.abs(exact - reference.temperature)) < 1e-12
    assert np.max(np.abs(reference.interface_flux)) < 1e-12
    assert abs(float(reference.energy[0]) - 2.0 / math.pi) < 1e-12
    assert abs(float(exact_energy_numpy(problem, 0.0)) - 2.0 / math.pi) < 1e-12
    faces = _faces(reference, problem)
    reconstructed = _face_flux(reference.temperature[10], reference, problem)
    assert abs(float(reconstructed[int(faces["interface_index"])]) - float(reference.interface_flux[10])) < 1e-8
    model = ExactSmoothTemperature(problem).double()
    x = torch.tensor([[0.25]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.03]], dtype=torch.float64)
    flux = problem.conductivity_1 * torch.autograd.grad(model(x, t), x, create_graph=False)[0]
    assert abs(float(flux) - float(exact_flux_numpy(problem, 0.25, 0.03))) < 1e-10


def test_hard_initial_condition_survives_a_strong_form_step() -> None:
    problem = smooth_problem()
    torch.manual_seed(0)
    model_1, model_2 = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    x = torch.linspace(0.05, 0.45, 5).view(-1, 1)
    zero = torch.zeros_like(x)
    expected = problem.initial_temperature(x)
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=torch.device("cpu"))
    volumes = sample_training_volumes(problem, per_dx=1, seed=0)
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float32)
    train_conservative(
        model_1,
        model_2,
        batch,
        volumes,
        problem,
        nodes,
        weights,
        weak_fraction=0.0,
        adam_epochs=1,
        adam_lr=1e-3,
        lbfgs_steps=0,
        log_every=1,
    )
    assert torch.allclose(model_1(x, zero), expected, atol=1e-12, rtol=1e-12)
    x_right = torch.linspace(0.55, 0.95, 5).view(-1, 1)
    assert torch.allclose(model_2(x_right, torch.zeros_like(x_right)), problem.initial_temperature(x_right), atol=1e-12, rtol=1e-12)


def test_pure_strong_budget_matches_pure_weak_when_openings_match() -> None:
    opening = {
        "weak": 1000.0,
        "strong": 1000.0,
        "boundary": 0.05,
        "interface_temperature": 0.02,
        "interface_flux": 0.2,
    }
    pure_weak = resolve_weights(opening, 1.0)
    pure_strong = resolve_weights(opening, 0.0)
    assert float(pure_strong["weights"]["weak"]) == 0.0
    assert float(pure_weak["weights"]["strong"]) == 0.0
    assert math.isclose(float(pure_strong["physics_budget"]), float(pure_weak["physics_budget"]), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(pure_strong["initial_weighted"]["strong"]), float(pure_strong["physics_budget"]), rel_tol=0.0, abs_tol=1e-12)


def test_zero_weak_weight_does_not_change_the_strong_gradient() -> None:
    problem = smooth_problem()
    torch.manual_seed(0)
    model_1, model_2 = build_hard_pair(problem, hidden_dim=8, num_hidden_layers=2)
    parameters = list(model_1.parameters()) + list(model_2.parameters())
    batch = sample_transient_two_layer(problem, 8, 4, 4, 4, seed=0, device=torch.device("cpu"))
    volumes = sample_training_volumes(problem, per_dx=1, seed=0)
    nodes, weights = quadrature_rule(4, torch.device("cpu"), torch.float32)
    objective = {
        "weak": 0.0,
        "strong": 1.0,
        "boundary": 0.0,
        "interface_temperature": 0.0,
        "interface_flux": 0.0,
    }

    def grads(include_weak_graph: bool) -> list[torch.Tensor]:
        for parameter in parameters:
            parameter.grad = None
        components = compute_conservative_losses(
            model_1,
            model_2,
            batch,
            volumes,
            problem,
            nodes,
            weights,
            include_strong_graph=True,
            include_weak_graph=include_weak_graph,
        )
        components.total(objective).backward()
        return [parameter.grad.detach().clone() for parameter in parameters]

    detached = grads(False)
    attached = grads(True)
    for left, right in zip(detached, attached, strict=True):
        assert torch.allclose(left, right, atol=1e-6, rtol=1e-5)


def test_answers_use_the_whole_metric_set_and_do_not_invent_a_single_cause() -> None:
    runs = {
        "strong": _payload("strong", "A strong", 1.0e-3, 1.0e-1, 1.0e-1, 1.0e-2, 1.0e-4),
        "weak": _payload("weak", "B weak", 2.0e-2, 5.0, 1.0e-2, 4.0e-2, 2.0e-3),
        "hybrid_25": _payload("hybrid_25", "C 25/75", 2.0e-3, 5.0e-2, 2.0e-2, 2.0e-2, 1.0e-4),
        "hybrid_50": _payload("hybrid_50", "C 50/50", 3.0e-3, 7.0e-2, 3.0e-2, 2.5e-2, 2.0e-4),
    }
    text = "\n".join(answers(runs, _study(), {name: None for name in ("baseline", "hybrid_25", "hybrid_50", "weak_screen")}))
    assert "2.000e-02" in text
    assert "RMSE потока" in text
    assert "strong-form RMSE" in text
    assert "одного числа" in text or "Одного отношения" in text
    assert "не закончено" not in text
    incomplete = answers({name: None for name in RUN_NAMES}, None, {})
    assert "не закончено" in incomplete[0]


def _study() -> dict:
    return {
        "decision": {"order": 4},
        "exact": {"4": {"weak_rmse": 1e-8, "strong_inside_rmse": 1e-8}},
    }


def _payload(name: str, label: str, temperature: float, strong: float, weak: float, flux: float, energy: float) -> dict:
    score = {
        "dense_relative_l2_uncentered": temperature,
        "dense_relative_l2": temperature,
        "dense_mae": temperature,
        "dense_rmse": temperature,
        "dense_max_abs": temperature,
        "flux_field_rmse": flux,
        "flux_field_max": flux,
        "mean_residual_rmse": strong,
        "weak_rmse": weak,
        "strong_inside_rmse": strong,
        "masking_ratio_rmse": strong / weak,
        "volumes_where_strong_exceeds_weak_by_10": 0.0,
        "global_energy_error": energy,
        "temperature_jump_max": 1e-4,
        "flux_mismatch_over_scale": 1e-3,
        "relative_l2": temperature,
        "initial_condition_max": 0.0,
    }
    return {
        "name": name,
        "label": label,
        "failure": None,
        "score_inputs": score,
        "time_ranges": [
            {"label": "[0, 0.001)", "relative_l2": temperature},
            {"label": "[0.02, 0.1]", "relative_l2": temperature / 2.0},
        ],
        "conservation": {
            "by_dx": [
                {"label": "0.005", "weak_rmse": weak, "strong_rmse": strong},
                {"label": "0.05", "weak_rmse": weak / 2.0, "strong_rmse": strong},
            ]
        },
        "train_seconds": 1.0,
        "loss_evaluations": 10,
    }
