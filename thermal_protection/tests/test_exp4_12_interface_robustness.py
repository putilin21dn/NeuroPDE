"""Проверки сводки seed и замороженной постановки 4.12 без дообучения."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
import torch

from thermal_protection.collocation.interface_times import N_EARLY, N_LATE, sample_interface_times
from thermal_protection.collocation.transient_two_layer import sample_transient_two_layer
from thermal_protection.evaluation.interface_robustness import (
    choose_checkpoint,
    compare_means,
    nonlinear_conductivity_ready,
    representative_seed,
    require_single_grid,
    strong_form_status,
    summarize_values,
    tighter_variant,
    verdict_counts,
)
from thermal_protection.experiments.exp4_12_interface_robustness import _frozen_config, _variant_coefficients
from thermal_protection.experiments.exp4_two_layer_transient import N_BOUNDARY, N_INITIAL, N_INTERFACE, N_INTERIOR
from thermal_protection.losses.interface_recovery import recovery_total
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.interface_recovery import train_interface_recovery

ROOT = Path(__file__).resolve().parents[1]
E48_COLLOCATION = ROOT / "outputs" / "exp4_8_multichannel_time" / "collocation.pt"


def test_summary_uses_sample_standard_deviation() -> None:
    summary = summarize_values([1.0, 2.0, 3.0], [0, 1, 2])
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["std"] == pytest.approx(1.0)
    assert summary["min"] == 1.0
    assert summary["max"] == 3.0


def test_small_mean_gap_is_not_a_shown_advantage() -> None:
    left = summarize_values([1.0, 1.2, 0.8], [0, 1, 2])
    right = summarize_values([1.05, 1.25, 0.9], [0, 1, 2])
    comparison = compare_means(left, right)
    assert comparison["gap"] < comparison["spread"]
    assert comparison["shown"] is False
    assert comparison["left_lower_count"] == 3


def test_mean_gap_larger_than_spread_is_shown() -> None:
    left = summarize_values([1.0, 1.1, 0.9], [0, 1, 2])
    right = summarize_values([2.0, 2.1, 1.9], [0, 1, 2])
    comparison = compare_means(left, right)
    assert comparison["shown"] is True
    assert comparison["lower"] == "left"


def test_different_grids_are_not_pooled() -> None:
    assert require_single_grid(["800x4001", "800x4001"]) == "800x4001"
    with pytest.raises(ValueError, match="different diagnostic grids"):
        require_single_grid(["800x4001", "1600x8001"])


def test_stability_needs_a_clear_std_ratio() -> None:
    close = tighter_variant([{"left_std": 1.0, "right_std": 1.1}])
    assert close["winner"] == "comparable"
    clear = tighter_variant(
        [
            {"left_std": 1.0, "right_std": 2.0},
            {"left_std": 1.0, "right_std": 1.1},
        ]
    )
    assert clear["winner"] == "left"
    assert clear["counts"] == {"left": 1, "right": 0, "comparable": 1}


def test_representative_seed_is_closest_to_the_mean_not_the_best() -> None:
    summary = summarize_values([0.0, 2.0, 10.0], [2, 0, 1])
    assert representative_seed(summary) == 0
    tied = summarize_values([0.0, 2.0], [1, 0])
    assert representative_seed(tied) == 0


def test_checkpoint_stays_with_control_when_no_advantage_is_shown() -> None:
    flat = summarize_values([1.0, 1.0, 1.0], [0, 1, 2])
    choice = choose_checkpoint(False, False, flat, flat, {"within_tolerance": True})
    assert choice == {"variant": "control", "seed": None, "reason": "no_shown_advantage"}
    temperature = choose_checkpoint(True, True, summarize_values([1.0, 2.0, 3.0], [0, 1, 2]), flat, {"within_tolerance": True})
    assert temperature["variant"] == "temperature"
    assert temperature["seed"] == 1
    conflict = choose_checkpoint(True, False, flat, flat, {"within_tolerance": False})
    assert conflict["reason"] == "temperature_advantage_with_strong_form_conflict"


def test_consistent_but_small_strong_form_increase_is_not_shown() -> None:
    summary = summarize_values([1.01, 1.02, 1.2], [0, 1, 2])
    status = strong_form_status(summary, 1.0)
    assert status["all_above"] is True
    assert status["shown"] is False
    assert status["worsened"] is False


def test_nonlinear_law_is_not_supported_while_the_jump_is_worse_than_e48() -> None:
    decision = nonlinear_conductivity_ready(True, True, 2.1e-3, 1.9e-3)
    assert decision["ready"] is False
    assert decision["jump_closed_versus_e48"] is False
    ready = nonlinear_conductivity_ready(True, True, 1.0e-3, 1.9e-3)
    assert ready["ready"] is True


def test_window_verdicts_are_counted_without_averaging_rmse() -> None:
    rows = [{"verdict": "хуже"}, {"verdict": "лучше"}, {"verdict": "лучше"}, {"verdict": "сопоставимо"}]
    assert verdict_counts(rows) == {"хуже": 1, "лучше": 2, "сопоставимо": 1}


def test_base_sample_changes_only_interior_points_and_seed_zero_matches_e48() -> None:
    problem = TwoLayerTransient()
    first = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, 1, torch.device("cpu"))
    again = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, 1, torch.device("cpu"))
    other = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, 2, torch.device("cpu"))
    assert torch.equal(first.x_interior_1, again.x_interior_1)
    assert torch.equal(first.t_interior_1, again.t_interior_1)
    assert not torch.equal(first.x_interior_1, other.x_interior_1)
    assert torch.equal(first.t_interface, other.t_interface)
    assert torch.equal(first.t_left, other.t_left)
    saved = torch.load(E48_COLLOCATION, map_location="cpu", weights_only=False)
    seed_zero = sample_transient_two_layer(problem, N_INTERIOR, N_BOUNDARY, N_INITIAL, N_INTERFACE, 0, torch.device("cpu"))
    assert torch.equal(seed_zero.x_interior_1.detach().cpu(), saved["x_interior_1"])
    assert torch.equal(seed_zero.t_interior_1.detach().cpu(), saved["t_interior_1"])


def test_additional_interface_grid_does_not_depend_on_a_seed() -> None:
    problem = TwoLayerTransient()
    first = sample_interface_times(problem, N_EARLY, N_LATE, device=torch.device("cpu"))
    second = sample_interface_times(problem, N_EARLY, N_LATE, device=torch.device("cpu"))
    assert torch.equal(first.t, second.t)
    assert float(first.t.detach().min()) > 0.0
    assert first.x.requires_grad


def test_recovery_keeps_the_frozen_loss_surface() -> None:
    assert set(inspect.signature(recovery_total).parameters) == {
        "base",
        "temperature",
        "flux",
        "lambda_temperature",
        "lambda_flux",
    }
    assert "reference" not in inspect.signature(train_interface_recovery).parameters
    source = inspect.getsource(train_interface_recovery)
    assert "torch.optim.Adam" in source
    assert "optimizer.load_state_dict" not in source
    assert "fd_reference" not in source


def test_saved_e411_coefficients_stay_on_the_selected_fractions() -> None:
    config = _frozen_config()
    temperature = _variant_coefficients("temperature")
    both = _variant_coefficients("both")
    assert temperature["lambda_flux"] == 0.0
    assert temperature["fraction"] == pytest.approx(0.5)
    assert both["fraction"] == pytest.approx(0.1)
    assert both["lambda_temperature"] > 0.0
    assert both["lambda_flux"] > 0.0
    assert config["temperature"] == temperature
    assert config["both"] == both
    assert config["adam_steps"] == 1500
    assert config["lbfgs_steps"] == 10
    assert config["adam_lr"] == pytest.approx(6.25e-5)
    assert config["clip_norm"] == pytest.approx(1.0)
    assert config["time_derivative_continuity"] is False
    probe = json.loads((ROOT / "outputs" / "exp4_11_interface_recovery" / "probe.json").read_text(encoding="utf-8"))
    assert temperature["lambda_temperature"] == pytest.approx(probe["fractions"]["0.5"]["lambda_temperature"])
    assert both["lambda_flux"] == pytest.approx(probe["fractions"]["0.1"]["lambda_flux"])


def test_default_materials_remain_the_linear_pair() -> None:
    problem = TwoLayerTransient()
    assert problem.conductivity_1 == 1.0
    assert problem.conductivity_2 == 5.0
    assert problem.interface == 0.5
    assert problem.t_final == 0.1
