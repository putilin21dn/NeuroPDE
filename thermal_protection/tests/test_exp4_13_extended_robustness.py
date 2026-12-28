"""Проверки парных разностей, пустого Adam и замороженных коэффициентов 4.13."""

from __future__ import annotations

import inspect

import pytest
import torch
from scipy.stats import t

from thermal_protection.evaluation.extended_robustness import (
    SPREAD_RULE,
    absolute_values,
    capture_new_adam,
    choose_extended_baseline,
    expected_best_checkpoint,
    find_optimizer_state,
    interpret_historical_adam_flag,
    moments_were_loaded,
    paired_summary,
    shared_coordinate_flux_sign,
    student_t_mean_interval,
)
from thermal_protection.evaluation.interface_robustness import compare_means, require_single_grid, summarize_values
from thermal_protection.experiments.exp4_13_extended_robustness import DISPLAYED, _assert_displayed_coefficients, _frozen_config
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training.interface_recovery import train_interface_recovery


def test_student_interval_matches_scipy_t_critical_value() -> None:
    values = [1.0, 2.0, 3.0]
    interval = student_t_mean_interval(values, alpha=0.05)
    critical = float(t.ppf(0.975, 2))
    standard_error = 1.0 / (3.0 ** 0.5)
    assert interval["mean"] == pytest.approx(2.0)
    assert interval["std"] == pytest.approx(1.0)
    assert interval["df"] == 2
    assert interval["t_critical"] == pytest.approx(critical)
    assert interval["low"] == pytest.approx(2.0 - critical * standard_error)
    assert interval["high"] == pytest.approx(2.0 + critical * standard_error)
    assert "не является формальным" not in str(interval["method"])
    assert "Стьюдента" in str(interval["method"])


def test_zero_spread_interval_collapses_to_the_mean() -> None:
    interval = student_t_mean_interval([1.5, 1.5, 1.5, 1.5])
    assert interval["std"] == pytest.approx(0.0)
    assert interval["low"] == pytest.approx(1.5)
    assert interval["high"] == pytest.approx(1.5)


def test_paired_difference_counts_lower_error_and_reports_every_seed() -> None:
    summary = paired_summary([1.0, 2.0, 3.0, 4.0], [1.5, 1.0, 3.0, 5.0], [0, 1, 2, 3], better="lower")
    assert summary["differences"] == pytest.approx([-0.5, 1.0, 0.0, -1.0])
    assert summary["a_better"] == 2
    assert summary["d_better"] == 1
    assert summary["ties"] == 1
    assert summary["median"] == pytest.approx(-0.25)
    assert "не формальный статистический тест" in SPREAD_RULE


def test_signed_residual_is_better_when_closer_to_zero_not_when_more_negative() -> None:
    summary = paired_summary([-5.0, 0.2], [-0.1, 4.0], [0, 1], better="closer_to_zero")
    assert summary["differences"] == pytest.approx([-4.9, -3.8])
    assert summary["a_better"] == 1
    assert summary["d_better"] == 1


def test_scale_metric_does_not_assign_a_winner() -> None:
    summary = paired_summary([2.0, 3.0], [2.5, 2.5], [4, 5], better="none")
    assert summary["a_better"] is None
    assert summary["d_better"] is None
    assert summary["ties"] is None


def test_absolute_residual_mean_is_not_the_absolute_signed_mean() -> None:
    summary = absolute_values([-2.0, 2.0], [0, 1])
    assert summary["signed_mean"] == pytest.approx(0.0)
    assert summary["mean_absolute"] == pytest.approx(2.0)
    assert summary["std_absolute"] == pytest.approx(0.0)
    assert summary["absolute_values"] == pytest.approx([2.0, 2.0])


def test_small_mean_gap_is_still_not_called_a_statistical_test() -> None:
    left = summarize_values([1.0, 1.2, 0.8], [0, 1, 2])
    right = summarize_values([1.05, 1.25, 0.9], [0, 1, 2])
    comparison = compare_means(left, right)
    assert comparison["shown"] is False
    with pytest.raises(ValueError, match="different diagnostic grids"):
        require_single_grid(["800x4001", "1600x8001"])


def test_relative_l2_alone_does_not_select_a_variant() -> None:
    control = choose_extended_baseline(False, False, False, True, True, None)
    assert control == {"variant": "control", "reason": "no_shown_advantage"}
    mixed = choose_extended_baseline(True, True, False, True, True, None)
    assert mixed["reason"] == "mixed_advantages"
    blocked = choose_extended_baseline(True, False, False, False, True, None)
    assert blocked["reason"] == "temperature_blocked"
    selected = choose_extended_baseline(True, False, False, True, True, None)
    assert selected == {"variant": "temperature", "reason": "temperature_coupling_separated"}
    energy_block = choose_extended_baseline(False, True, False, True, True, "A")
    assert energy_block["reason"] == "flux_blocked"


def test_best_checkpoint_is_the_first_strict_minimum() -> None:
    chosen = expected_best_checkpoint([3.0, 1.0, 1.0, 2.0], opening=4.0, adam_epochs=2)
    assert chosen == {"best_index": 1, "best_stage": "adam", "best_total": 1.0}
    later = expected_best_checkpoint([3.0, 2.0, 0.5], opening=4.0, adam_epochs=2)
    assert later["best_stage"] == "lbfgs"
    assert later["best_index"] == 2
    untouched = expected_best_checkpoint([5.0, 4.0], opening=4.0, adam_epochs=1)
    assert untouched["best_index"] == -1
    assert untouched["best_stage"] == "checkpoint"


def test_checkpoint_walk_ignores_the_boolean_flag_and_finds_moment_buffers() -> None:
    assert find_optimizer_state({"adam_moments_loaded": False, "model_layer_1": {"weight": 1.0}}) == []
    assert find_optimizer_state({"optimizer": {"state": {}}}) == ["optimizer"]
    nested = {"model_layer_1": {"exp_avg": [1.0]}}
    assert find_optimizer_state(nested) == ["model_layer_1.exp_avg"]


def test_historical_readme_flag_is_not_a_readout_of_optimizer_state() -> None:
    reading = interpret_historical_adam_flag(True, True)
    assert reading["readme_value_means_every_stored_flag_is_false"] is True
    assert reading["stored_flag_was_measured_from_optimizer_state"] is False
    assert reading["stored_flags_say_moments_were_not_loaded"] is True


def test_new_adam_starts_without_moments_and_load_state_dict_is_visible() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    with capture_new_adam() as probe:
        optimizer = torch.optim.Adam([parameter], lr=6.25e-5)
        snapshot = probe["created"][0]
        assert snapshot["state_slots"] == 0
        assert snapshot["moment_keys"] == []
        assert moments_were_loaded(snapshot, probe["load_state_dict_calls"]) is False
        parameter.square().sum().backward()
        optimizer.step()
    assert "exp_avg" in optimizer.state[parameter]
    assert probe["created"][0]["moment_keys"] == []

    donor_parameter = torch.nn.Parameter(torch.ones(2))
    donor = torch.optim.Adam([donor_parameter], lr=1.0e-3)
    donor_parameter.square().sum().backward()
    donor.step()
    fresh = torch.nn.Parameter(torch.zeros(2))
    with capture_new_adam() as loaded:
        target = torch.optim.Adam([fresh], lr=6.25e-5)
        target.load_state_dict(donor.state_dict())
    assert loaded["load_state_dict_calls"] == ["Adam"]
    assert moments_were_loaded(loaded["created"][0], loaded["load_state_dict_calls"]) is True
    assert float(target.state[fresh]["exp_avg"].abs().sum()) > 0.0


def test_flux_sign_follows_positive_conductivity_on_the_shared_x_axis() -> None:
    report = shared_coordinate_flux_sign(TwoLayerTransient())
    assert report["positive_slope_gives_positive_flux"] is True
    assert report["coordinate"] == "global x"
    assert report["conductivity_1"] == 1.0
    assert report["conductivity_2"] == 5.0


def test_saved_coefficients_keep_the_displayed_e411_values() -> None:
    config = _frozen_config()
    _assert_displayed_coefficients(config)
    assert f"{config['temperature']['lambda_temperature']:.4e}" == DISPLAYED["temperature"]["lambda_temperature"]
    assert f"{config['both']['lambda_flux']:.4e}" == DISPLAYED["both"]["lambda_flux"]
    assert config["temperature"]["lambda_flux"] == 0.0
    assert config["adam_steps"] == 1500
    assert config["lbfgs_steps"] == 10
    assert config["adam_lr"] == pytest.approx(6.25e-5)
    source = inspect.getsource(train_interface_recovery)
    assert "torch.optim.Adam" in source
    assert "optimizer.load_state_dict" not in source
    assert "fd_reference" not in source
