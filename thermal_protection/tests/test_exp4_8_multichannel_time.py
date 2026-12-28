"""Проверки многоканального времени до обучения."""

from __future__ import annotations

import math

import torch
from torch import nn

from thermal_protection.evaluation.multichannel_time import CHANNEL_SHIFT, channel_sensitivity
from thermal_protection.experiments.exp4_7_selection import SUCCESS_INTERFACE_FACTOR, SUCCESS_LATE_FACTOR
from thermal_protection.experiments.exp4_8_selection import (
    CHANNEL_USE_RATIO,
    SCORE_KEYS,
    SCREEN_ADAM_EPOCHS,
    SCREEN_LBFGS_STEPS,
    channel_verdict,
    full_passes,
    screen_stable,
)
from thermal_protection.experiments.exp4_two_layer_transient import ADAM_EPOCHS, LBFGS_STEPS
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.models.multichannel_time import (
    build_multichannel_pair,
    first_layer_column_norms,
    transplant_linear_weights,
)
from thermal_protection.models.time_parameterization import LOG_ALPHA, build_time_pair, linear_map, logarithmic_map
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed


def test_budgets_and_thresholds_are_fixed() -> None:
    assert SCREEN_ADAM_EPOCHS == 1200
    assert SCREEN_LBFGS_STEPS == 6
    assert ADAM_EPOCHS == 6000
    assert LBFGS_STEPS == 40
    assert CHANNEL_USE_RATIO == 0.01
    assert CHANNEL_SHIFT == 0.05
    assert LOG_ALPHA == 99.0
    assert SUCCESS_LATE_FACTOR == 1.5
    assert SUCCESS_INTERFACE_FACTOR == 1.5


def test_screen_gate_accepts_any_finite_metrics() -> None:
    good = _finite_payload()
    good["score_inputs"]["relative_l2"] = 10.0
    good["success_flags"] = {"relative_l2_improved": False}
    assert screen_stable(good)["stable"] is True
    good["score_inputs"]["flux_rmse_0_01"] = float("nan")
    assert screen_stable(good)["stable"] is False
    broken = _finite_payload()
    broken["failure"] = "non-finite loss"
    assert screen_stable(broken)["stable"] is False
    singular = _finite_payload()
    singular["time_derivative_at_zero_finite"] = False
    assert screen_stable(singular)["stable"] is False


def test_joint_success_needs_every_clause_and_finite_derivatives() -> None:
    baseline = _score(1.0)
    improved = _score(0.5)
    assert full_passes(improved, baseline, derivatives_finite=True)
    assert not full_passes(improved, baseline, derivatives_finite=False)
    one_metric = _score(1.0)
    one_metric["relative_l2"] = 0.5
    one_metric["flux_rmse_0_01"] = 1.2
    assert not full_passes(one_metric, baseline, derivatives_finite=True)
    late = _score(0.5)
    late["late_relative_l2"] = 1.6
    assert not full_passes(late, baseline, derivatives_finite=True)


def test_channels_lie_in_the_unit_interval_and_log_runs_ahead() -> None:
    problem = TwoLayerTransient()
    duration = problem.t_final - problem.t_min
    grid = torch.linspace(problem.t_min, problem.t_final, 129).view(-1, 1)
    linear = linear_map(problem).tau(grid).reshape(-1)
    logarithmic = logarithmic_map(problem).tau(grid).reshape(-1)
    for values in (linear, logarithmic):
        assert torch.allclose(values[0], torch.tensor(-1.0), atol=1e-6)
        assert torch.allclose(values[-1], torch.tensor(1.0), atol=1e-6)
        assert torch.all(values[1:] > values[:-1])
        assert float(values.min()) >= -1.0 - 1e-6
        assert float(values.max()) <= 1.0 + 1e-6
    assert torch.all(logarithmic[1:-1] > linear[1:-1])
    assert abs(duration - 0.1) < 1e-12


def test_closed_form_derivatives_match_autograd_including_zero() -> None:
    problem = TwoLayerTransient()
    duration = problem.t_final - problem.t_min
    alpha = 99.0
    samples = torch.tensor([[0.0], [1e-6], [1e-3], [0.01], [0.1]], dtype=torch.float64)
    linear = linear_map(problem).double()
    logarithmic = logarithmic_map(problem).double()
    time = samples.detach().clone().requires_grad_(True)
    assert torch.allclose(partial(linear.tau(time), time), linear.derivative(time), atol=1e-10)
    time = samples.detach().clone().requires_grad_(True)
    assert torch.allclose(partial(logarithmic.tau(time), time), logarithmic.derivative(time), atol=1e-10)
    expected_linear = torch.full_like(samples, 2.0 / duration)
    expected_log = (2.0 * alpha) / (duration * (1.0 + alpha * samples / duration) * math.log1p(alpha))
    assert torch.allclose(linear.derivative(samples), expected_linear, atol=1e-12)
    assert torch.allclose(logarithmic.derivative(samples), expected_log, atol=1e-10)
    assert math.isfinite(float(logarithmic.derivative(samples[:1])))
    assert math.isfinite(float(linear.derivative(samples[:1])))


def test_hard_initial_multiplies_by_physical_time() -> None:
    problem = TwoLayerTransient()
    layer, _other = build_multichannel_pair(problem, hidden_dim=8, num_hidden_layers=2)
    layer.network = _Ones()
    x = torch.tensor([[0.25], [0.4]])
    t = torch.tensor([[0.03], [0.03]])
    tau = layer.linear_map.tau(t)
    assert not torch.allclose(t, tau)
    assert torch.allclose(layer(x, t), problem.initial_temperature(x) + t, atol=1e-6)
    assert torch.allclose(layer(x, torch.zeros_like(t)), problem.initial_temperature(x), atol=1e-6)
    weight = build_multichannel_pair(problem)[0].network.network[0].weight
    assert tuple(weight.shape) == (64, 3)
    linears = [module for module in build_multichannel_pair(problem)[0].network.network if isinstance(module, nn.Linear)]
    assert len(linears) == 5


def test_physical_time_derivative_follows_both_channels() -> None:
    problem = TwoLayerTransient()
    set_seed(1)
    layer, _other = build_multichannel_pair(problem)
    layer = layer.double()
    column = layer.network.network[0].weight[:, 2]
    assert torch.count_nonzero(column) > 0
    x = torch.tensor([[0.2], [0.35], [0.45]], dtype=torch.float64)
    t = torch.tensor([[0.0], [1e-3], [0.04]], dtype=torch.float64, requires_grad=True)
    x_leaf = x.detach().clone().requires_grad_(True)
    temperature = layer(x_leaf, t)
    rate = partial(temperature, t)
    tau_linear = layer.linear_map.tau(t).detach().requires_grad_(True)
    tau_log = layer.log_map.tau(t).detach().requires_grad_(True)
    network_value = layer.network(x.detach(), tau_linear, tau_log)
    slope_linear = partial(network_value, tau_linear)
    slope_log = partial(network_value, tau_log)
    assert float(slope_log.detach().abs().max()) > 0.0
    assert float(slope_linear.detach().abs().max()) > 0.0
    manual = network_value.detach() + t.detach() * (
        slope_linear.detach() * layer.linear_map.derivative(t).detach()
        + slope_log.detach() * layer.log_map.derivative(t).detach()
    )
    assert torch.allclose(rate, manual, atol=1e-8, rtol=1e-6)
    step = 1e-6
    difference = (layer(x.detach(), t.detach() + step) - layer(x.detach(), t.detach() - step)) / (2.0 * step)
    assert torch.allclose(rate, difference, atol=2e-4, rtol=2e-3)


def test_time_zero_derivatives_residual_and_flux_are_finite() -> None:
    problem = TwoLayerTransient()
    set_seed(2)
    layer, _other = build_multichannel_pair(problem)
    x = torch.linspace(0.05, 0.45, 5).view(-1, 1).requires_grad_(True)
    t = torch.zeros_like(x, requires_grad=True)
    temperature = layer(x, t)
    slope = partial(temperature, x)
    curvature = partial(slope, x)
    rate = partial(temperature, t)
    analytic_slope = math.pi * torch.cos(math.pi * x.detach())
    analytic_curvature = -(math.pi**2) * torch.sin(math.pi * x.detach())
    assert torch.allclose(temperature, problem.initial_temperature(x.detach()), atol=1e-6)
    assert torch.allclose(slope, analytic_slope, atol=1e-5)
    assert torch.allclose(curvature, analytic_curvature, atol=1e-4)
    tau_linear = layer.linear_map.tau(torch.zeros_like(x))
    tau_log = layer.log_map.tau(torch.zeros_like(x))
    network_value = layer.network(x.detach(), tau_linear, tau_log)
    assert torch.allclose(rate, network_value, atol=1e-5)
    material = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1)
    residual = layer_residual(
        layer,
        x.detach().clone().requires_grad_(True),
        torch.zeros_like(x).requires_grad_(True),
        material,
    )
    expected = network_value.detach() + problem.conductivity_1 * (math.pi**2) * torch.sin(math.pi * x.detach())
    assert torch.allclose(residual, expected, atol=1e-4)
    flux = problem.conductivity_1 * slope
    assert torch.allclose(flux, problem.conductivity_1 * analytic_slope, atol=1e-5)
    for value in (temperature, slope, curvature, rate, residual, flux):
        assert torch.isfinite(value).all()
    positive_x = torch.tensor([[0.2], [0.4]], requires_grad=True)
    positive_t = torch.tensor([[1e-4], [0.02]], requires_grad=True)
    positive_residual = layer_residual(layer, positive_x, positive_t, material)
    assert torch.isfinite(positive_residual).all()


def test_interface_at_zero_matches_the_sine() -> None:
    problem = TwoLayerTransient()
    set_seed(3)
    layer_1, layer_2 = build_multichannel_pair(problem)
    x1 = torch.tensor([[problem.interface]], requires_grad=True)
    t1 = torch.zeros_like(x1, requires_grad=True)
    x2 = torch.tensor([[problem.interface]], requires_grad=True)
    t2 = torch.zeros_like(x2, requires_grad=True)
    temperature_1 = layer_1(x1, t1)
    temperature_2 = layer_2(x2, t2)
    flux_1 = problem.conductivity_1 * partial(temperature_1, x1)
    flux_2 = problem.conductivity_2 * partial(temperature_2, x2)
    assert torch.allclose(temperature_1, torch.ones_like(temperature_1), atol=1e-6)
    assert torch.allclose(temperature_2, temperature_1, atol=1e-6)
    assert torch.allclose(flux_1, torch.zeros_like(flux_1), atol=1e-5)
    assert torch.allclose(flux_2, torch.zeros_like(flux_2), atol=1e-5)
    later_x = torch.tensor([[problem.interface]], requires_grad=True)
    later_t = torch.tensor([[0.02]], requires_grad=True)
    later = layer_1(later_x, later_t)
    later_flux = problem.conductivity_1 * partial(later, later_x)
    assert torch.isfinite(later).all()
    assert torch.isfinite(later_flux).all()
    assert torch.isfinite(partial(later, later_t)).all()


def test_transplant_reproduces_the_linear_model_when_the_log_channel_is_zero() -> None:
    problem = TwoLayerTransient()
    set_seed(0)
    linear, _other = build_time_pair(problem, linear_map(problem))
    set_seed(1)
    multi, _second = build_multichannel_pair(problem)
    transplant_linear_weights(multi, linear.state_dict())
    assert first_layer_column_norms(multi)["tau_log"] == 0.0
    x = torch.linspace(0.05, 0.45, 4).view(-1, 1)
    t = torch.tensor([[0.0], [1e-4], [0.02], [0.1]])
    space, time_grid = torch.meshgrid(x.reshape(-1), t.reshape(-1), indexing="ij")
    points_x = space.reshape(-1, 1)
    points_t = time_grid.reshape(-1, 1)
    with torch.no_grad():
        reference = linear(points_x, points_t)
        at_zero = multi.forward_channels(points_x, points_t, multi.linear_map.tau(points_t), torch.zeros_like(points_t))
        physical = multi(points_x, points_t)
    assert torch.allclose(reference, at_zero, atol=1e-6)
    assert torch.allclose(reference, physical, atol=1e-6)
    left_x = points_x.detach().clone().requires_grad_(True)
    left_t = points_t.detach().clone().requires_grad_(True)
    right_x = points_x.detach().clone().requires_grad_(True)
    right_t = points_t.detach().clone().requires_grad_(True)
    left = linear(left_x, left_t)
    right = multi.forward_channels(right_x, right_t, multi.linear_map.tau(right_t), torch.zeros_like(right_t))
    assert torch.allclose(partial(left, left_t), partial(right, right_t), atol=1e-5)
    assert torch.allclose(partial(left, left_x), partial(right, right_x), atol=1e-5)


def test_channel_sensitivity_of_a_fresh_network_is_finite() -> None:
    problem = TwoLayerTransient()
    set_seed(0)
    first, second = build_multichannel_pair(problem)
    result = channel_sensitivity(first, second, problem, torch.device("cpu"))
    summary = result["summary"]
    assert isinstance(summary, dict)
    for key in (
        "temperature_shift_rmse_tau_linear",
        "temperature_shift_rmse_tau_log",
        "network_shift_rmse_tau_linear",
        "network_shift_rmse_tau_log",
        "mean_abs_dN_d_tau_linear",
        "mean_abs_dN_d_tau_log",
    ):
        assert math.isfinite(float(summary[key]))
    verdict = channel_verdict(summary)
    assert verdict["sensitivity_finite"] is True


def test_log_channel_is_ignored_only_below_one_percent() -> None:
    quiet = _summary(1.0, 0.009, 1.0, 0.009)
    assert channel_verdict(quiet)["log_channel_ignored"] is True
    assert channel_verdict(quiet)["uses_both_channels"] is False
    by_weight = _summary(1.0, 0.01, 1.0, 0.0)
    assert channel_verdict(by_weight)["uses_both_channels"] is True
    by_response = _summary(1.0, 0.0, 1.0, 0.01)
    assert channel_verdict(by_response)["uses_log_channel"] is True
    missing = _summary(1.0, float("nan"), 1.0, float("nan"))
    assert channel_verdict(missing)["sensitivity_finite"] is False
    assert channel_verdict(missing)["log_channel_ignored"] is False


class _Ones(nn.Module):
    def forward(self, x: torch.Tensor, tau_linear: torch.Tensor, tau_log: torch.Tensor) -> torch.Tensor:
        del tau_linear, tau_log
        return torch.ones_like(x)


def _finite_payload() -> dict[str, object]:
    probe = {
        "t0": {flag: True for flag in ("temperature_finite", "temperature_x_finite", "temperature_xx_finite", "temperature_t_finite", "residual_finite")},
        "random": {flag: True for flag in ("temperature_finite", "temperature_x_finite", "temperature_xx_finite", "temperature_t_finite", "residual_finite")},
    }
    return {
        "failure": None,
        "history_finite": True,
        "time_derivative_at_zero_finite": True,
        "derivative_probe": {"layer_1": probe, "layer_2": probe},
        "score_inputs": {key: 1.0 for key in SCORE_KEYS} | {"residual_row_at_zero_finite": 1.0},
        "optimizer": {"max_grad_norm": 2.0},
    }


def _score(scale: float) -> dict[str, float]:
    return {
        "relative_l2": scale,
        "flux_rmse_0_01": scale,
        "mean_residual_rmse": scale,
        "early_relative_l2": scale,
        "late_relative_l2": scale,
        "temperature_jump_max": scale,
        "flux_mismatch_over_scale": scale,
    }


def _summary(weight_linear: float, weight_log: float, response_linear: float, response_log: float) -> dict[str, float]:
    return {
        "weight_l2_tau_linear": weight_linear,
        "weight_l2_tau_log": weight_log,
        "network_shift_rmse_tau_linear": response_linear,
        "network_shift_rmse_tau_log": response_log,
        "network_shift_rmse_tau_linear_early": response_linear,
        "network_shift_rmse_tau_log_early": response_log,
        "network_shift_rmse_tau_linear_late": response_linear,
        "network_shift_rmse_tau_log_late": response_log,
    }
