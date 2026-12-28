"""Проверки параметризации времени до обучения."""

from __future__ import annotations

import math

import torch

from thermal_protection.experiments.exp4_7_selection import (
    MANDATORY_POWER_GAMMA,
    SCREEN_ADAM_EPOCHS,
    SCREEN_LBFGS_STEPS,
    passes,
    recommend,
    select_power_gamma,
    success_flags,
)
from thermal_protection.losses.transient_two_layer import layer_residual
from thermal_protection.models.hard_initial import build_hard_pair
from thermal_protection.models.time_parameterization import (
    LOG_ALPHA,
    TimeParameterizedLayer,
    build_time_pair,
    linear_map,
    logarithmic_map,
    power_map,
)
from thermal_protection.physics.derivatives import partial
from thermal_protection.physics.materials import ConstantMaterial
from thermal_protection.physics.multilayer import TwoLayerTransient
from thermal_protection.training import set_seed


def test_screen_budget_matches_the_short_protocol() -> None:
    assert SCREEN_ADAM_EPOCHS == 1200
    assert SCREEN_LBFGS_STEPS == 6
    assert LOG_ALPHA == 99.0
    assert MANDATORY_POWER_GAMMA == 0.5


def test_maps_hit_the_ends_and_increase() -> None:
    problem = TwoLayerTransient()
    duration = problem.t_final - problem.t_min
    grid = torch.linspace(problem.t_min, problem.t_final, 129)
    maps = (
        linear_map(problem),
        logarithmic_map(problem),
        power_map(problem, 0.25),
        power_map(problem, 0.5),
        power_map(problem, 0.75),
        power_map(problem, 1.0),
    )
    for time_map in maps:
        values = time_map.tau(grid.view(-1, 1)).detach().reshape(-1)
        assert torch.allclose(values[0], torch.tensor(-1.0), atol=1e-6)
        assert torch.allclose(values[-1], torch.tensor(1.0), atol=1e-6)
        assert torch.all(values[1:] > values[:-1])
        assert abs(float(time_map.duration) - duration) < 1e-6


def test_analytic_derivatives_match_autograd_away_from_zero() -> None:
    problem = TwoLayerTransient()
    samples = torch.tensor([1e-4, 1e-3, 0.01, 0.05, 0.1], dtype=torch.float64).view(-1, 1)
    cases = (
        logarithmic_map(problem).double(),
        power_map(problem, 0.5).double(),
        power_map(problem, 0.25).double(),
        linear_map(problem).double(),
    )
    for time_map in cases:
        time = samples.detach().clone().requires_grad_(True)
        slope = partial(time_map.tau(time), time)
        assert torch.allclose(slope, time_map.derivative(time), atol=1e-8, rtol=1e-6)


def test_logarithmic_and_power_derivatives_match_the_closed_form() -> None:
    problem = TwoLayerTransient()
    duration = problem.t_final - problem.t_min
    time = torch.tensor([[0.0], [0.02], [0.1]], dtype=torch.float64)
    logarithmic = logarithmic_map(problem).double()
    alpha = float(logarithmic.alpha)
    expected_log = (2.0 * alpha) / (duration * (1.0 + alpha * time / duration) * math.log1p(alpha))
    assert torch.allclose(logarithmic.derivative(time), expected_log, atol=1e-10)
    power = power_map(problem, 0.5).double()
    positive = time.clone()
    positive[0, 0] = 1e-6
    ratio = positive / duration
    expected_power = (2.0 * 0.5) / duration * ratio.pow(-0.5)
    assert torch.allclose(power.derivative(positive), expected_power, rtol=1e-6)
    product = positive * power.derivative(positive)
    assert torch.allclose(product, 2.0 * 0.5 * ratio.pow(0.5), rtol=1e-6)


def test_unit_gamma_matches_the_linear_map() -> None:
    problem = TwoLayerTransient()
    time = torch.linspace(0.0, problem.t_final, 33).view(-1, 1)
    linear = linear_map(problem)
    unit = power_map(problem, 1.0)
    assert torch.allclose(linear.tau(time), unit.tau(time), atol=1e-7)
    assert torch.allclose(linear.derivative(time), unit.derivative(time), atol=1e-6)


def test_hard_initial_uses_physical_time_and_matches_the_published_linear_network() -> None:
    problem = TwoLayerTransient()
    layer = TimeParameterizedLayer(
        problem,
        problem.x_left,
        problem.interface,
        linear_map(problem),
        network=_Constant(),
    )
    x = torch.tensor([[0.25]])
    t = torch.tensor([[0.03]])
    expected = problem.initial_temperature(x) + t
    assert torch.allclose(layer(x, t), expected, atol=1e-6)
    zeros = torch.zeros_like(t)
    assert torch.allclose(layer(x, zeros), problem.initial_temperature(x), atol=1e-6)

    set_seed(0)
    published_1, _published_2 = build_hard_pair(problem)
    set_seed(0)
    mapped_1, _mapped_2 = build_time_pair(problem, linear_map(problem))
    assert float(mapped_1.network.t_min) == -1.0
    assert float(mapped_1.network.t_span) == 2.0
    x_grid = torch.linspace(0.05, 0.45, 4).view(-1, 1)
    t_grid = torch.tensor([[0.0], [1e-4], [0.02], [0.1]])
    left_x = x_grid.detach().clone().requires_grad_(True)
    left_t = t_grid.detach().clone().requires_grad_(True)
    right_x = x_grid.detach().clone().requires_grad_(True)
    right_t = t_grid.detach().clone().requires_grad_(True)
    left = published_1(left_x, left_t)
    right = mapped_1(right_x, right_t)
    assert torch.allclose(left, right, atol=1e-7)
    assert torch.allclose(partial(left, left_t), partial(right, right_t), atol=1e-6)
    assert torch.allclose(partial(left, left_x), partial(right, right_x), atol=1e-6)


def test_physical_time_derivative_follows_the_chain_rule_and_stays_finite_for_positive_t() -> None:
    problem = TwoLayerTransient()
    set_seed(2)
    layer, _other = build_time_pair(problem, power_map(problem, 0.5))
    x = torch.tensor([[0.2], [0.4]], requires_grad=True)
    t = torch.tensor([[1e-3], [0.02]], requires_grad=True)
    temperature = layer(x, t)
    rate = partial(temperature, t)
    tau = layer.time_map.tau(t).detach().requires_grad_(True)
    network_value = layer.network(x.detach(), tau)
    manual = network_value.detach() + t.detach() * partial(network_value, tau).detach() * layer.time_map.derivative(t).detach()
    assert torch.allclose(rate, manual, atol=1e-5, rtol=1e-4)
    step = 1e-5
    difference = (layer(x.detach(), t.detach() + step) - layer(x.detach(), t.detach() - step)) / (2.0 * step)
    assert torch.allclose(rate, difference, atol=2e-3, rtol=2e-3)
    material = ConstantMaterial(problem.conductivity_1, problem.density_1, problem.specific_heat_1)
    residual = layer_residual(layer, x.detach().clone().requires_grad_(True), t.detach().clone().requires_grad_(True), material)
    assert torch.isfinite(residual).all()


def test_power_below_one_is_finite_in_value_and_flux_but_singular_in_time_at_zero() -> None:
    problem = TwoLayerTransient()
    set_seed(3)
    layer, _other = build_time_pair(problem, power_map(problem, 0.5))
    x = torch.tensor([[0.25], [0.5]], requires_grad=True)
    t = torch.zeros_like(x, requires_grad=True)
    temperature = layer(x, t)
    slope = partial(temperature, x)
    rate = partial(temperature, t)
    assert torch.isfinite(temperature).all()
    assert torch.isfinite(slope).all()
    assert torch.isnan(rate).all()
    assert not math.isfinite(float(layer.time_map.derivative(t[:1]).detach()))
    analytic_slope = math.pi * math.cos(math.pi * 0.25)
    assert abs(float(slope[0].detach()) - analytic_slope) < 1e-5


def test_identical_seed_gives_identical_network_weights_for_every_map() -> None:
    problem = TwoLayerTransient()
    fingerprints = []
    for time_map in (linear_map(problem), logarithmic_map(problem), power_map(problem, 0.25)):
        set_seed(0)
        first, second = build_time_pair(problem, time_map)
        fingerprints.append(_fingerprint(first))
        assert torch.equal(_fingerprint(first), _fingerprint(first))
        assert not torch.equal(_fingerprint(first), _fingerprint(second))
    for later in fingerprints[1:]:
        assert torch.equal(fingerprints[0], later)


def test_selection_uses_all_four_metrics_and_does_not_duplicate_known_full_runs() -> None:
    rows = [
        _power_row(0.25, 1.0, 1.0, 1.0, 1.0),
        _power_row(0.5, 0.4, 0.4, 0.4, 3.0),
        _power_row(0.75, 0.5, 0.5, 0.5, 0.5),
        _power_row(1.0, 1.0, 1.0, 1.0, 1.0),
    ]
    decision = select_power_gamma(rows)
    assert decision["winner_gamma"] == 0.75
    assert decision["duplicate_of"] is None
    tied = [
        _power_row(0.5, 0.5, 0.5, 0.5, 0.5),
        _power_row(0.75, 0.5, 0.5, 0.5, 0.5),
        _power_row(1.0, 1.0, 1.0, 1.0, 1.0),
    ]
    tie = select_power_gamma(tied)
    assert tie["winner_gamma"] == 0.75
    singular = [
        _power_row(0.25, 1.0, 1.0, math.nan, 1.0),
        _power_row(1.0, 1.0, 1.0, 1.0, 1.0),
    ]
    skipped = select_power_gamma(singular)
    assert skipped["winner_gamma"] == 1.0
    assert skipped["duplicate_of"] == "linear"


def test_joint_success_is_not_decided_by_relative_l2_alone() -> None:
    baseline = _success_score(1.0)
    better_field_worse_flux = _success_score(1.0)
    better_field_worse_flux["relative_l2"] = 0.5
    better_field_worse_flux["flux_rmse_0_01"] = 2.0
    assert not passes(better_field_worse_flux, baseline)
    accepted = _success_score(0.8)
    assert passes(accepted, baseline)
    late = _success_score(0.8)
    late["late_relative_l2"] = 1.6
    assert not passes(late, baseline)
    poisoned = _success_score(0.8)
    poisoned["mean_residual_rmse"] = math.nan
    assert not passes(poisoned, baseline)
    flags = success_flags(poisoned, baseline)
    assert flags["finite"] is False
    assert flags["residual_not_worse"] is False
    assert flags["relative_l2_improved"] is True
    assert flags["early_flux_improved"] is True
    recommendation = recommend(
        [
            {"name": "logarithmic", "label": "C", "failure": None, "score": better_field_worse_flux},
            {"name": "power_0_50", "label": "D", "failure": None, "score": accepted},
        ],
        baseline,
    )
    assert recommendation["choice"] == "power_0_50"
    empty = recommend(
        [{"name": "logarithmic", "label": "C", "failure": None, "score": better_field_worse_flux}],
        baseline,
    )
    assert empty["choice"] == "e4_3_b"


class _Constant(torch.nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)


def _fingerprint(model: TimeParameterizedLayer) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1).cpu() for parameter in model.parameters()])


def _power_row(gamma: float, relative_l2: float, flux: float, residual: float, early: float) -> dict[str, object]:
    return {
        "name": f"power_{gamma}",
        "gamma": gamma,
        "failure": None,
        "score": {
            "relative_l2": relative_l2,
            "flux_rmse_0_01": flux,
            "mean_residual_rmse": residual,
            "early_relative_l2": early,
        },
    }


def _success_score(scale: float) -> dict[str, float]:
    return {
        "relative_l2": scale,
        "flux_rmse_0_01": scale,
        "mean_residual_rmse": scale,
        "early_relative_l2": scale,
        "late_relative_l2": scale,
        "temperature_jump_max": scale,
        "flux_mismatch_over_scale": scale,
    }
