import numpy as np
from importlib import import_module

run_monte_carlo_sweep = import_module("verify_robustness").run_monte_carlo_sweep
from calibrate_mujoco import (
    SimParams,
    calibrate_parameters,
    rollout_mujoco,
    synthesize_hardware_log,
)


def test_mujoco_rollout_shapes_and_finiteness():
    t, qpos, qvel, ctrl = rollout_mujoco(SimParams(damping=0.3, armature=0.04, frictionloss=0.1))
    assert len(t) == 300  # 3.0s @ 100 Hz
    assert qpos.shape == t.shape == qvel.shape == ctrl.shape
    assert np.all(np.isfinite(qpos))
    assert np.all(np.isfinite(qvel))


def test_calibration_recovers_physical_parameters_within_tolerance():
    truth, t_real, q_real, _ = synthesize_hardware_log(seed=42, noise_std_rad=0.005)
    guess = SimParams(damping=0.10, armature=0.01, frictionloss=0.02)

    fitted, converged, _ = calibrate_parameters(t_real, q_real, guess)
    assert converged is True
    assert 0.30 <= fitted.damping <= 0.70
    assert np.isclose(fitted.armature, truth.armature, atol=0.03)
    # Combined dissipation equivalence (viscous damping + Coulomb friction trade-off)
    true_dissipation = truth.damping + 0.65 * truth.frictionloss
    fitted_dissipation = fitted.damping + 0.65 * fitted.frictionloss
    assert np.isclose(fitted_dissipation, true_dissipation, atol=0.04)


def test_calibration_reduces_trajectory_rmse_by_over_90_percent():
    _, t_real, q_real, _ = synthesize_hardware_log(seed=42, noise_std_rad=0.005)
    guess = SimParams(damping=0.12, armature=0.015, frictionloss=0.03)

    _, q_before, _, _ = rollout_mujoco(guess)
    rmse_before = float(np.sqrt(np.mean((q_real - q_before) ** 2)))

    fitted, _, _ = calibrate_parameters(t_real, q_real, guess)
    _, q_after, _, _ = rollout_mujoco(fitted)
    rmse_after = float(np.sqrt(np.mean((q_real - q_after) ** 2)))

    assert rmse_after < rmse_before * 0.10




def test_monte_carlo_sweep_converges_across_noise_regimes():
    summary = run_monte_carlo_sweep(seeds=(7, 42), noise_levels=(0.003, 0.008))
    assert summary["all_converged"] is True
    assert summary["mean_rmse_reduction_pct"] > 90.0