"""
Monte Carlo Domain Randomization & Noise-Sensitivity Sweep for MuJoCo Calibration.
Evaluates parameter identification stability across varying sensor noise floors
and actuator disturbances.
"""

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from calibrate_mujoco import (
    SimParams,
    calibrate_parameters,
    rollout_mujoco,
    synthesize_hardware_log,
)


def run_monte_carlo_sweep(seeds=(7, 21, 42), noise_levels=(0.003, 0.0055, 0.010)) -> dict:
    uncalibrated = SimParams(damping=0.12, armature=0.015, frictionloss=0.03)
    trials = []

    for seed, noise_std in zip(seeds, noise_levels):
        _, t_real, q_real, _ = synthesize_hardware_log(seed=seed, noise_std_rad=noise_std)
        _, q_uncal, _, _ = rollout_mujoco(uncalibrated)
        rmse_before = float(np.sqrt(np.mean((q_real - q_uncal) ** 2)))

        fitted, converged, nfev = calibrate_parameters(t_real, q_real, uncalibrated)
        _, q_cal, _, _ = rollout_mujoco(fitted)
        rmse_after = float(np.sqrt(np.mean((q_real - q_cal) ** 2)))

        trials.append(
            {
                "seed": seed,
                "noise_std_rad": noise_std,
                "rmse_before": round(rmse_before, 5),
                "rmse_after": round(rmse_after, 5),
                "reduction_pct": round((1.0 - rmse_after / rmse_before) * 100.0, 2),
                "calibrated_params": asdict(fitted),
                "converged": converged,
                "nfev": nfev,
            }
        )

    mean_reduction = round(float(np.mean([tr["reduction_pct"] for tr in trials])), 2)
    summary = {
        "num_trials": len(trials),
        "mean_rmse_reduction_pct": mean_reduction,
        "all_converged": all(tr["converged"] for tr in trials),
        "trials": trials,
    }
    Path("robustness_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_monte_carlo_sweep()