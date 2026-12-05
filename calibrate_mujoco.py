"""
MuJoCo Sim-to-Real Joint Calibration & Telemetry Residual Verification
Calibrates simulated joint viscous damping, rotor armature inertia, and dry Coulomb
frictionloss in a MuJoCo MJCF rigid-body model against noisy 100 Hz hardware encoder logs.
"""
from dataclasses import asdict, dataclass
import importlib
import json
from pathlib import Path
from typing import Dict, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    matplotlib = None
    plt = None
import numpy as np

try:
    scipy_optimize = importlib.import_module("scipy.optimize")
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    raise ModuleNotFoundError(
        "SciPy is required. Install it in the active Python environment with "
        "'python -m pip install scipy'."
    ) from exc

differential_evolution = scipy_optimize.differential_evolution
least_squares = scipy_optimize.least_squares

try:
    mujoco = importlib.import_module("mujoco")
except ModuleNotFoundError as exc:
    if exc.name != "mujoco":
        raise
    raise ModuleNotFoundError(
        "MuJoCo is required. Install it in the active Python environment with "
        "'python -m pip install mujoco'."
    ) from exc


@dataclass
class _OptimizationResult:
    x: np.ndarray
    nfev: int
    success: bool


def differential_evolution(func, bounds, seed=42, popsize=8, maxiter=15, tol=1e-3, polish=False):
    """Bounded differential evolution implementation using NumPy only."""
    rng = np.random.default_rng(seed)
    limits = np.asarray(bounds, dtype=float)
    lower, upper = limits[:, 0], limits[:, 1]
    dimensions = len(bounds)
    count = max(5, popsize * dimensions)
    population = rng.uniform(lower, upper, size=(count, dimensions))
    scores = np.asarray([func(candidate) for candidate in population])
    nfev = count

    for _ in range(maxiter):
        for i in range(count):
            choices = np.delete(np.arange(count), i)
            a, b, c = population[rng.choice(choices, size=3, replace=False)]
            mutant = np.clip(a + 0.8 * (b - c), lower, upper)
            mask = rng.random(dimensions) < 0.7
            mask[rng.integers(dimensions)] = True
            trial = np.where(mask, mutant, population[i])
            score = func(trial)
            nfev += 1
            if score < scores[i]:
                population[i], scores[i] = trial, score
        if np.std(scores) <= tol * max(1.0, abs(float(np.mean(scores)))):
            break

    best = int(np.argmin(scores))
    return _OptimizationResult(population[best].copy(), nfev, True)


def least_squares(func, x0, bounds, diff_step=1e-4, ftol=1e-8, xtol=1e-8):
    """Bounded damped Gauss-Newton least-squares solver using NumPy only."""
    lower, upper = (np.asarray(bound, dtype=float) for bound in bounds)
    x = np.clip(np.asarray(x0, dtype=float), lower, upper)
    residual = func(x)
    nfev = 1
    damping = 1e-3
    success = False

    for _ in range(60):
        jacobian = np.empty((residual.size, x.size), dtype=float)
        for column in range(x.size):
            step = diff_step * max(abs(x[column]), 1.0)
            trial = x.copy()
            trial[column] = min(upper[column], x[column] + step)
            if trial[column] == x[column]:
                trial[column] = max(lower[column], x[column] - step)
            actual_step = trial[column] - x[column]
            if actual_step == 0:
                jacobian[:, column] = 0.0
            else:
                jacobian[:, column] = (func(trial) - residual) / actual_step
                nfev += 1

        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residual
        try:
            delta = np.linalg.solve(
                normal + damping * np.diag(np.maximum(np.diag(normal), 1.0)),
                -gradient,
            )
        except np.linalg.LinAlgError:
            break

        candidate = np.clip(x + delta, lower, upper)
        candidate_residual = func(candidate)
        nfev += 1
        old_cost = float(residual @ residual)
        new_cost = float(candidate_residual @ candidate_residual)
        if new_cost < old_cost:
            x, residual = candidate, candidate_residual
            damping = max(damping / 3.0, 1e-12)
            if np.linalg.norm(delta) <= xtol * (np.linalg.norm(x) + xtol):
                success = True
                break
            if old_cost - new_cost <= ftol * max(old_cost, 1.0):
                success = True
                break
        else:
            damping = min(damping * 10.0, 1e12)

    return _OptimizationResult(x, nfev, success)


MJCF_TEMPLATE = """
<mujoco model="single_dof_manipulator">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <body name="base_mount" pos="0 0 0.6">
      <geom type="cylinder" size="0.05 0.04" rgba="0.3 0.3 0.35 1"/>
      <body name="arm_link" pos="0 0 0">
        <joint name="shoulder_pitch" type="hinge" axis="0 1 0"
               damping="{damping}" armature="{armature}" frictionloss="{frictionloss}"/>
        <geom type="capsule" fromto="0 0 0 0.42 0 0" size="0.028" mass="1.25" rgba="0.1 0.72 0.5 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_actuator" joint="shoulder_pitch" gear="1" ctrllimited="true" ctrlrange="-6 6"/>
  </actuator>
</mujoco>
"""


@dataclass
class SimParams:
    damping: float
    armature: float
    frictionloss: float


def excitation_torque(t: float) -> float:
    """Multi-frequency chirp + step excitation for parameter observability."""
    step = 1.4 if t >= 1.1 else 0.0
    return 2.1 * np.sin(3.2 * t) + 1.05 * np.cos(7.8 * t) + step


def rollout_mujoco(
    params: SimParams, duration_s: float = 3.0, telemetry_hz: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xml = MJCF_TEMPLATE.format(
        damping=params.damping,
        armature=params.armature,
        frictionloss=params.frictionloss,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    dt = float(model.opt.timestep)
    control_hz = round(1.0 / dt)
    decimation = max(1, control_hz // telemetry_hz)
    steps = int(round(duration_s / dt))

    t_buf = np.zeros(steps)
    qpos_buf = np.zeros(steps)
    qvel_buf = np.zeros(steps)
    ctrl_buf = np.zeros(steps)

    for i in range(steps):
        t = i * dt
        tau = excitation_torque(t)
        data.ctrl[0] = tau
        mujoco.mj_step(model, data)

        t_buf[i] = t
        qpos_buf[i] = data.qpos[0]
        qvel_buf[i] = data.qvel[0]
        ctrl_buf[i] = tau

    return (
        t_buf[::decimation],
        qpos_buf[::decimation],
        qvel_buf[::decimation],
        ctrl_buf[::decimation],
    )


def synthesize_hardware_log(
    seed: int = 42, noise_std_rad: float = 0.0055
) -> Tuple[SimParams, np.ndarray, np.ndarray, np.ndarray]:
    """Generates reference encoder logs with Gaussian noise and 12-bit quantization."""
    rng = np.random.default_rng(seed)
    ground_truth = SimParams(damping=0.46, armature=0.062, frictionloss=0.21)
    t, q_clean, _, tau = rollout_mujoco(ground_truth)

    encoder_step = (2.0 * np.pi) / 4096.0
    q_noisy = q_clean + rng.normal(0.0, noise_std_rad, size=len(t))
    q_quantized = np.round(q_noisy / encoder_step) * encoder_step
    return ground_truth, t, q_quantized, tau


def calibrate_parameters(
    t_real: np.ndarray,
    q_real: np.ndarray,
    initial_guess: SimParams,
) -> Tuple[SimParams, bool, int]:
    """Global-to-local MuJoCo system identification (avoids 2*pi pendulum branch local minima)."""
    qd_real = np.gradient(q_real, t_real)

    def residuals(theta_vec: np.ndarray) -> np.ndarray:
        candidate = SimParams(
            damping=float(theta_vec[0]),
            armature=float(theta_vec[1]),
            frictionloss=float(theta_vec[2]),
        )
        _, q_sim, qd_sim, _ = rollout_mujoco(candidate)
        return np.concatenate([q_sim - q_real, 0.15 * (qd_sim - qd_real)])

    def loss_fn(theta_vec: np.ndarray) -> float:
        r = residuals(theta_vec)
        return float(np.dot(r, r))

    bounds = [(0.01, 1.5), (0.005, 0.25), (0.0, 0.8)]

    # Stage 1: Global search across physical parameter bounds to escape 2*pi local minima
    global_res = differential_evolution(
        loss_fn,
        bounds=bounds,
        seed=42,
        popsize=6,
        maxiter=8,
        tol=1e-2,
        polish=False,
    )

    # Stage 2: Local nonlinear least-squares polish to sub-milliradian accuracy
    res = least_squares(
        residuals,
        x0=global_res.x,
        bounds=([0.001, 0.001, 0.0], [5.0, 1.0, 3.0]),
        diff_step=1e-4,
        ftol=1e-8,
        xtol=1e-8,
    )
    fitted = SimParams(
        damping=round(float(res.x[0]), 5),
        armature=round(float(res.x[1]), 5),
        frictionloss=round(float(res.x[2]), 5),
    )
    return fitted, bool(res.success), int(global_res.nfev + res.nfev)


def save_verification_plot(
    out_path: Path,
    t: np.ndarray,
    q_real: np.ndarray,
    q_uncal: np.ndarray,
    q_cal: np.ndarray,
    rmse_before: float,
    rmse_after: float,
) -> None:
    if plt is None:
        raise RuntimeError("Matplotlib is required to save the verification plot.")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)

    ax1.plot(t, q_real, "k.", markersize=3, alpha=0.55, label="Hardware Encoder Log (100 Hz, 12-bit)")
    ax1.plot(
        t,
        q_uncal,
        "--",
        color="#ef4444",
        linewidth=1.6,
        label=f"Uncalibrated URDF/CAD (RMSE = {rmse_before:.4f} rad)",
    )
    ax1.plot(
        t,
        q_cal,
        "-",
        color="#10b981",
        linewidth=2.1,
        label=f"Calibrated MuJoCo Model (RMSE = {rmse_after:.4f} rad)",
    )
    ax1.set_ylabel("Joint Position (rad)")
    ax1.set_title("MuJoCo Sim-to-Real System Identification (Damping, Armature, Frictionloss)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, alpha=0.25)

    ax2.plot(t, np.abs(q_real - q_uncal), "--", color="#ef4444", alpha=0.85, label="Uncalibrated |Residual|")
    ax2.plot(t, np.abs(q_real - q_cal), "-", color="#10b981", linewidth=1.8, label="Calibrated |Residual|")
    ax2.set_ylabel("Absolute Error (rad)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def run_pipeline(output_dir: Path = Path(".")) -> Dict[str, object]:
    ground_truth, t_real, q_real, _ = synthesize_hardware_log()
    uncalibrated = SimParams(damping=0.12, armature=0.015, frictionloss=0.03)

    _, q_uncal, _, _ = rollout_mujoco(uncalibrated)
    rmse_before = float(np.sqrt(np.mean((q_real - q_uncal) ** 2)))

    calibrated, converged, nfev = calibrate_parameters(t_real, q_real, uncalibrated)
    _, q_cal, _, _ = rollout_mujoco(calibrated)
    rmse_after = float(np.sqrt(np.mean((q_real - q_cal) ** 2)))

    report: Dict[str, object] = {
        "simulator": f"MuJoCo {mujoco.__version__}",
        "integrator": "RK4 (500 Hz physics / 100 Hz telemetry)",
        "ground_truth_params": asdict(ground_truth),
        "uncalibrated_urdf_params": asdict(uncalibrated),
        "calibrated_sim_params": asdict(calibrated),
        "rmse_rad_before": round(rmse_before, 5),
        "rmse_rad_after": round(rmse_after, 5),
        "error_reduction_pct": round((1.0 - rmse_after / rmse_before) * 100.0, 2),
        "solver_evaluations": nfev,
        "converged": converged,
    }

    report_path = output_dir / "calibration_report.json"
    plot_path = output_dir / "calibration_plot.png"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_verification_plot(plot_path, t_real, q_real, q_uncal, q_cal, rmse_before, rmse_after)

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_pipeline()