# MuJoCo Sim-to-Real Joint Calibration & Telemetry Verification

End-to-end physics system identification pipeline that calibrates rigid-body joint parameters (`damping`, `armature`, `frictionloss`) inside **MuJoCo** against noisy, quantized 100 Hz hardware encoder telemetry using bounded nonlinear least squares (`scipy.optimize.least_squares`).

## Trajectory Convergence & Residual Analysis
![MuJoCo Sim-to-Real Calibration Plot](calibration_plot.png)

## Key Technical Details
- **Physics Engine:** MuJoCo (`RK4` integrator at `500 Hz`, decimated to `100 Hz` telemetry)
- **Identified Physical Parameters:**
  - Viscous joint damping (`damping`)
  - Motor rotor reflected inertia (`armature`)
  - Dry Coulomb static/kinetic friction (`frictionloss`)
- **Excitation Signal:** Multi-frequency sinusoid + step torque input for parameter observability
- **Sensor Model:** 12-bit rotary encoder quantization (`~0.0015 rad`) + Gaussian measurement noise (`σ = 0.0055 rad`)
- **Validation:** Trajectory RMSE drops from uncalibrated CAD/URDF estimates down to the physical sensor noise floor (verified in `calibration_report.json` and `tests/test_calibration.py`).

## Quickstart
```bash
pip install -r requirements.txt
python calibrate_mujoco.py
pytest -v