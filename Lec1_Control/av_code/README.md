# Autonomous Vehicles — Control Methods Code Package

Educational implementations of all control methods from the AV course.

## Files

| File | Contents |
|------|----------|
| `vehicle_models.py` | Kinematic bicycle, dynamic bicycle, linearized state-space, path generators |
| `geometric_controllers.py` | Pure Pursuit, Stanley controller |
| `pid_controller.py` | PID with anti-windup, longitudinal + lateral variants |
| `lqr_controller.py` | LQR, LQI with gain scheduling by speed |
| `mpc_controller.py` | Kinematic MPC (nonlinear, SLSQP), Linear MPC (QP) |
| `main_simulation.py` | Runs all 5 controllers on a double lane-change, produces comparison plots |

## Quick Start

```bash
pip install numpy scipy matplotlib
python main_simulation.py
```

This produces `comparison_results.png` with:
- XY path tracking overlay
- Cross-track error time series
- Steering angle time series
- RMS error bar chart
- Steering smoothness bar chart

### Comparative Results
![Comparison Results](comparison_results.png)

## Vehicle Model Hierarchy

```
Point-mass ──→ Kinematic Bicycle ──→ Dynamic Bicycle ──→ 7-DOF
  (spacing)      (path geometry)      (yaw/lateral)    (per-wheel)
```

## Controller Hierarchy

```
Pure Pursuit / Stanley ──→ PID ──→ LQR/LQI ──→ MPC ──→ AI-based
   (geometric)           (feedback) (optimal)  (constrained) (learned)
```

## Key Equations

### Kinematic Bicycle
```
ẋ = v cos(ψ + β)
ẏ = v sin(ψ + β)
ψ̇ = (v/L) tan(δ) cos(β)
v̇ = a
```

### Pure Pursuit
```
δ = arctan(2·L·sin(α) / l_d)
```

### Stanley
```
δ = ψ_e + arctan(k · e_ct / (v + ε))
```

### LQR
```
ẋ = Ax + Bu,  u = -Kx
J = ∫(xᵀQx + uᵀRu)dt
AᵀP + PA - PBR⁻¹BᵀP + Q = 0
K = R⁻¹BᵀP
```

### MPC
```
min Σ(xᵀQx + uᵀRu + ΔuᵀSΔu)
s.t. x_{k+1} = f(x_k, u_k)
     u_min ≤ u ≤ u_max
```

## Author

Dr. Csaba Hajdu — Széchenyi István University, 2026
