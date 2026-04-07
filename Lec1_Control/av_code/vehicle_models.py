"""
Vehicle Dynamics Models for Autonomous Vehicles
================================================
Kinematic Bicycle, Dynamic Bicycle, and utility functions.

References:
  - Rajamani, Vehicle Dynamics and Control, 3rd ed.
  - Kong et al., Kinematic and Dynamic Vehicle Models for Autonomous Driving
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class VehicleParams:
    """Standard bicycle-model parameter set."""
    L: float = 2.9        # wheelbase [m]
    l_f: float = 1.2      # CG to front axle [m]
    l_r: float = 1.7      # CG to rear axle [m]
    m: float = 1500.0      # mass [kg]
    I_z: float = 2500.0    # yaw inertia [kg·m²]
    C_f: float = 80000.0   # front cornering stiffness [N/rad]
    C_r: float = 90000.0   # rear cornering stiffness [N/rad]
    max_steer: float = np.deg2rad(35)  # max steering angle [rad]
    max_speed: float = 40.0            # max speed [m/s]


# ─── Kinematic Bicycle Model ─────────────────────────────────────────────────

def kinematic_bicycle(state: np.ndarray, delta: float, a: float,
                      p: VehicleParams, dt: float) -> np.ndarray:
    """
    Kinematic bicycle model (Euler integration).

    State: [x, y, psi, v]
      x, y   — position [m]
      psi    — heading [rad]
      v      — forward speed [m/s]

    Inputs:
      delta  — front steering angle [rad]
      a      — longitudinal acceleration [m/s²]

    Returns: next state
    """
    x, y, psi, v = state
    delta = np.clip(delta, -p.max_steer, p.max_steer)

    # Slip angle at CG (rear-axle reference)
    beta = np.arctan2(p.l_r * np.tan(delta), p.L)

    x_next   = x   + v * np.cos(psi + beta) * dt
    y_next   = y   + v * np.sin(psi + beta) * dt
    psi_next = psi + (v / p.L) * np.tan(delta) * np.cos(beta) * dt
    v_next   = v   + a * dt
    v_next   = np.clip(v_next, 0.0, p.max_speed)

    return np.array([x_next, y_next, psi_next, v_next])


# ─── Dynamic Bicycle Model ───────────────────────────────────────────────────

def dynamic_bicycle(state: np.ndarray, delta: float, a: float,
                    p: VehicleParams, dt: float) -> np.ndarray:
    """
    Dynamic bicycle model with linear tire forces (Euler integration).

    State: [x, y, psi, v_x, v_y, r]
      x, y   — position [m]
      psi    — heading [rad]
      v_x    — longitudinal velocity [m/s]
      v_y    — lateral velocity [m/s]
      r      — yaw rate [rad/s]

    Inputs:
      delta  — front steering angle [rad]
      a      — longitudinal acceleration [m/s²]

    Returns: next state
    """
    x, y, psi, vx, vy, r = state
    delta = np.clip(delta, -p.max_steer, p.max_steer)
    vx = max(vx, 0.5)  # avoid division by zero

    # Slip angles
    alpha_f = delta - np.arctan2(vy + p.l_f * r, vx)
    alpha_r = -np.arctan2(vy - p.l_r * r, vx)

    # Linear tire forces
    F_yf = p.C_f * alpha_f
    F_yr = p.C_r * alpha_r

    # Equations of motion
    dvx = a - (1.0 / p.m) * F_yf * np.sin(delta) + vy * r
    dvy = (1.0 / p.m) * (F_yf * np.cos(delta) + F_yr) - vx * r
    dr  = (1.0 / p.I_z) * (p.l_f * F_yf * np.cos(delta) - p.l_r * F_yr)

    # Integrate
    x_next   = x   + (vx * np.cos(psi) - vy * np.sin(psi)) * dt
    y_next   = y   + (vx * np.sin(psi) + vy * np.cos(psi)) * dt
    psi_next = psi + r * dt
    vx_next  = vx  + dvx * dt
    vy_next  = vy  + dvy * dt
    r_next   = r   + dr * dt

    return np.array([x_next, y_next, psi_next, vx_next, vy_next, r_next])


# ─── Linearized Bicycle (state-space for LQR) ────────────────────────────────

def linearized_lateral_matrices(p: VehicleParams, Ux: float):
    """
    Linearized lateral dynamics: ẋ = A x + B δ
    State: x = [e_y, e_psi, v_y, r]

    Ux: forward speed [m/s] (treated as parameter)
    Returns: (A, B) continuous-time matrices
    """
    Ux = max(Ux, 1.0)
    A = np.array([
        [0, Ux, 1, 0],
        [0,  0, 0, 1],
        [0,  0, -(p.C_f + p.C_r) / (p.m * Ux),
                   (p.l_r * p.C_r - p.l_f * p.C_f) / (p.m * Ux) - Ux],
        [0,  0, (p.l_r * p.C_r - p.l_f * p.C_f) / (p.I_z * Ux),
                   -(p.l_f**2 * p.C_f + p.l_r**2 * p.C_r) / (p.I_z * Ux)],
    ])
    B = np.array([
        [0],
        [0],
        [p.C_f / p.m],
        [p.l_f * p.C_f / p.I_z],
    ])
    return A, B


# ─── Reference Path Generators ────────────────────────────────────────────────

def generate_sine_path(length: float = 200.0, amplitude: float = 5.0,
                       period: float = 60.0, ds: float = 0.5):
    """Sine-wave reference path. Returns (cx, cy, cyaw, ck)."""
    s = np.arange(0, length, ds)
    cx = s.copy()
    cy = amplitude * np.sin(2.0 * np.pi * s / period)
    cyaw = np.arctan2(np.gradient(cy), np.gradient(cx))
    ck = np.gradient(cyaw) / ds  # curvature
    return cx, cy, cyaw, ck


def generate_circle_path(radius: float = 30.0, ds: float = 0.5):
    """Circular reference path. Returns (cx, cy, cyaw, ck)."""
    theta = np.arange(0, 2 * np.pi, ds / radius)
    cx = radius * np.cos(theta) + radius
    cy = radius * np.sin(theta)
    cyaw = theta + np.pi / 2
    ck = np.ones_like(theta) / radius
    return cx, cy, cyaw, ck


def generate_lane_change(length: float = 150.0, offset: float = 3.5,
                         transition: float = 30.0, ds: float = 0.5):
    """Double lane-change reference path."""
    s = np.arange(0, length, ds)
    cx = s.copy()
    cy = np.zeros_like(s)
    # Smooth sigmoid transitions
    start1, start2 = 30.0, 80.0
    for i, x in enumerate(s):
        cy[i] = offset * (1 / (1 + np.exp(-(x - start1) / 3.0))
                         - 1 / (1 + np.exp(-(x - start2) / 3.0)))
    cyaw = np.arctan2(np.gradient(cy), np.gradient(cx))
    ck = np.gradient(cyaw) / ds
    return cx, cy, cyaw, ck


# ─── Utility ──────────────────────────────────────────────────────────────────

def find_nearest_index(cx, cy, x, y):
    """Find index of closest point on path to (x, y)."""
    dx = np.array(cx) - x
    dy = np.array(cy) - y
    return int(np.argmin(dx**2 + dy**2))


def normalize_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


if __name__ == "__main__":
    # Quick test: simulate kinematic bicycle in a circle
    p = VehicleParams()
    state = np.array([0.0, 0.0, 0.0, 5.0])
    dt = 0.05
    trajectory = [state.copy()]

    for _ in range(400):
        state = kinematic_bicycle(state, np.deg2rad(10), 0.0, p, dt)
        trajectory.append(state.copy())

    traj = np.array(trajectory)
    print(f"Kinematic bicycle test: {len(traj)} steps,",
          f"final pos=({traj[-1,0]:.1f}, {traj[-1,1]:.1f})")
