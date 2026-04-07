"""
LQR / LQI Controllers for Lateral Vehicle Control
===================================================
Optimal state feedback for the linearized bicycle model.

State: x = [e_y, e_psi, v_y, r]  (lateral error dynamics)
Input: u = delta (steering angle)

References:
  - Anderson & Moore, Optimal Control: Linear Quadratic Methods
  - Rajamani, Vehicle Dynamics and Control, Ch. 3
"""

import numpy as np
from scipy import linalg
from vehicle_models import VehicleParams, linearized_lateral_matrices


def solve_dare(A, B, Q, R):
    """
    Solve the discrete-time algebraic Riccati equation (DARE).
    Returns (P, K) where K is the optimal gain.
    """
    P = linalg.solve_discrete_are(A, B, Q, R)
    K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)
    return P, K


def solve_care(A, B, Q, R):
    """
    Solve the continuous-time algebraic Riccati equation (CARE).
    Returns (P, K) where u = -K x.
    """
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return P, K


class LQRLateralController:
    """
    LQR lateral path-tracking controller.

    Uses the linearized bicycle model around forward speed Ux.
    Computes: δ = -K [e_y, e_ψ, v_y, r]ᵀ + δ_ff(κ)

    Supports gain scheduling by speed.
    """

    def __init__(self, params: VehicleParams, dt: float = 0.05,
                 Q_diag: tuple = (1.0, 1.0, 0.1, 0.1),
                 R_diag: tuple = (10.0,)):
        self.p = params
        self.dt = dt
        self.Q = np.diag(Q_diag)
        self.R = np.diag(R_diag)
        self._gain_cache = {}

    def _get_gain(self, Ux: float) -> np.ndarray:
        """Compute (or cache) LQR gain for given speed."""
        speed_key = round(Ux, 1)
        if speed_key not in self._gain_cache:
            A_c, B_c = linearized_lateral_matrices(self.p, Ux)
            # Discretize (ZOH approximation)
            n = A_c.shape[0]
            A_d = np.eye(n) + A_c * self.dt
            B_d = B_c * self.dt
            _, K = solve_dare(A_d, B_d, self.Q, self.R)
            self._gain_cache[speed_key] = K
        return self._gain_cache[speed_key]

    def compute(self, e_y: float, e_psi: float, v_y: float, r: float,
                Ux: float, curvature: float = 0.0) -> float:
        """
        Compute steering command.

        Args:
            e_y       — lateral error [m]
            e_psi     — heading error [rad]
            v_y       — lateral velocity [m/s]
            r         — yaw rate [rad/s]
            Ux        — forward speed [m/s]
            curvature — reference path curvature [1/m] for feedforward

        Returns: steering angle δ [rad]
        """
        K = self._get_gain(Ux)
        x = np.array([e_y, e_psi, v_y, r])
        delta_fb = -float((K @ x).item())

        # Feedforward from curvature: δ_ff ≈ L·κ (kinematic approximation)
        delta_ff = self.p.L * curvature

        delta = delta_fb + delta_ff
        return np.clip(delta, -self.p.max_steer, self.p.max_steer)


class LQILateralController:
    """
    LQI: LQR with integral augmentation on lateral error.

    Augmented state: x_a = [e_y, e_psi, v_y, r, z]
    where ż = e_y (integral of cross-track error).
    """

    def __init__(self, params: VehicleParams, dt: float = 0.05,
                 Q_diag: tuple = (1.0, 1.0, 0.1, 0.1, 0.5),
                 R_diag: tuple = (10.0,)):
        self.p = params
        self.dt = dt
        self.Q = np.diag(Q_diag)
        self.R = np.diag(R_diag)
        self.z = 0.0  # integral state
        self._gain_cache = {}

    def _get_gain(self, Ux: float) -> np.ndarray:
        speed_key = round(Ux, 1)
        if speed_key not in self._gain_cache:
            A_c, B_c = linearized_lateral_matrices(self.p, Ux)
            n = A_c.shape[0]
            # Augment with integral state
            A_a = np.zeros((n + 1, n + 1))
            A_a[:n, :n] = A_c
            A_a[n, 0] = 1.0  # ż = e_y
            B_a = np.zeros((n + 1, 1))
            B_a[:n, :] = B_c
            # Discretize
            A_d = np.eye(n + 1) + A_a * self.dt
            B_d = B_a * self.dt
            _, K = solve_dare(A_d, B_d, self.Q, self.R)
            self._gain_cache[speed_key] = K
        return self._gain_cache[speed_key]

    def reset(self):
        self.z = 0.0

    def compute(self, e_y: float, e_psi: float, v_y: float, r: float,
                Ux: float, curvature: float = 0.0) -> float:
        """Compute steering with integral action."""
        # Update integral (with simple anti-windup)
        self.z += e_y * self.dt
        self.z = np.clip(self.z, -5.0, 5.0)

        K = self._get_gain(Ux)
        x_a = np.array([e_y, e_psi, v_y, r, self.z])
        delta_fb = -float((K @ x_a).item())
        delta_ff = self.p.L * curvature

        delta = delta_fb + delta_ff
        return np.clip(delta, -self.p.max_steer, self.p.max_steer)


if __name__ == "__main__":
    p = VehicleParams()

    # Show gain scheduling effect
    lqr = LQRLateralController(p)
    for speed in [5, 10, 20, 30]:
        K = lqr._get_gain(speed)
        print(f"LQR gain at Ux={speed:2d} m/s: K = [{K[0,0]:7.3f} {K[0,1]:7.3f}"
              f" {K[0,2]:7.3f} {K[0,3]:7.3f}]")

    # Quick test
    delta = lqr.compute(e_y=0.5, e_psi=0.02, v_y=0.0, r=0.0,
                        Ux=15.0, curvature=0.01)
    print(f"\nLQR test: e_y=0.5m, Ux=15 m/s → δ = {np.rad2deg(delta):.2f}°")
