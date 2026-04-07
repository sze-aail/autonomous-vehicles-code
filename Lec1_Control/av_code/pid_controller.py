"""
PID Controller for Autonomous Vehicles
=======================================
Longitudinal (speed) and lateral (steering) PID with anti-windup.
"""

import numpy as np


class PID:
    """
    Discrete PID controller with:
      - Integral anti-windup (clamping)
      - Derivative filtering (first-order)
      - Output saturation

    u(t) = Kp·e + Ki·∫e dt + Kd·de/dt
    """

    def __init__(self, Kp: float, Ki: float, Kd: float, dt: float,
                 u_min: float = -float("inf"), u_max: float = float("inf"),
                 tau_d: float = 0.0):
        """
        Args:
            Kp, Ki, Kd — PID gains
            dt         — sample time [s]
            u_min/max  — output saturation limits
            tau_d      — derivative filter time constant [s] (0 = no filter)
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.u_min = u_min
        self.u_max = u_max
        self.tau_d = tau_d

        # Internal state
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_derivative = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_derivative = 0.0

    def compute(self, error: float) -> float:
        """Compute PID output given current error."""
        # Proportional
        P = self.Kp * error

        # Integral with anti-windup
        self.integral += error * self.dt
        I = self.Ki * self.integral

        # Derivative with optional low-pass filter
        raw_d = (error - self.prev_error) / self.dt if self.dt > 0 else 0.0
        if self.tau_d > 0:
            alpha = self.dt / (self.tau_d + self.dt)
            filtered_d = alpha * raw_d + (1 - alpha) * self.prev_derivative
        else:
            filtered_d = raw_d
        D = self.Kd * filtered_d

        # Total output
        u = P + I + D
        u_sat = np.clip(u, self.u_min, self.u_max)

        # Anti-windup: clamp integral if output saturates
        if u != u_sat:
            self.integral -= error * self.dt  # undo last integration step

        # Store for next iteration
        self.prev_error = error
        self.prev_derivative = filtered_d

        return u_sat


class LongitudinalPID:
    """Speed controller: tracks a target velocity using throttle/brake."""

    def __init__(self, dt: float = 0.05):
        self.pid = PID(Kp=1.0, Ki=0.3, Kd=0.05, dt=dt,
                       u_min=-3.0, u_max=2.0, tau_d=0.1)

    def compute(self, v_current: float, v_target: float) -> float:
        """Returns acceleration command [m/s²]."""
        error = v_target - v_current
        return self.pid.compute(error)


class LateralPID:
    """
    Lateral PID: tracks cross-track error using steering.
    Typically used in combination with a feedforward curvature term.
    """

    def __init__(self, dt: float = 0.05, max_steer: float = np.deg2rad(35)):
        self.pid = PID(Kp=0.8, Ki=0.01, Kd=0.3, dt=dt,
                       u_min=-max_steer, u_max=max_steer, tau_d=0.05)

    def compute(self, cross_track_error: float,
                heading_error: float = 0.0,
                curvature_ff: float = 0.0) -> float:
        """
        Returns steering angle [rad].
        Feedforward from path curvature can be added.
        """
        # Use cross-track + heading as combined error
        combined_error = cross_track_error + 0.5 * heading_error
        fb = self.pid.compute(combined_error)
        return fb + curvature_ff


if __name__ == "__main__":
    # Speed tracking demo
    dt = 0.05
    lon_pid = LongitudinalPID(dt=dt)
    v = 0.0
    v_target = 10.0
    speeds = []

    for step in range(200):
        a = lon_pid.compute(v, v_target)
        v += a * dt
        v = max(v, 0.0)
        speeds.append(v)
        # Change target mid-run
        if step == 100:
            v_target = 5.0

    print(f"PID speed controller: final v={speeds[-1]:.2f} m/s (target={v_target})")
    print(f"  Rise time (0→10): ~{next(i for i,s in enumerate(speeds) if s > 9.5)*dt:.2f}s")
