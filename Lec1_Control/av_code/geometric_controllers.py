"""
Geometric Path Tracking Controllers
====================================
Pure Pursuit and Stanley — the two canonical geometric trackers.

References:
  - Coulter, "Implementation of the Pure Pursuit Path Tracking Algorithm," CMU-RI-TR-92-01, 1992
  - Thrun et al., "Stanley: The Robot That Won the DARPA Grand Challenge," JFR, 2006
"""

import numpy as np
from vehicle_models import VehicleParams, find_nearest_index, normalize_angle


# ─── Pure Pursuit ─────────────────────────────────────────────────────────────

class PurePursuit:
    """
    Pure Pursuit path tracker.

    Steers toward a look-ahead point on the reference path.
    Steering law:  δ = arctan(2·L·sin(α) / l_d)

    Parameters:
      k_dd    — look-ahead gain (l_d = k_dd * v)
      l_d_min — minimum look-ahead distance [m]
    """

    def __init__(self, cx, cy, cyaw, params: VehicleParams,
                 k_dd: float = 1.0, l_d_min: float = 5.0):
        self.cx = np.array(cx)
        self.cy = np.array(cy)
        self.cyaw = np.array(cyaw)
        self.p = params
        self.k_dd = k_dd
        self.l_d_min = l_d_min
        self.prev_idx = 0

    def compute(self, x: float, y: float, psi: float, v: float) -> tuple:
        """
        Compute steering angle.
        Returns: (delta, target_index, look_ahead_distance)
        """
        # Look-ahead distance (speed-dependent)
        l_d = max(self.k_dd * abs(v), self.l_d_min)

        # Find nearest point first
        near_idx = find_nearest_index(self.cx, self.cy, x, y)
        near_idx = max(near_idx, self.prev_idx)

        # Search forward for look-ahead point
        target_idx = near_idx
        while target_idx < len(self.cx) - 1:
            dx = self.cx[target_idx] - x
            dy = self.cy[target_idx] - y
            dist = np.hypot(dx, dy)
            if dist >= l_d:
                break
            target_idx += 1

        self.prev_idx = target_idx

        # Angle to target in vehicle frame
        dx = self.cx[target_idx] - x
        dy = self.cy[target_idx] - y
        alpha = normalize_angle(np.arctan2(dy, dx) - psi)

        # Pure pursuit steering law
        delta = np.arctan2(2.0 * self.p.L * np.sin(alpha), l_d)
        delta = np.clip(delta, -self.p.max_steer, self.p.max_steer)

        return delta, target_idx, l_d


# ─── Stanley Controller ──────────────────────────────────────────────────────

class Stanley:
    """
    Stanley controller (front-axle referenced).

    Steering law:  δ = ψ_e + arctan(k · e_ct / (v + ε))

    Parameters:
      k     — cross-track gain
      k_s   — softening constant for low speed [m/s]
    """

    def __init__(self, cx, cy, cyaw, params: VehicleParams,
                 k: float = 0.5, k_s: float = 1.0):
        self.cx = np.array(cx)
        self.cy = np.array(cy)
        self.cyaw = np.array(cyaw)
        self.p = params
        self.k = k
        self.k_s = k_s

    def compute(self, x: float, y: float, psi: float, v: float) -> tuple:
        """
        Compute steering angle.
        Returns: (delta, nearest_index, cross_track_error)
        """
        # Front axle position
        fx = x + self.p.l_f * np.cos(psi)
        fy = y + self.p.l_f * np.sin(psi)

        # Find nearest path point to front axle
        idx = find_nearest_index(self.cx, self.cy, fx, fy)

        # Heading error
        psi_path = self.cyaw[idx]
        psi_e = normalize_angle(psi_path - psi)

        # Cross-track error (signed: positive = vehicle right of path)
        dx = fx - self.cx[idx]
        dy = fy - self.cy[idx]
        e_ct = np.sin(psi_path) * dx - np.cos(psi_path) * dy

        # Stanley law: steer toward path
        delta = psi_e + np.arctan2(self.k * e_ct, abs(v) + self.k_s)
        delta = np.clip(delta, -self.p.max_steer, self.p.max_steer)

        return delta, idx, e_ct


if __name__ == "__main__":
    from vehicle_models import generate_sine_path, kinematic_bicycle

    p = VehicleParams()
    cx, cy, cyaw, ck = generate_sine_path(length=120, amplitude=4, period=50)

    # ── Pure Pursuit demo ──
    pp = PurePursuit(cx, cy, cyaw, p, k_dd=0.8, l_d_min=4.0)
    state = np.array([cx[0], cy[0] + 1.0, cyaw[0], 8.0])
    dt = 0.05
    traj_pp = [state.copy()]

    for _ in range(2000):
        delta, _, _ = pp.compute(state[0], state[1], state[2], state[3])
        state = kinematic_bicycle(state, delta, 0.0, p, dt)
        traj_pp.append(state.copy())
        if find_nearest_index(cx, cy, state[0], state[1]) >= len(cx) - 5:
            break

    traj_pp = np.array(traj_pp)
    print(f"Pure Pursuit: {len(traj_pp)} steps")

    # ── Stanley demo ──
    st = Stanley(cx, cy, cyaw, p, k=2.5, k_s=1.0)
    state = np.array([cx[0], cy[0] + 1.0, cyaw[0], 8.0])
    traj_st = [state.copy()]

    for _ in range(2000):
        delta, _, _ = st.compute(state[0], state[1], state[2], state[3])
        state = kinematic_bicycle(state, delta, 0.0, p, dt)
        traj_st.append(state.copy())
        if find_nearest_index(cx, cy, state[0], state[1]) >= len(cx) - 5:
            break

    traj_st = np.array(traj_st)
    print(f"Stanley: {len(traj_st)} steps")
