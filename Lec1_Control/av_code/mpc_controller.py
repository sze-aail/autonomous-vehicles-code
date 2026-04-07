"""
Model Predictive Controller for Lateral Path Tracking
=====================================================
Linearized MPC with the kinematic bicycle model.

Solves at each step:
  min  Σ (xᵀQ x + uᵀR u + ΔuᵀS Δu)
  s.t. x_{k+1} = A x_k + B u_k
       u_min ≤ u_k ≤ u_max
       Δu_min ≤ Δu_k ≤ Δu_max

Uses scipy.optimize.minimize (SLSQP) for simplicity.
For production, use OSQP, qpOASES, or CasADi.

References:
  - Rawlings, Mayne & Diehl, Model Predictive Control: Theory, Computation, and Design
"""

import numpy as np
from scipy.optimize import minimize
from vehicle_models import VehicleParams, normalize_angle


class KinematicMPC:
    """
    Kinematic bicycle MPC for lateral + longitudinal tracking.

    Prediction model: kinematic bicycle (nonlinear, but fast).
    Decision variables: [δ_0, δ_1, ..., δ_{N-1}, a_0, a_1, ..., a_{N-1}]
    """

    def __init__(self, params: VehicleParams, dt: float = 0.1,
                 N: int = 10,
                 Q: np.ndarray = None,
                 R: np.ndarray = None,
                 S: np.ndarray = None):
        """
        Args:
            N  — prediction horizon
            Q  — state cost diag [x_err, y_err, psi_err, v_err]
            R  — input cost diag [delta, accel]
            S  — input rate cost diag [d_delta, d_accel]
        """
        self.p = params
        self.dt = dt
        self.N = N
        self.Q = Q if Q is not None else np.diag([1.0, 1.0, 0.5, 0.1])
        self.R = R if R is not None else np.diag([0.1, 0.1])
        self.S = S if S is not None else np.diag([5.0, 1.0])
        self.prev_u = np.zeros(2)  # [delta_prev, a_prev]

    def _predict(self, state, delta, a):
        """Single-step kinematic bicycle prediction."""
        x, y, psi, v = state
        delta = np.clip(delta, -self.p.max_steer, self.p.max_steer)
        beta = np.arctan2(self.p.l_r * np.tan(delta), self.p.L)

        x_n   = x   + v * np.cos(psi + beta) * self.dt
        y_n   = y   + v * np.sin(psi + beta) * self.dt
        psi_n = psi + (v / self.p.L) * np.tan(delta) * np.cos(beta) * self.dt
        v_n   = np.clip(v + a * self.dt, 0.0, self.p.max_speed)

        return np.array([x_n, y_n, psi_n, v_n])

    def _cost(self, u_flat, state0, ref_traj):
        """
        Evaluate cost for a given control sequence.
        u_flat: [δ_0,...,δ_{N-1}, a_0,...,a_{N-1}]
        ref_traj: (N+1, 4) reference [x, y, psi, v]
        """
        N = self.N
        deltas = u_flat[:N]
        accels = u_flat[N:]

        cost = 0.0
        state = state0.copy()
        prev_u = self.prev_u.copy()

        for k in range(N):
            # State error
            ref = ref_traj[k]
            err = state - ref
            err[2] = normalize_angle(err[2])
            cost += err @ self.Q @ err

            # Input cost
            u_k = np.array([deltas[k], accels[k]])
            cost += u_k @ self.R @ u_k

            # Input rate cost
            du = u_k - prev_u
            cost += du @ self.S @ du

            # Predict next state
            state = self._predict(state, deltas[k], accels[k])
            prev_u = u_k

        # Terminal cost
        err = state - ref_traj[N]
        err[2] = normalize_angle(err[2])
        cost += err @ (self.Q * 2.0) @ err  # terminal weight = 2×Q

        return cost

    def compute(self, state: np.ndarray, ref_traj: np.ndarray) -> tuple:
        """
        Solve MPC and return first control action.

        Args:
            state     — current [x, y, psi, v]
            ref_traj  — (N+1, 4) reference trajectory

        Returns: (delta, accel, predicted_trajectory)
        """
        N = self.N

        # Initial guess: repeat previous inputs
        u0 = np.zeros(2 * N)
        u0[:N] = self.prev_u[0]
        u0[N:] = self.prev_u[1]

        # Bounds: steering and acceleration
        bounds = (
            [(-self.p.max_steer, self.p.max_steer)] * N +  # delta
            [(-3.0, 2.0)] * N                                # accel
        )

        # Solve
        result = minimize(
            self._cost, u0, args=(state, ref_traj),
            method="SLSQP", bounds=bounds,
            options={"maxiter": 50, "ftol": 1e-4}
        )

        deltas = result.x[:N]
        accels = result.x[N:]

        # Store for next iteration
        self.prev_u = np.array([deltas[0], accels[0]])

        # Predicted trajectory for visualization
        predicted = [state.copy()]
        s = state.copy()
        for k in range(N):
            s = self._predict(s, deltas[k], accels[k])
            predicted.append(s.copy())

        return deltas[0], accels[0], np.array(predicted)


class LinearMPC:
    """
    Linearized lateral MPC (QP formulation).

    Uses the linearized bicycle model at a given speed Ux.
    State: [e_y, e_psi]  (simplified 2-state)
    Input: δ (steering)

    This is a teaching-oriented QP solved via dense matrix construction.
    """

    def __init__(self, params: VehicleParams, dt: float = 0.05,
                 N: int = 15, q_ey: float = 5.0, q_epsi: float = 1.0,
                 r_delta: float = 10.0, r_ddelta: float = 50.0):
        self.p = params
        self.dt = dt
        self.N = N
        self.Q = np.diag([q_ey, q_epsi])
        self.R = np.array([[r_delta]])
        self.R_d = np.array([[r_ddelta]])
        self.prev_delta = 0.0

    def _get_model(self, Ux: float):
        """Simplified 2-state lateral model: ẋ = A x + B δ."""
        Ux = max(Ux, 1.0)
        A_c = np.array([
            [0, Ux],
            [0, -(self.p.C_f + self.p.C_r) / (self.p.m * Ux**2)
               * (self.p.l_f * self.p.C_f - self.p.l_r * self.p.C_r) / (self.p.m * Ux)],
        ])
        B_c = np.array([
            [0],
            [self.p.C_f / (self.p.m * Ux)],
        ])
        # Euler discretize
        A_d = np.eye(2) + A_c * self.dt
        B_d = B_c * self.dt
        return A_d, B_d

    def compute(self, e_y: float, e_psi: float, Ux: float,
                ref_curvature: np.ndarray = None) -> float:
        """
        Compute optimal steering.

        Args:
            e_y, e_psi — current errors
            Ux — forward speed
            ref_curvature — (N,) future curvature for feedforward

        Returns: steering angle δ
        """
        A, B = self._get_model(Ux)
        N = self.N
        nx, nu = 2, 1

        # Build prediction matrices: X = Phi @ x0 + Gamma @ U
        Phi = np.zeros((N * nx, nx))
        Gamma = np.zeros((N * nx, N * nu))
        Ak = np.eye(nx)
        for k in range(N):
            Ak = A @ Ak if k > 0 else A.copy()
            Phi[k*nx:(k+1)*nx, :] = Ak
            for j in range(k + 1):
                power = k - j
                Apow = np.linalg.matrix_power(A, power)
                Gamma[k*nx:(k+1)*nx, j*nu:(j+1)*nu] = Apow @ B

        # Build QP cost: (1/2) U' H U + f' U
        Q_bar = np.kron(np.eye(N), self.Q)
        R_bar = np.kron(np.eye(N), self.R)

        # Rate penalty
        D = np.zeros((N, N))
        D[0, 0] = 1.0
        for k in range(1, N):
            D[k, k] = 1.0
            D[k, k-1] = -1.0
        D_bar = np.kron(D, np.eye(nu))
        R_d_bar = np.kron(np.eye(N), self.R_d)

        H = Gamma.T @ Q_bar @ Gamma + R_bar + D_bar.T @ R_d_bar @ D_bar
        x0 = np.array([e_y, e_psi])
        f = (Phi @ x0).T @ Q_bar @ Gamma

        # Add rate penalty for first step (connection to previous)
        f[0] += -self.R_d[0, 0] * self.prev_delta

        # Solve unconstrained (for simplicity; add bounds via QP solver for production)
        try:
            U = np.linalg.solve(H, -f)
        except np.linalg.LinAlgError:
            U = np.zeros(N)

        delta = np.clip(U[0], -self.p.max_steer, self.p.max_steer)

        # Feedforward
        if ref_curvature is not None and len(ref_curvature) > 0:
            delta += self.p.L * ref_curvature[0]

        self.prev_delta = delta
        return float(delta)


if __name__ == "__main__":
    from vehicle_models import generate_sine_path, kinematic_bicycle, find_nearest_index

    p = VehicleParams()
    cx, cy, cyaw, ck = generate_sine_path(length=150, amplitude=4, period=50)
    dt = 0.1
    v_ref = 8.0

    # ── Kinematic MPC demo ──
    mpc = KinematicMPC(p, dt=dt, N=10,
                       Q=np.diag([2.0, 2.0, 0.5, 0.1]),
                       R=np.diag([0.05, 0.1]),
                       S=np.diag([10.0, 1.0]))

    state = np.array([cx[0], cy[0] + 0.5, cyaw[0], v_ref])
    traj = [state.copy()]

    for step in range(500):
        idx = find_nearest_index(cx, cy, state[0], state[1])
        # Build reference trajectory for horizon
        ref = []
        for k in range(mpc.N + 1):
            ri = min(idx + k * 2, len(cx) - 1)
            ref.append([cx[ri], cy[ri], cyaw[ri], v_ref])
        ref = np.array(ref)

        delta, accel, pred = mpc.compute(state, ref)
        state = kinematic_bicycle(
            state, delta, accel,
            VehicleParams(L=p.L, l_f=p.l_f, l_r=p.l_r, m=p.m,
                         I_z=p.I_z, C_f=p.C_f, C_r=p.C_r,
                         max_steer=p.max_steer, max_speed=p.max_speed),
            dt
        )
        traj.append(state.copy())

        if idx >= len(cx) - 20:
            break

    traj = np.array(traj)
    print(f"Kinematic MPC: {len(traj)} steps, "
          f"mean lateral error ≈ {np.mean(np.abs(traj[10:,1] - np.interp(traj[10:,0], cx, cy))):.3f} m")
