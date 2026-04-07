#!/usr/bin/env python3
"""
Autonomous Vehicle Control Methods — Unified Comparison
========================================================
Runs Pure Pursuit, Stanley, PID, LQR, and MPC on the same reference path
using the kinematic bicycle model, then plots the results.

Usage:
    python main_simulation.py

Outputs: comparison_results.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from vehicle_models import (
    VehicleParams, kinematic_bicycle,
    generate_lane_change, find_nearest_index, normalize_angle
)
from geometric_controllers import PurePursuit, Stanley
from pid_controller import PID
from lqr_controller import LQRLateralController
from mpc_controller import KinematicMPC


def simulate_controller(name, controller_fn, cx, cy, cyaw, ck,
                        p, dt, v_ref, max_steps=2000):
    """
    Generic simulation loop.
    controller_fn(state, idx) -> delta
    Returns dict with trajectory and errors.
    """
    state = np.array([cx[0], cy[0], cyaw[0], v_ref])
    trajectory = [state.copy()]
    deltas = []
    errors_y = []

    for step in range(max_steps):
        idx = find_nearest_index(cx, cy, state[0], state[1])
        if idx >= len(cx) - 5:
            break

        delta = controller_fn(state, idx)
        deltas.append(delta)

        # Cross-track error
        dx = state[0] - cx[idx]
        dy = state[1] - cy[idx]
        e_y = -np.sin(cyaw[idx]) * dx + np.cos(cyaw[idx]) * dy
        errors_y.append(e_y)

        # Simple speed controller
        a = 0.5 * (v_ref - state[3])
        state = kinematic_bicycle(state, delta, a, p, dt)
        trajectory.append(state.copy())

    return {
        "name": name,
        "traj": np.array(trajectory),
        "deltas": np.array(deltas),
        "errors_y": np.array(errors_y),
    }


def main():
    # ── Setup ──
    p = VehicleParams()
    dt = 0.05
    v_ref = 10.0

    # Reference: double lane change
    cx, cy, cyaw, ck = generate_lane_change(length=120, offset=3.5, ds=0.3)

    results = []

    # ── 1. Pure Pursuit ──
    pp = PurePursuit(cx, cy, cyaw, p, k_dd=0.9, l_d_min=5.0)
    def pp_fn(state, idx):
        return pp.compute(state[0], state[1], state[2], state[3])[0]
    results.append(simulate_controller("Pure Pursuit", pp_fn, cx, cy, cyaw, ck, p, dt, v_ref))

    # ── 2. Stanley ──
    st = Stanley(cx, cy, cyaw, p, k=1.0, k_s=0.5)
    def st_fn(state, idx):
        return st.compute(state[0], state[1], state[2], state[3])[0]
    results.append(simulate_controller("Stanley", st_fn, cx, cy, cyaw, ck, p, dt, v_ref))

    # ── 3. PID (lateral) ──
    pid = PID(Kp=0.8, Ki=0.01, Kd=0.3, dt=dt,
              u_min=-p.max_steer, u_max=p.max_steer, tau_d=0.1)
    def pid_fn(state, idx):
        dx = state[0] - cx[idx]
        dy = state[1] - cy[idx]
        # signed cross-track error (same convention as Stanley)
        e_y = np.sin(cyaw[idx]) * dx - np.cos(cyaw[idx]) * dy
        e_psi = normalize_angle(cyaw[idx] - state[2])
        error = e_y + 2.0 * e_psi
        ff = p.L * ck[idx]
        return pid.compute(error) + ff
    results.append(simulate_controller("PID", pid_fn, cx, cy, cyaw, ck, p, dt, v_ref))

    # ── 4. LQR ──
    lqr = LQRLateralController(p, dt=dt,
                                Q_diag=(3.0, 2.0, 0.1, 0.1),
                                R_diag=(15.0,))
    def lqr_fn(state, idx):
        dx = state[0] - cx[idx]
        dy = state[1] - cy[idx]
        e_y = -np.sin(cyaw[idx]) * dx + np.cos(cyaw[idx]) * dy
        e_psi = normalize_angle(state[2] - cyaw[idx])
        return lqr.compute(e_y, e_psi, 0.0, 0.0, state[3], ck[idx])
    results.append(simulate_controller("LQR", lqr_fn, cx, cy, cyaw, ck, p, dt, v_ref))

    # ── 5. MPC ──
    mpc = KinematicMPC(p, dt=0.1, N=8,
                       Q=np.diag([3.0, 3.0, 1.0, 0.1]),
                       R=np.diag([0.05, 0.1]),
                       S=np.diag([15.0, 1.0]))
    def mpc_fn(state, idx):
        ref = []
        for k in range(mpc.N + 1):
            ri = min(idx + k * 3, len(cx) - 1)
            ref.append([cx[ri], cy[ri], cyaw[ri], v_ref])
        delta, _, _ = mpc.compute(state, np.array(ref))
        return delta
    results.append(simulate_controller("MPC", mpc_fn, cx, cy, cyaw, ck, p, dt, v_ref))

    # ── Plot ──
    colors = ["#00E5A0", "#00B8D4", "#FFB74D", "#7C4DFF", "#FF6B6B"]
    fig = plt.figure(figsize=(16, 10), facecolor="#0F1B2D")

    gs = GridSpec(3, 2, hspace=0.35, wspace=0.3,
                  left=0.07, right=0.97, top=0.93, bottom=0.06)

    def style_ax(ax, title, xlabel="", ylabel=""):
        ax.set_facecolor("#1A2744")
        ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#C8D6E5", fontsize=10)
        ax.set_ylabel(ylabel, color="#C8D6E5", fontsize=10)
        ax.tick_params(colors="#7F8FA6", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#2A3F5F")
        ax.grid(True, alpha=0.15, color="#C8D6E5")

    # 1. Path tracking (XY)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(cx, cy, "--", color="#4A5E78", linewidth=2, label="Reference", zorder=1)
    for i, r in enumerate(results):
        ax1.plot(r["traj"][:, 0], r["traj"][:, 1], color=colors[i],
                 linewidth=1.5, label=r["name"], alpha=0.9, zorder=2+i)
    style_ax(ax1, "Path Tracking — Double Lane Change", "X [m]", "Y [m]")
    ax1.legend(loc="upper left", fontsize=9, facecolor="#1E3150",
               edgecolor="#2A3F5F", labelcolor="white")
    ax1.set_aspect("auto")
    ax1.set_ylim([-6, 8])

    # 2. Cross-track error
    ax2 = fig.add_subplot(gs[1, 0])
    for i, r in enumerate(results):
        t = np.arange(len(r["errors_y"])) * dt
        ax2.plot(t, r["errors_y"], color=colors[i], linewidth=1.2,
                 label=r["name"], alpha=0.85)
    style_ax(ax2, "Cross-Track Error", "Time [s]", "e_y [m]")
    ax2.axhline(0, color="#4A5E78", linewidth=0.5)
    ax2.legend(fontsize=8, facecolor="#1E3150", edgecolor="#2A3F5F", labelcolor="white")

    # 3. Steering angle
    ax3 = fig.add_subplot(gs[1, 1])
    for i, r in enumerate(results):
        t = np.arange(len(r["deltas"])) * dt
        ax3.plot(t, np.rad2deg(r["deltas"]), color=colors[i], linewidth=1.0,
                 label=r["name"], alpha=0.8)
    style_ax(ax3, "Steering Angle", "Time [s]", "δ [°]")
    ax3.legend(fontsize=8, facecolor="#1E3150", edgecolor="#2A3F5F", labelcolor="white")

    # 4. Error statistics
    ax4 = fig.add_subplot(gs[2, 0])
    names = [r["name"] for r in results]
    rms = [np.sqrt(np.mean(r["errors_y"]**2)) for r in results]
    bars = ax4.bar(names, rms, color=colors[:len(results)], width=0.6, alpha=0.85)
    for bar, val in zip(bars, rms):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", color="white", fontsize=9)
    style_ax(ax4, "RMS Cross-Track Error", "", "RMS e_y [m]")

    # 5. Steering smoothness (RMS rate)
    ax5 = fig.add_subplot(gs[2, 1])
    rates = [np.sqrt(np.mean(np.diff(r["deltas"])**2)) / dt for r in results]
    bars2 = ax5.bar(names, np.rad2deg(rates), color=colors[:len(results)],
                    width=0.6, alpha=0.85)
    for bar, val in zip(bars2, np.rad2deg(rates)):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{val:.2f}", ha="center", va="bottom", color="white", fontsize=9)
    style_ax(ax5, "Steering Rate (Smoothness)", "", "RMS dδ/dt [°/s]")

    fig.suptitle("Autonomous Vehicle Control Methods — Comparison",
                 color="#00E5A0", fontsize=16, fontweight="bold", y=0.98)

    plt.savefig("comparison_results.png", dpi=150, facecolor=fig.get_facecolor())
    print("\n✅ Saved: comparison_results.png")

    # Print summary table
    print("\n╔══════════════╦═══════════════╦════════════════╗")
    print("║ Controller   ║ RMS e_y [m]   ║ RMS dδ/dt [°/s]║")
    print("╠══════════════╬═══════════════╬════════════════╣")
    for r, rm, rt in zip(results, rms, np.rad2deg(rates)):
        print(f"║ {r['name']:<12s} ║ {rm:>11.4f}   ║ {rt:>12.2f}   ║")
    print("╚══════════════╩═══════════════╩════════════════╝")


if __name__ == "__main__":
    main()
