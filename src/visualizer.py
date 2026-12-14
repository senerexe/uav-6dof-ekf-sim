"""Avionics-themed high-DPI plots and 3D Quadrotor GIF animation generator."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from src.math_utils import quat_error_rotvec, quat_to_rotmat
from src.metrics import SimulationHistory

BG_FIG, BG_AX, GRID_COL, TXT_COL = "#0d1117", "#161b22", "#2d333b", "#e6edf3"
CYAN, AMBER, GREEN, RED, PURPLE, MUTED = "#39c5cf", "#f0b429", "#3fb950", "#f85149", "#bc8cff", "#8b949e"


def _apply_dark_theme() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_FIG, "axes.facecolor": BG_AX, "axes.edgecolor": GRID_COL,
        "axes.labelcolor": TXT_COL, "axes.titlecolor": TXT_COL, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": TXT_COL, "grid.color": GRID_COL,
        "grid.linestyle": "--", "grid.alpha": 0.5, "legend.facecolor": "#1f242c",
        "legend.edgecolor": GRID_COL, "font.size": 9.5,
    })


def _shade_outage(ax, outage, label: bool = False) -> None:
    if outage is not None:
        ax.axvspan(outage[0], outage[1], color=RED, alpha=0.14, label="GPS Outage (Denied)" if label else None)


def plot_trajectory_3d(hist: SimulationHistory, out_path: Path, scenario: str) -> None:
    _apply_dark_theme()
    fig = plt.figure(figsize=(10.5, 7.5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG_AX)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(GRID_COL)

    ax.plot(hist.true_pos[:, 0], hist.true_pos[:, 1], hist.true_pos[:, 2], color=CYAN, lw=2.2, label="Ground Truth (6-DOF)")
    ax.plot(hist.ekf_pos[:, 0], hist.ekf_pos[:, 1], hist.ekf_pos[:, 2], color=AMBER, lw=1.8, ls="--", label="15-State ESKF Estimate")
    if len(hist.gps_pos) > 0:
        ax.scatter(hist.gps_pos[:, 0], hist.gps_pos[:, 1], hist.gps_pos[:, 2], color=RED, s=14, alpha=0.45, label="Raw GPS (5 Hz)")
    ax.scatter(*hist.true_pos[0], color=GREEN, s=70, marker="^", label="Takeoff")
    ax.scatter(*hist.true_pos[-1], color=PURPLE, s=70, marker="s", label="End")

    ax.set_title(f"6-DOF UAV Trajectory & ESKF Fusion ({scenario.upper()})", fontsize=13, pad=14)
    ax.set_xlabel("East X (m)"); ax.set_ylabel("North Y (m)"); ax.set_zlabel("Altitude Z (m)")
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out_path, dpi=160, facecolor=BG_FIG); plt.close(fig)


def plot_position_velocity_errors(hist: SimulationHistory, out_path: Path) -> None:
    _apply_dark_theme()
    t = hist.t
    pos_err, vel_err = hist.ekf_pos - hist.true_pos, hist.ekf_vel - hist.true_vel
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 8.5), sharex=True, dpi=150)
    fig.suptitle("15-State ESKF Position & Velocity Estimation Errors (±3σ Bounds)", fontsize=13, y=0.98)

    labels = ["East (X)", "North (Y)", "Altitude (Z)"]
    for i in range(3):
        ax_p, ax_v = axes[i, 0], axes[i, 1]
        _shade_outage(ax_p, hist.gps_outage, label=(i == 0))
        ax_p.plot(t, pos_err[:, i], color=CYAN, lw=1.3, label="ESKF Error" if i == 0 else None)
        ax_p.plot(t, 3*hist.std_pos[:, i], color=AMBER, lw=1.0, ls="--", label="±3σ Bound" if i == 0 else None)
        ax_p.plot(t, -3*hist.std_pos[:, i], color=AMBER, lw=1.0, ls="--")
        ax_p.fill_between(t, -3*hist.std_pos[:, i], 3*hist.std_pos[:, i], color=AMBER, alpha=0.08)
        ax_p.set_ylabel(f"Pos {labels[i]} (m)"); ax_p.grid(True)

        _shade_outage(ax_v, hist.gps_outage)
        ax_v.plot(t, vel_err[:, i], color=GREEN, lw=1.3, label="ESKF Error" if i == 0 else None)
        ax_v.plot(t, 3*hist.std_vel[:, i], color=AMBER, lw=1.0, ls="--", label="±3σ Bound" if i == 0 else None)
        ax_v.plot(t, -3*hist.std_vel[:, i], color=AMBER, lw=1.0, ls="--")
        ax_v.fill_between(t, -3*hist.std_vel[:, i], 3*hist.std_vel[:, i], color=AMBER, alpha=0.08)
        ax_v.set_ylabel(f"Vel {labels[i]} (m/s)"); ax_v.grid(True)

    axes[0, 0].set_title("Position Error (ESKF - Truth)"); axes[0, 0].legend(loc="upper right", fontsize=8.5)
    axes[0, 1].set_title("Velocity Error (ESKF - Truth)"); axes[0, 1].legend(loc="upper right", fontsize=8.5)
    axes[2, 0].set_xlabel("Time (s)"); axes[2, 1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out_path, dpi=150, facecolor=BG_FIG); plt.close(fig)


def plot_attitude_and_errors(hist: SimulationHistory, out_path: Path) -> None:
    _apply_dark_theme()
    t = hist.t
    true_deg, ekf_deg = np.rad2deg(hist.true_euler), np.rad2deg(hist.ekf_euler)
    att_err_deg = np.rad2deg(np.array([quat_error_rotvec(hist.true_quat[i], hist.ekf_quat[i]) for i in range(len(t))]))
    std_deg = np.rad2deg(hist.std_att)

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 8.5), sharex=True, dpi=150)
    fig.suptitle("Attitude Tracking (Euler ZYX) & ESKF Attitude Error (±3σ Bounds)", fontsize=13, y=0.98)
    names = ["Roll (φ)", "Pitch (θ)", "Yaw (ψ)"]
    for i in range(3):
        ax_l, ax_r = axes[i, 0], axes[i, 1]
        _shade_outage(ax_l, hist.gps_outage, label=(i == 0))
        ax_l.plot(t, true_deg[:, i], color=CYAN, lw=1.5, label="Ground Truth" if i == 0 else None)
        ax_l.plot(t, ekf_deg[:, i], color=AMBER, lw=1.2, ls="--", label="ESKF Estimate" if i == 0 else None)
        ax_l.set_ylabel(f"{names[i]} (deg)"); ax_l.grid(True)

        _shade_outage(ax_r, hist.gps_outage)
        ax_r.plot(t, att_err_deg[:, i], color=PURPLE, lw=1.2, label="Attitude Error" if i == 0 else None)
        ax_r.plot(t, 3*std_deg[:, i], color=AMBER, lw=1.0, ls="--", label="±3σ Bound" if i == 0 else None)
        ax_r.plot(t, -3*std_deg[:, i], color=AMBER, lw=1.0, ls="--")
        ax_r.fill_between(t, -3*std_deg[:, i], 3*std_deg[:, i], color=AMBER, alpha=0.08)
        ax_r.set_ylabel(f"Err {names[i]} (deg)"); ax_r.grid(True)

    axes[0, 0].set_title("Attitude Angles"); axes[0, 0].legend(loc="upper right", fontsize=8.5)
    axes[0, 1].set_title("Attitude Estimation Error"); axes[0, 1].legend(loc="upper right", fontsize=8.5)
    axes[2, 0].set_xlabel("Time (s)"); axes[2, 1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out_path, dpi=150, facecolor=BG_FIG); plt.close(fig)


def plot_bias_convergence(hist: SimulationHistory, out_path: Path) -> None:
    _apply_dark_theme()
    t = hist.t
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 8.2), sharex=True, dpi=150)
    fig.suptitle("Online IMU Bias Estimation Convergence (Accel & Gyro Biases)", fontsize=13, y=0.98)
    for i, axis_name in enumerate(["X", "Y", "Z"]):
        ax_a, ax_g = axes[i, 0], axes[i, 1]
        _shade_outage(ax_a, hist.gps_outage, label=(i == 0))
        ax_a.plot(t, hist.true_ba[:, i], color=CYAN, lw=1.6, label="True Hidden Bias" if i == 0 else None)
        ax_a.plot(t, hist.ekf_ba[:, i], color=AMBER, lw=1.4, label="ESKF Estimated Bias" if i == 0 else None)
        ax_a.fill_between(t, hist.ekf_ba[:, i] - 2*hist.std_ba[:, i], hist.ekf_ba[:, i] + 2*hist.std_ba[:, i], color=AMBER, alpha=0.14)
        ax_a.set_ylabel(f"b_a{axis_name} (m/s²)"); ax_a.grid(True)

        _shade_outage(ax_g, hist.gps_outage)
        tb, eb, sb = np.rad2deg(hist.true_bg[:, i]), np.rad2deg(hist.ekf_bg[:, i]), np.rad2deg(hist.std_bg[:, i])
        ax_g.plot(t, tb, color=CYAN, lw=1.6, label="True Hidden Bias" if i == 0 else None)
        ax_g.plot(t, eb, color=GREEN, lw=1.4, label="ESKF Estimated Bias" if i == 0 else None)
        ax_g.fill_between(t, eb - 2*sb, eb + 2*sb, color=GREEN, alpha=0.14)
        ax_g.set_ylabel(f"b_g{axis_name} (deg/s)"); ax_g.grid(True)

    axes[0, 0].set_title("Accelerometer Bias Convergence"); axes[0, 0].legend(loc="upper right", fontsize=8.5)
    axes[0, 1].set_title("Gyroscope Bias Convergence"); axes[0, 1].legend(loc="upper right", fontsize=8.5)
    axes[2, 0].set_xlabel("Time (s)"); axes[2, 1].set_xlabel("Time (s)")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out_path, dpi=150, facecolor=BG_FIG); plt.close(fig)


def plot_dead_reckoning_comparison(hist: SimulationHistory, out_path: Path) -> None:
    _apply_dark_theme()
    t = hist.t
    ekf_err = np.linalg.norm(hist.ekf_pos - hist.true_pos, axis=1)
    dr_err = np.linalg.norm(hist.dr_pos - hist.true_pos, axis=1)
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    _shade_outage(ax, hist.gps_outage, label=True)
    ax.semilogy(t, np.maximum(dr_err, 1e-3), color=RED, lw=2.0, label="Raw IMU Dead-Reckoning (Unfused)")
    ax.semilogy(t, np.maximum(ekf_err, 1e-3), color=CYAN, lw=2.0, label="15-State ESKF (IMU + Baro + Mag + GPS)")
    ax.set_title("3D Position Error Comparison (Log Scale): Raw IMU vs. 15-State ESKF", fontsize=12.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("3D Position Error (m, log scale)")
    ax.grid(True, which="both", alpha=0.4); ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out_path, dpi=150, facecolor=BG_FIG); plt.close(fig)


def generate_flight_gif(hist: SimulationHistory, out_path: Path, scenario: str, fps: int = 18, n_frames: int = 120) -> None:
    _apply_dark_theme()
    indices = np.linspace(0, len(hist.t) - 1, n_frames, dtype=int)
    fig = plt.figure(figsize=(8.4, 6.6), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG_AX)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False; axis.pane.set_edgecolor(GRID_COL)

    all_pts = np.vstack([hist.true_pos, hist.ekf_pos])
    pad = 2.5
    xlim = (float(all_pts[:, 0].min() - pad), float(all_pts[:, 0].max() + pad))
    ylim = (float(all_pts[:, 1].min() - pad), float(all_pts[:, 1].max() + pad))
    zlim = (0.0, float(all_pts[:, 2].max() + pad))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
    ax.set_xlabel("East X (m)"); ax.set_ylabel("North Y (m)"); ax.set_zlabel("Alt Z (m)")

    ax.plot(hist.true_pos[:, 0], hist.true_pos[:, 1], hist.true_pos[:, 2], color=MUTED, lw=0.9, alpha=0.35, ls=":")
    true_line, = ax.plot([], [], [], color=CYAN, lw=2.0, label="Ground Truth")
    ekf_line, = ax.plot([], [], [], color=AMBER, lw=1.7, ls="--", label="ESKF Estimate")
    arm1_line, = ax.plot([], [], [], color="#ffffff", lw=3.0)
    arm2_line, = ax.plot([], [], [], color="#ffffff", lw=3.0)
    nose_line, = ax.plot([], [], [], color=RED, lw=2.6)
    status_txt = ax.text2D(0.03, 0.94, "", transform=ax.transAxes, color=TXT_COL, fontsize=9.5, family="monospace")
    ax.legend(loc="upper right", fontsize=8.5)

    arm_vis = 0.085 * max(xlim[1] - xlim[0], ylim[1] - ylim[0], 10.0)
    arm1_b = np.array([[-arm_vis, -arm_vis, 0.0], [arm_vis, arm_vis, 0.0]]).T
    arm2_b = np.array([[-arm_vis, arm_vis, 0.0], [arm_vis, -arm_vis, 0.0]]).T
    nose_b = np.array([[0.0, 0.0, 0.0], [1.4 * arm_vis, 0.0, 0.0]]).T

    def update(frame_num: int):
        idx = int(indices[frame_num])
        pos, R = hist.true_pos[idx], quat_to_rotmat(hist.true_quat[idx])
        true_line.set_data(hist.true_pos[:idx+1, 0], hist.true_pos[:idx+1, 1]); true_line.set_3d_properties(hist.true_pos[:idx+1, 2])
        ekf_line.set_data(hist.ekf_pos[:idx+1, 0], hist.ekf_pos[:idx+1, 1]); ekf_line.set_3d_properties(hist.ekf_pos[:idx+1, 2])
        a1, a2, ns = pos[:, None] + R @ arm1_b, pos[:, None] + R @ arm2_b, pos[:, None] + R @ nose_b
        arm1_line.set_data(a1[0], a1[1]); arm1_line.set_3d_properties(a1[2])
        arm2_line.set_data(a2[0], a2[1]); arm2_line.set_3d_properties(a2[2])
        nose_line.set_data(ns[0], ns[1]); nose_line.set_3d_properties(ns[2])
        t_now = hist.t[idx]
        err = float(np.linalg.norm(hist.ekf_pos[idx] - pos))
        gps_flag = "GPS: DENIED!" if (hist.gps_outage and hist.gps_outage[0] <= t_now <= hist.gps_outage[1]) else "GPS: LOCKED"
        status_txt.set_text(f"Scenario: {scenario.upper()} | t={t_now:5.1f}s | Alt={pos[2]:5.1f}m | ESKF Err={err:.2f}m | {gps_flag}")
        ax.view_init(elev=26, azim=-55 + 0.5 * frame_num)
        return true_line, ekf_line, arm1_line, arm2_line, nose_line, status_txt

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 // fps, blit=False)
    anim.save(str(out_path), writer=PillowWriter(fps=fps), savefig_kwargs={"facecolor": BG_FIG})
    plt.close(fig)