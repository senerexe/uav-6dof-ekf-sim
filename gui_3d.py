"""Interactive Real-Time 3D UAV Flight Simulator & 15-State ESKF Avionics GUI."""

import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent
if not (_ROOT / "src").exists() and (_ROOT.parent / "src").exists():
    _ROOT = _ROOT.parent
sys.path.insert(0, str(_ROOT))

from src.controller import CascadedPIDController, TrajectoryGenerator
from src.dynamics import QuadrotorDynamics, QuadrotorParams, UAVState, WindModel
from src.ekf import ErrorStateKalmanFilter, IMUDeadReckoning
from src.math_utils import euler_to_quat, quat_to_euler, quat_to_rotmat
from src.sensors import SensorConfig, SensorSuite

BG_DARK, BG_PANEL, BG_CTRL, BORDER = "#0d1117", "#161b22", "#1f242c", "#30363d"
TXT, MUTED, CYAN, AMBER, GREEN, RED = "#e6edf3", "#8b949e", "#39c5cf", "#f0b429", "#3fb950", "#f85149"


class Avionics3DApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("6-DOF UAV Flight Simulator & 15-State ESKF — Live 3D Avionics HUD")
        self.root.geometry("1380x820")
        self.root.configure(bg=BG_DARK)

        self.dt = 0.005
        self.running = True
        self.gps_denied = False
        self.wind_enabled = True
        self.scenario_var = tk.StringVar(value="helix")
        self.speed_var = tk.DoubleVar(value=1.0)
        self.trail_len = 600

        self._init_simulation()
        self._build_ui()
        self._build_plots()
        self._schedule_tick()

    def _init_simulation(self) -> None:
        self.params = QuadrotorParams()
        self.wind = WindModel(enable=self.wind_enabled)
        self.dynamics = QuadrotorDynamics(self.params, self.wind)
        self.controller = CascadedPIDController(self.params)
        self.trajectory = TrajectoryGenerator(self.scenario_var.get())
        self.sensor_cfg = SensorConfig(imu_rate_hz=1.0 / self.dt, gps_outage=None)
        self.sensors = SensorSuite(self.sensor_cfg, seed=42)

        sp0 = self.trajectory.sample(0.0)
        self.state = UAVState.hover_initial(self.params, pos=np.array([sp0.pos[0], sp0.pos[1], 1.0]))
        init_q_err = euler_to_quat(np.deg2rad(2.5), np.deg2rad(-2.0), np.deg2rad(4.0))
        self.ekf = ErrorStateKalmanFilter(self.sensor_cfg, init_pos=self.state.pos + np.array([0.4, -0.3, 0.2]), init_quat=init_q_err)
        self.dr = IMUDeadReckoning(self.state.pos.copy(), self.state.vel.copy(), self.state.quat.copy())

        self.step_idx, self.t = 0, 0.0
        self.hist_t, self.hist_true, self.hist_ekf, self.hist_gps = [], [], [], []
        self.hist_err, self.hist_3sig = [], []

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg=BG_PANEL, height=46, highlightthickness=1, highlightbackground=BORDER)
        top.pack(fill=tk.X, padx=8, pady=(8, 4))
        tk.Label(top, text="  6-DOF UAV SIMULATOR  |  15-STATE ESKF AVIONICS HUD",
                 bg=BG_PANEL, fg=CYAN, font=("Consolas", 12, "bold")).pack(side=tk.LEFT, pady=8)
        self.lbl_gps_badge = tk.Label(top, text="  GPS: LOCKED  ", bg="#1b4332", fg=GREEN,
                                      font=("Consolas", 10, "bold"), padx=10, pady=3)
        self.lbl_gps_badge.pack(side=tk.RIGHT, padx=12, pady=8)

        main_frame = tk.Frame(self.root, bg=BG_DARK)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        self.plot_frame = tk.Frame(main_frame, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER)
        self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        right_panel = tk.Frame(main_frame, bg=BG_DARK, width=360)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)
        self.hud_frame = tk.Frame(right_panel, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER)
        self.hud_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        telem_card = tk.Frame(right_panel, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER, padx=12, pady=10)
        telem_card.pack(fill=tk.X)
        tk.Label(telem_card, text="LIVE TELEMETRY & ESKF STATE", bg=BG_PANEL, fg=AMBER, font=("Consolas", 10, "bold")).pack(anchor="w", pady=(0, 6))
        self.lbl_telem = tk.Label(telem_card, text="", bg=BG_PANEL, fg=TXT, font=("Consolas", 9), justify=tk.LEFT, anchor="w")
        self.lbl_telem.pack(fill=tk.X)

        ctrl = tk.Frame(self.root, bg=BG_CTRL, height=56, highlightthickness=1, highlightbackground=BORDER)
        ctrl.pack(fill=tk.X, padx=8, pady=(4, 8))
        self.btn_play = tk.Button(ctrl, text="⏸ Pause", command=self._toggle_play, bg="#238636", fg="white",
                                  font=("Segoe UI", 9, "bold"), width=10, relief=tk.FLAT, cursor="hand2")
        self.btn_play.pack(side=tk.LEFT, padx=(10, 6), pady=10)
        tk.Button(ctrl, text="↺ Reset", command=self._reset_sim, bg="#30363d", fg=TXT,
                  font=("Segoe UI", 9, "bold"), width=9, relief=tk.FLAT, cursor="hand2").pack(side=tk.LEFT, padx=4, pady=10)

        tk.Label(ctrl, text="Scenario:", bg=BG_CTRL, fg=MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(14, 4))
        cb = ttk.Combobox(ctrl, textvariable=self.scenario_var, values=["helix", "figure8", "hover_gust"], width=12, state="readonly")
        cb.pack(side=tk.LEFT, padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._reset_sim())

        self.btn_gps = tk.Button(ctrl, text="📡 Cut GPS (Test Denial)", command=self._toggle_gps, bg="#da3633", fg="white",
                                 font=("Segoe UI", 9, "bold"), padx=10, relief=tk.FLAT, cursor="hand2")
        self.btn_gps.pack(side=tk.LEFT, padx=(16, 6), pady=10)
        self.btn_wind = tk.Button(ctrl, text="💨 Wind: ON", command=self._toggle_wind, bg="#1f6feb", fg="white",
                                  font=("Segoe UI", 9, "bold"), padx=10, relief=tk.FLAT, cursor="hand2")
        self.btn_wind.pack(side=tk.LEFT, padx=6, pady=10)

        tk.Label(ctrl, text="Speed:", bg=BG_CTRL, fg=MUTED, font=("Segoe UI", 9)).pack(side=tk.RIGHT, padx=(4, 10))
        tk.Scale(ctrl, variable=self.speed_var, from_=0.25, to=2.5, resolution=0.25, orient=tk.HORIZONTAL,
                 length=120, bg=BG_CTRL, fg=TXT, highlightthickness=0, troughcolor=BG_DARK).pack(side=tk.RIGHT, padx=4)

    def _build_plots(self) -> None:
        self.fig3d = Figure(figsize=(8.2, 6.8), dpi=100, facecolor=BG_PANEL)
        self.ax3d = self.fig3d.add_subplot(111, projection="3d", facecolor=BG_DARK)
        for axis in (self.ax3d.xaxis, self.ax3d.yaxis, self.ax3d.zaxis):
            axis.pane.fill = False; axis.pane.set_edgecolor(BORDER)
        self.ax3d.tick_params(colors=MUTED, labelsize=8)
        self.ax3d.set_xlabel("East X (m)", color=TXT, fontsize=9)
        self.ax3d.set_ylabel("North Y (m)", color=TXT, fontsize=9)
        self.ax3d.set_zlabel("Altitude Z (m)", color=TXT, fontsize=9)
        self.ax3d.set_title("Interactive 3D Flight View (Drag with mouse to rotate)", color=TXT, fontsize=10.5, pad=8)
        self.ax3d.set_xlim(-12, 12); self.ax3d.set_ylim(-12, 12); self.ax3d.set_zlim(0, 22)
        self.ax3d.view_init(elev=25, azim=-50)

        self.line_true, = self.ax3d.plot([], [], [], color=CYAN, lw=2.0, label="Ground Truth")
        self.line_ekf, = self.ax3d.plot([], [], [], color=AMBER, lw=1.7, ls="--", label="15-State ESKF")
        self.scat_gps, = self.ax3d.plot([], [], [], color=RED, ls="", marker="o", markersize=3.2, alpha=0.55, label="Raw GPS")
        self.arm1_line, = self.ax3d.plot([], [], [], color="#ffffff", lw=3.2)
        self.arm2_line, = self.ax3d.plot([], [], [], color="#ffffff", lw=3.2)
        self.nose_line, = self.ax3d.plot([], [], [], color=RED, lw=3.0)
        self.rotor_lines = [self.ax3d.plot([], [], [], color=CYAN, lw=1.4)[0] for _ in range(4)]
        self.ax3d.legend(loc="upper left", facecolor=BG_CTRL, edgecolor=BORDER, labelcolor=TXT, fontsize=8.5)
        self.fig3d.tight_layout()
        self.canvas3d = FigureCanvasTkAgg(self.fig3d, master=self.plot_frame)
        self.canvas3d.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        s = 1.15
        self.arm1_b = np.array([[-s, -s, 0.0], [s, s, 0.0]]).T
        self.arm2_b = np.array([[-s, s, 0.0], [s, -s, 0.0]]).T
        self.nose_b = np.array([[0.0, 0.0, 0.0], [1.6 * s, 0.0, 0.0]]).T
        ang = np.linspace(0, 2 * np.pi, 18)
        circle = np.vstack([0.42 * s * np.cos(ang), 0.42 * s * np.sin(ang), np.zeros_like(ang)])
        self.rotors_b = [np.array(c)[:, None] + circle for c in ([s, s, 0], [s, -s, 0], [-s, -s, 0], [-s, s, 0])]

        self.fig_hud = Figure(figsize=(3.5, 4.9), dpi=100, facecolor=BG_PANEL)
        self.ax_pfd = self.fig_hud.add_subplot(211, facecolor="#1d4e89")
        self.ax_err = self.fig_hud.add_subplot(212, facecolor=BG_DARK)

        self.ax_pfd.set_xlim(-1, 1); self.ax_pfd.set_ylim(-1, 1); self.ax_pfd.set_aspect("equal")
        self.ax_pfd.set_xticks([]); self.ax_pfd.set_yticks([])
        self.ax_pfd.set_title("Artificial Horizon (PFD)", color=TXT, fontsize=9.5, pad=4)
        self.sky_poly = Polygon([[-3, 0], [3, 0], [3, 3], [-3, 3]], closed=True, facecolor="#1f6feb", edgecolor="none")
        self.gnd_poly = Polygon([[-3, 0], [3, 0], [3, -3], [-3, -3]], closed=True, facecolor="#7c4d2b", edgecolor="none")
        self.ax_pfd.add_patch(self.sky_poly); self.ax_pfd.add_patch(self.gnd_poly)
        self.horizon_line, = self.ax_pfd.plot([-2, 2], [0, 0], color="white", lw=1.6)
        self.ax_pfd.plot([-0.35, -0.1, 0, 0.1, 0.35], [0, 0, -0.07, 0, 0], color=AMBER, lw=2.4)
        self.pfd_txt = self.ax_pfd.text(0, 0.82, "", color="white", ha="center", fontsize=8.5, family="monospace", fontweight="bold")

        self.ax_err.set_title("Live 3D Position Error (ESKF)", color=TXT, fontsize=9.5, pad=4)
        self.ax_err.set_xlabel("Time (s)", color=MUTED, fontsize=8); self.ax_err.set_ylabel("Error (m)", color=MUTED, fontsize=8)
        self.ax_err.tick_params(colors=MUTED, labelsize=7.5); self.ax_err.grid(True, color=BORDER, ls="--", alpha=0.5)
        self.line_err, = self.ax_err.plot([], [], color=CYAN, lw=1.6, label="ESKF 3D Err")
        self.line_3sig, = self.ax_err.plot([], [], color=AMBER, lw=1.2, ls="--", label="3σ Bound")
        self.ax_err.legend(loc="upper left", facecolor=BG_CTRL, edgecolor=BORDER, labelcolor=TXT, fontsize=7.5)
        self.fig_hud.tight_layout(pad=1.2)
        self.canvas_hud = FigureCanvasTkAgg(self.fig_hud, master=self.hud_frame)
        self.canvas_hud.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.btn_play.config(text="⏸ Pause" if self.running else "▶ Resume", bg="#238636" if self.running else "#9e6a03")

    def _toggle_gps(self) -> None:
        self.gps_denied = not self.gps_denied
        if self.gps_denied:
            self.btn_gps.config(text="📡 Restore GPS", bg="#238636")
            self.lbl_gps_badge.config(text="  GPS: DENIED! (IMU+BARO)  ", bg="#5a1d1d", fg=RED)
        else:
            self.btn_gps.config(text="📡 Cut GPS (Test Denial)", bg="#da3633")
            self.lbl_gps_badge.config(text="  GPS: LOCKED  ", bg="#1b4332", fg=GREEN)

    def _toggle_wind(self) -> None:
        self.wind_enabled = not self.wind_enabled
        self.wind.enable = self.wind_enabled
        self.btn_wind.config(text=f"💨 Wind: {'ON' if self.wind_enabled else 'OFF'}", bg="#1f6feb" if self.wind_enabled else "#30363d")

    def _reset_sim(self) -> None:
        self._init_simulation()
        for line in (self.line_true, self.line_ekf, self.scat_gps):
            line.set_data([], []); line.set_3d_properties([])
        self.ax3d.set_zlim(0, 22)

    def _step_physics(self, n_substeps: int) -> None:
        for _ in range(n_substeps):
            sp = self.trajectory.sample(self.t)
            thrust, torques = self.controller.compute(self.state, sp, self.dt)
            self.state = self.dynamics.step(self.state, thrust, torques, self.t, self.dt)
            meas = self.sensors.sample(self.state, self.step_idx, self.t, self.dt)
            self.ekf.predict(meas.accel, meas.gyro, self.dt)
            if meas.baro_alt is not None: self.ekf.update_barometer(meas.baro_alt)
            if meas.mag_body is not None: self.ekf.update_magnetometer(meas.mag_body)
            if (not self.gps_denied) and meas.gps_pos is not None and meas.gps_vel is not None:
                self.ekf.update_gps(meas.gps_pos, meas.gps_vel)
                self.hist_gps.append(meas.gps_pos.copy())
                if len(self.hist_gps) > 120: self.hist_gps.pop(0)
            self.dr.step(meas.accel, meas.gyro, self.dt)
            self.step_idx += 1; self.t += self.dt

        est = self.ekf.get_estimate()
        self.hist_t.append(self.t); self.hist_true.append(self.state.pos.copy()); self.hist_ekf.append(est.pos.copy())
        self.hist_err.append(float(np.linalg.norm(est.pos - self.state.pos)))
        self.hist_3sig.append(float(3.0 * np.linalg.norm(est.std_pos)))
        if len(self.hist_t) > self.trail_len:
            for buf in (self.hist_t, self.hist_true, self.hist_ekf, self.hist_err, self.hist_3sig): buf.pop(0)

    def _update_visuals(self) -> None:
        if not self.hist_true: return
        pts_t, pts_e = np.array(self.hist_true), np.array(self.hist_ekf)
        pos, R = self.state.pos, quat_to_rotmat(self.state.quat)
        if pos[2] > self.ax3d.get_zlim()[1] - 3.0: self.ax3d.set_zlim(0, pos[2] + 6.0)

        self.line_true.set_data(pts_t[:, 0], pts_t[:, 1]); self.line_true.set_3d_properties(pts_t[:, 2])
        self.line_ekf.set_data(pts_e[:, 0], pts_e[:, 1]); self.line_ekf.set_3d_properties(pts_e[:, 2])
        if self.hist_gps:
            g = np.array(self.hist_gps)
            self.scat_gps.set_data(g[:, 0], g[:, 1]); self.scat_gps.set_3d_properties(g[:, 2])

        for line, geom in ((self.arm1_line, self.arm1_b), (self.arm2_line, self.arm2_b), (self.nose_line, self.nose_b)):
            w = pos[:, None] + R @ geom
            line.set_data(w[0], w[1]); line.set_3d_properties(w[2])
        for line, r_b in zip(self.rotor_lines, self.rotors_b):
            rw = pos[:, None] + R @ r_b
            line.set_data(rw[0], rw[1]); line.set_3d_properties(rw[2])

        est = self.ekf.get_estimate()
        roll, pitch, yaw = quat_to_euler(est.quat)
        p_shift = np.clip(pitch / np.deg2rad(35.0), -0.85, 0.85)
        c, s = np.cos(-roll), np.sin(-roll)
        R2 = np.array([[c, -s], [s, c]])
        xf = lambda pts: (R2 @ (pts + np.array([0.0, -p_shift])).T).T
        self.sky_poly.set_xy(xf(np.array([[-3, 0], [3, 0], [3, 3], [-3, 3]])))
        self.gnd_poly.set_xy(xf(np.array([[-3, 0], [3, 0], [3, -3], [-3, -3]])))
        hl = xf(np.array([[-2.5, 0], [2.5, 0]]))
        self.horizon_line.set_data(hl[:, 0], hl[:, 1])
        self.pfd_txt.set_text(f"R:{np.rad2deg(roll):+5.1f}°  P:{np.rad2deg(pitch):+5.1f}°  Y:{np.rad2deg(yaw):+6.1f}°")

        self.line_err.set_data(self.hist_t, self.hist_err)
        self.line_3sig.set_data(self.hist_t, self.hist_3sig)
        t_max = max(10.0, self.hist_t[-1])
        self.ax_err.set_xlim(max(0.0, t_max - 25.0), t_max)
        self.ax_err.set_ylim(0.0, max(2.0, max(self.hist_3sig[-100:]) * 1.15))

        bg = np.rad2deg(est.gyro_bias)
        self.lbl_telem.config(text=(
            f"Time       : {self.t:6.1f} s    Speed : {np.linalg.norm(est.vel):5.2f} m/s\n"
            f"Pos (ENU)  : X={est.pos[0]:+6.2f}  Y={est.pos[1]:+6.2f}  Z={est.pos[2]:5.2f} m\n"
            f"ESKF Error : {self.hist_err[-1]:5.3f} m   (Raw IMU Drift: {np.linalg.norm(self.dr.p - self.state.pos):6.1f} m)\n"
            f"Accel Bias : [{est.accel_bias[0]:+.2f}, {est.accel_bias[1]:+.2f}, {est.accel_bias[2]:+.2f}] m/s²\n"
            f"Gyro Bias  : [{bg[0]:+.2f}, {bg[1]:+.2f}, {bg[2]:+.2f}] °/s"
        ))
        self.canvas3d.draw_idle(); self.canvas_hud.draw_idle()

    def _schedule_tick(self) -> None:
        if self.running:
            self._step_physics(max(1, int(round(8 * self.speed_var.get()))))
            self._update_visuals()
        self.root.after(40, self._schedule_tick)


if __name__ == "__main__":
    root = tk.Tk()
    Avionics3DApp(root)
    root.mainloop()