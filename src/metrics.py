"""Simulation history container, GNC performance metrics, and CSV flight log exporter."""

from dataclasses import dataclass
import csv
from pathlib import Path
import numpy as np
from src.math_utils import quat_error_rotvec


@dataclass
class SimulationHistory:
    t: np.ndarray
    true_pos: np.ndarray
    true_vel: np.ndarray
    true_quat: np.ndarray
    true_euler: np.ndarray
    true_ba: np.ndarray
    true_bg: np.ndarray
    ref_pos: np.ndarray
    ekf_pos: np.ndarray
    ekf_vel: np.ndarray
    ekf_quat: np.ndarray
    ekf_euler: np.ndarray
    ekf_ba: np.ndarray
    ekf_bg: np.ndarray
    std_pos: np.ndarray
    std_vel: np.ndarray
    std_att: np.ndarray
    std_ba: np.ndarray
    std_bg: np.ndarray
    dr_pos: np.ndarray
    dr_euler: np.ndarray
    gps_t: np.ndarray
    gps_pos: np.ndarray
    baro_t: np.ndarray
    baro_alt: np.ndarray
    gps_outage: tuple[float, float] | None


def compute_metrics(hist: SimulationHistory) -> dict[str, float]:
    pos_err = hist.ekf_pos - hist.true_pos
    vel_err = hist.ekf_vel - hist.true_vel
    att_err = np.array([quat_error_rotvec(hist.true_quat[i], hist.ekf_quat[i]) for i in range(len(hist.t))])
    att_err_deg = np.rad2deg(att_err)
    dr_pos_err = hist.dr_pos - hist.true_pos

    if len(hist.gps_t) > 0:
        idx = np.clip(np.searchsorted(hist.t, hist.gps_t), 0, len(hist.t) - 1)
        gps_rmse_3d = float(np.sqrt(np.mean(np.sum((hist.gps_pos - hist.true_pos[idx]) ** 2, axis=1))))
    else:
        gps_rmse_3d = float("nan")

    tail = int(0.8 * len(hist.t))
    metrics = {
        "ekf_pos_rmse_3d_m": float(np.sqrt(np.mean(np.sum(pos_err**2, axis=1)))),
        "ekf_pos_rmse_x_m": float(np.sqrt(np.mean(pos_err[:, 0] ** 2))),
        "ekf_pos_rmse_y_m": float(np.sqrt(np.mean(pos_err[:, 1] ** 2))),
        "ekf_pos_rmse_z_m": float(np.sqrt(np.mean(pos_err[:, 2] ** 2))),
        "ekf_vel_rmse_3d_ms": float(np.sqrt(np.mean(np.sum(vel_err**2, axis=1)))),
        "ekf_att_rmse_roll_deg": float(np.sqrt(np.mean(att_err_deg[:, 0] ** 2))),
        "ekf_att_rmse_pitch_deg": float(np.sqrt(np.mean(att_err_deg[:, 1] ** 2))),
        "ekf_att_rmse_yaw_deg": float(np.sqrt(np.mean(att_err_deg[:, 2] ** 2))),
        "ekf_ba_final_rmse_ms2": float(np.sqrt(np.mean((hist.ekf_ba[tail:] - hist.true_ba[tail:]) ** 2))),
        "ekf_bg_final_rmse_degs": float(np.rad2deg(np.sqrt(np.mean((hist.ekf_bg[tail:] - hist.true_bg[tail:]) ** 2)))),
        "ekf_pos_in_3sigma_pct": float(np.mean(np.abs(pos_err) <= 3.0 * hist.std_pos) * 100.0),
        "ekf_att_in_3sigma_pct": float(np.mean(np.abs(att_err) <= 3.0 * hist.std_att) * 100.0),
        "gps_raw_pos_rmse_3d_m": gps_rmse_3d,
        "dr_pos_rmse_3d_m": float(np.sqrt(np.mean(np.sum(dr_pos_err**2, axis=1)))),
        "dr_pos_final_err_m": float(np.linalg.norm(dr_pos_err[-1])),
    }
    if hist.gps_outage is not None:
        mask = (hist.t >= hist.gps_outage[0]) & (hist.t <= hist.gps_outage[1])
        if np.any(mask):
            metrics["ekf_outage_pos_rmse_3d_m"] = float(np.sqrt(np.mean(np.sum(pos_err[mask] ** 2, axis=1))))
            metrics["ekf_outage_max_err_m"] = float(np.max(np.linalg.norm(pos_err[mask], axis=1)))
    return metrics


def format_metrics_report(m: dict[str, float], scenario: str) -> str:
    lines = [
        "=" * 68,
        f"  6-DOF UAV + 15-STATE ESKF BENCHMARK REPORT  |  Scenario: {scenario}",
        "=" * 68,
        f"  ESKF 3D Position RMSE      : {m['ekf_pos_rmse_3d_m']:7.3f} m  (X:{m['ekf_pos_rmse_x_m']:.2f}, Y:{m['ekf_pos_rmse_y_m']:.2f}, Z:{m['ekf_pos_rmse_z_m']:.2f})",
        f"  Raw GPS 3D Position RMSE   : {m['gps_raw_pos_rmse_3d_m']:7.3f} m",
        f"  IMU Dead-Reckoning RMSE    : {m['dr_pos_rmse_3d_m']:7.2f} m  (Final drift: {m['dr_pos_final_err_m']:.1f} m!)",
        "-" * 68,
        f"  ESKF 3D Velocity RMSE      : {m['ekf_vel_rmse_3d_ms']:7.3f} m/s",
        f"  ESKF Attitude RMSE (R/P/Y) : {m['ekf_att_rmse_roll_deg']:.2f} / {m['ekf_att_rmse_pitch_deg']:.2f} / {m['ekf_att_rmse_yaw_deg']:.2f} deg",
        f"  Online Accel Bias RMSE     : {m['ekf_ba_final_rmse_ms2']:7.4f} m/s^2  (final 20%)",
        f"  Online Gyro Bias RMSE      : {m['ekf_bg_final_rmse_degs']:7.4f} deg/s  (final 20%)",
        f"  3-Sigma Consistency        : Pos {m['ekf_pos_in_3sigma_pct']:.1f}% | Att {m['ekf_att_in_3sigma_pct']:.1f}%",
    ]
    if "ekf_outage_pos_rmse_3d_m" in m:
        lines.append("-" * 68)
        lines.append(f"  GPS Outage Window RMSE     : {m['ekf_outage_pos_rmse_3d_m']:7.3f} m  (Max error: {m['ekf_outage_max_err_m']:.2f} m)")
    lines.append("=" * 68)
    return "\n".join(lines)


def export_flight_log_csv(hist: SimulationHistory, csv_path: Path, decimate: int = 4) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "time_s", "true_x", "true_y", "true_z", "true_roll_deg", "true_pitch_deg", "true_yaw_deg",
        "ekf_x", "ekf_y", "ekf_z", "ekf_vx", "ekf_vy", "ekf_vz",
        "ekf_roll_deg", "ekf_pitch_deg", "ekf_yaw_deg",
        "ekf_bax", "ekf_bay", "ekf_baz", "ekf_bgx_degs", "ekf_bgy_degs", "ekf_bgz_degs",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(0, len(hist.t), max(1, decimate)):
            te, ee, bg = np.rad2deg(hist.true_euler[i]), np.rad2deg(hist.ekf_euler[i]), np.rad2deg(hist.ekf_bg[i])
            w.writerow([
                f"{hist.t[i]:.4f}",
                f"{hist.true_pos[i,0]:.4f}", f"{hist.true_pos[i,1]:.4f}", f"{hist.true_pos[i,2]:.4f}",
                f"{te[0]:.3f}", f"{te[1]:.3f}", f"{te[2]:.3f}",
                f"{hist.ekf_pos[i,0]:.4f}", f"{hist.ekf_pos[i,1]:.4f}", f"{hist.ekf_pos[i,2]:.4f}",
                f"{hist.ekf_vel[i,0]:.4f}", f"{hist.ekf_vel[i,1]:.4f}", f"{hist.ekf_vel[i,2]:.4f}",
                f"{ee[0]:.3f}", f"{ee[1]:.3f}", f"{ee[2]:.3f}",
                f"{hist.ekf_ba[i,0]:.5f}", f"{hist.ekf_ba[i,1]:.5f}", f"{hist.ekf_ba[i,2]:.5f}",
                f"{bg[0]:.5f}", f"{bg[1]:.5f}", f"{bg[2]:.5f}",
            ])