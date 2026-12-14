"""CLI entry point for the 6-DOF UAV Flight Simulator & 15-State ESKF Navigation Engine."""

import argparse
from pathlib import Path
import numpy as np

from src.controller import CascadedPIDController, TrajectoryGenerator
from src.dynamics import QuadrotorDynamics, QuadrotorParams, UAVState, WindModel
from src.ekf import ErrorStateKalmanFilter, IMUDeadReckoning
from src.math_utils import euler_to_quat, quat_to_euler
from src.metrics import SimulationHistory, compute_metrics, export_flight_log_csv, format_metrics_report
from src.sensors import SensorConfig, SensorSuite
from src.visualizer import (
    generate_flight_gif, plot_attitude_and_errors, plot_bias_convergence,
    plot_dead_reckoning_comparison, plot_position_velocity_errors, plot_trajectory_3d,
)


def run_simulation(scenario="helix", duration_s=30.0, dt=0.005, enable_wind=True, gps_outage=(12.0, 18.0), seed=42):
    n_steps = int(round(duration_s / dt))
    params = QuadrotorParams()
    dynamics = QuadrotorDynamics(params=params, wind=WindModel(enable=enable_wind))
    controller = CascadedPIDController(params=params)
    trajectory = TrajectoryGenerator(scenario=scenario)

    sensor_cfg = SensorConfig(imu_rate_hz=1.0 / dt, gps_outage=gps_outage)
    sensors = SensorSuite(config=sensor_cfg, seed=seed)

    sp0 = trajectory.sample(0.0)
    state = UAVState.hover_initial(params, pos=np.array([sp0.pos[0], sp0.pos[1], 1.0]))

    init_q_err = euler_to_quat(np.deg2rad(2.5), np.deg2rad(-2.0), np.deg2rad(4.0))
    ekf = ErrorStateKalmanFilter(sensor_cfg, init_pos=state.pos + np.array([0.4, -0.3, 0.2]), init_quat=init_q_err)
    dr = IMUDeadReckoning(init_pos=state.pos.copy(), init_vel=state.vel.copy(), init_quat=state.quat.copy())

    t_arr = np.zeros(n_steps)
    true_pos, true_vel, true_quat, true_euler = np.zeros((n_steps, 3)), np.zeros((n_steps, 3)), np.zeros((n_steps, 4)), np.zeros((n_steps, 3))
    true_ba, true_bg, ref_pos = np.zeros((n_steps, 3)), np.zeros((n_steps, 3)), np.zeros((n_steps, 3))
    ekf_pos, ekf_vel, ekf_quat, ekf_euler = np.zeros((n_steps, 3)), np.zeros((n_steps, 3)), np.zeros((n_steps, 4)), np.zeros((n_steps, 3))
    ekf_ba, ekf_bg = np.zeros((n_steps, 3)), np.zeros((n_steps, 3))
    std_pos, std_vel, std_att, std_ba, std_bg = [np.zeros((n_steps, 3)) for _ in range(5)]
    dr_pos, dr_euler = np.zeros((n_steps, 3)), np.zeros((n_steps, 3))
    gps_t, gps_p, baro_t, baro_a = [], [], [], []

    for k in range(n_steps):
        t = k * dt
        sp = trajectory.sample(t)
        thrust, torques = controller.compute(state, sp, dt)
        state = dynamics.step(state, thrust, torques, t, dt)

        meas = sensors.sample(state, k, t, dt)
        ekf.predict(meas.accel, meas.gyro, dt)
        if meas.baro_alt is not None:
            ekf.update_barometer(meas.baro_alt)
            baro_t.append(t); baro_a.append(meas.baro_alt)
        if meas.mag_body is not None:
            ekf.update_magnetometer(meas.mag_body)
        if meas.gps_pos is not None and meas.gps_vel is not None:
            ekf.update_gps(meas.gps_pos, meas.gps_vel)
            gps_t.append(t); gps_p.append(meas.gps_pos)

        dr.step(meas.accel, meas.gyro, dt)
        est = ekf.get_estimate()

        t_arr[k] = t
        true_pos[k], true_vel[k], true_quat[k], true_euler[k] = state.pos, state.vel, state.quat, quat_to_euler(state.quat)
        true_ba[k], true_bg[k], ref_pos[k] = meas.true_accel_bias, meas.true_gyro_bias, sp.pos
        ekf_pos[k], ekf_vel[k], ekf_quat[k], ekf_euler[k] = est.pos, est.vel, est.quat, quat_to_euler(est.quat)
        ekf_ba[k], ekf_bg[k] = est.accel_bias, est.gyro_bias
        std_pos[k], std_vel[k], std_att[k], std_ba[k], std_bg[k] = est.std_pos, est.std_vel, est.std_att, est.std_ba, est.std_bg
        dr_pos[k], dr_euler[k] = dr.p, quat_to_euler(dr.q)

    return SimulationHistory(
        t_arr, true_pos, true_vel, true_quat, true_euler, true_ba, true_bg, ref_pos,
        ekf_pos, ekf_vel, ekf_quat, ekf_euler, ekf_ba, ekf_bg,
        std_pos, std_vel, std_att, std_ba, std_bg, dr_pos, dr_euler,
        np.array(gps_t), np.array(gps_p) if gps_p else np.empty((0, 3)),
        np.array(baro_t), np.array(baro_a), gps_outage,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="6-DOF UAV Simulator & 15-State ESKF")
    parser.add_argument("--scenario", choices=["helix", "figure8", "hover_gust"], default="helix")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wind", action="store_true")
    parser.add_argument("--no-gps-outage", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    hist = run_simulation(args.scenario, args.duration, enable_wind=not args.no_wind,
                          gps_outage=None if args.no_gps_outage else (12.0, 18.0), seed=args.seed)

    print(format_metrics_report(compute_metrics(hist), args.scenario))
    export_flight_log_csv(hist, args.output_dir / "flight_log.csv")
    plot_trajectory_3d(hist, args.output_dir / "trajectory_3d.png", args.scenario)
    plot_position_velocity_errors(hist, args.output_dir / "position_velocity_errors.png")
    plot_attitude_and_errors(hist, args.output_dir / "attitude_and_errors.png")
    plot_bias_convergence(hist, args.output_dir / "bias_convergence.png")
    plot_dead_reckoning_comparison(hist, args.output_dir / "dead_reckoning_vs_ekf.png")
    if not args.no_gif:
        generate_flight_gif(hist, args.output_dir / "flight_animation.gif", args.scenario)
    print(f"[DONE] Outputs saved to '{args.output_dir}/'")


if __name__ == "__main__":
    main()