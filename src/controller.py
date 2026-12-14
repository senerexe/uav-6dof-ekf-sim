"""Cascaded PID Autopilot (Position -> Attitude -> Rate) & Flight Trajectory Generator."""

from dataclasses import dataclass
import numpy as np
from src.dynamics import GRAVITY, QuadrotorParams, UAVState
from src.math_utils import quat_to_euler, wrap_angle


@dataclass
class TrajectorySetpoint:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    yaw: float


class TrajectoryGenerator:
    """Generates smooth 3D trajectories: helix, figure8, or hover_gust."""

    def __init__(self, scenario: str = "helix") -> None:
        self.scenario = scenario

    def sample(self, t: float) -> TrajectorySetpoint:
        if self.scenario == "helix":
            ramp = min(1.0, t / 3.0)
            radius = 8.0 * ramp
            w = 0.42
            x, y, z = radius * np.cos(w * t), radius * np.sin(w * t), 2.0 + 0.55 * t
            vx, vy, vz = -radius * w * np.sin(w * t), radius * w * np.cos(w * t), 0.55
            ax, ay, az = -radius * (w**2) * np.cos(w * t), -radius * (w**2) * np.sin(w * t), 0.0
            yaw = wrap_angle(w * t + 0.5 * np.pi)
            return TrajectorySetpoint(np.array([x, y, z]), np.array([vx, vy, vz]), np.array([ax, ay, az]), yaw)

        if self.scenario == "figure8":
            ramp = min(1.0, t / 3.0)
            a, w = 10.0 * ramp, 0.35
            x, y, z = a * np.sin(w * t), 0.5 * a * np.sin(2*w*t), 6.0 + 2.0 * np.sin(0.25*t)
            vx, vy, vz = a * w * np.cos(w * t), a * w * np.cos(2*w*t), 0.5 * np.cos(0.25*t)
            ax, ay, az = -a*(w**2)*np.sin(w*t), -2*a*(w**2)*np.sin(2*w*t), -0.125*np.sin(0.25*t)
            yaw = wrap_angle(np.arctan2(vy, vx)) if np.hypot(vx, vy) > 0.4 else 0.0
            return TrajectorySetpoint(np.array([x, y, z]), np.array([vx, vy, vz]), np.array([ax, ay, az]), yaw)

        if self.scenario == "hover_gust":
            z_target = 10.0 * (1.0 - np.exp(-t / 2.0))
            return TrajectorySetpoint(np.array([0.0, 0.0, z_target]), np.zeros(3), np.zeros(3), 0.4 * np.sin(0.2 * t))

        raise ValueError(f"Unknown scenario: {self.scenario}")


class CascadedPIDController:
    """Cascaded Position + Attitude + Angular Rate PID autopilot."""

    def __init__(self, params: QuadrotorParams) -> None:
        self.params = params
        self.kp_pos = np.array([1.8, 1.8, 3.2])
        self.ki_pos = np.array([0.35, 0.35, 0.8])
        self.kd_pos = np.array([2.1, 2.1, 2.8])
        self.kp_att = np.array([7.0, 7.0, 4.0])
        self.kp_rate = np.array([12.0, 12.0, 8.0])
        self.pos_int = np.zeros(3)
        self.max_tilt = np.deg2rad(30.0)

    def compute(self, state: UAVState, setpoint: TrajectorySetpoint, dt: float) -> tuple[float, np.ndarray]:
        e_pos = setpoint.pos - state.pos
        e_vel = setpoint.vel - state.vel
        self.pos_int = np.clip(self.pos_int + e_pos * dt, -3.0, 3.0)

        # 1) Outer Position PID -> desired world acceleration
        acc_cmd = setpoint.acc + self.kp_pos * e_pos + self.ki_pos * self.pos_int + self.kd_pos * e_vel
        acc_cmd[0:2] = np.clip(acc_cmd[0:2], -5.5, 5.5)
        acc_cmd[2] = np.clip(acc_cmd[2], -4.0, 6.0)

        roll, pitch, yaw = quat_to_euler(state.quat)
        cy, sy = np.cos(yaw), np.sin(yaw)
        ax_yaw = cy * acc_cmd[0] + sy * acc_cmd[1]
        ay_yaw = -sy * acc_cmd[0] + cy * acc_cmd[1]

        # 2) Desired acceleration -> desired Roll & Pitch angles (FLU frame)
        pitch_des = np.clip(np.arctan2(ax_yaw, GRAVITY + acc_cmd[2]), -self.max_tilt, self.max_tilt)
        roll_des = np.clip(np.arctan2(-ay_yaw, GRAVITY + acc_cmd[2]), -self.max_tilt, self.max_tilt)

        cos_tilt = max(0.5, float(np.cos(roll) * np.cos(pitch)))
        total_thrust = float(np.clip(
            self.params.mass * (GRAVITY + acc_cmd[2]) / cos_tilt,
            0.2 * self.params.mass * GRAVITY,
            4.0 * self.params.max_thrust_per_motor,
        ))

        # 3) Inner Attitude & Rate loops -> body torques
        e_att = np.array([
            wrap_angle(roll_des - roll),
            wrap_angle(pitch_des - pitch),
            wrap_angle(setpoint.yaw - yaw),
        ])
        omega_des = self.kp_att * e_att
        torques = np.clip(self.params.inertia @ (self.kp_rate * (omega_des - state.omega)), -1.2, 1.2)
        return total_thrust, torques