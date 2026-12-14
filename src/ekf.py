"""15-State Error-State Extended Kalman Filter (ESKF) for 6-DOF UAV Navigation.

Nominal state (16D):  x  = [p(3), v(3), q(4), b_a(3), b_g(3)]
Error state   (15D):  dx = [dp(3), dv(3), dtheta(3), db_a(3), db_g(3)]
"""

from dataclasses import dataclass
import numpy as np
from src.dynamics import G_WORLD
from src.math_utils import quat_from_rotvec, quat_mul, quat_normalize, quat_to_rotmat, skew
from src.sensors import SensorConfig


@dataclass
class EKFEstimate:
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    std_pos: np.ndarray
    std_vel: np.ndarray
    std_att: np.ndarray
    std_ba: np.ndarray
    std_bg: np.ndarray


class ErrorStateKalmanFilter:
    """15-State Error-State Extended Kalman Filter (ESKF)."""

    def __init__(self, sensor_cfg: SensorConfig, init_pos=None, init_vel=None, init_quat=None) -> None:
        self.cfg = sensor_cfg
        self.p = np.zeros(3) if init_pos is None else np.array(init_pos, dtype=np.float64).copy()
        self.v = np.zeros(3) if init_vel is None else np.array(init_vel, dtype=np.float64).copy()
        self.q = np.array([1.0, 0.0, 0.0, 0.0]) if init_quat is None else quat_normalize(np.array(init_quat, dtype=np.float64))

        # Start with ZERO knowledge of hidden IMU turn-on biases
        self.b_a = np.zeros(3, dtype=np.float64)
        self.b_g = np.zeros(3, dtype=np.float64)

        self.P = np.diag([
            1.5**2, 1.5**2, 1.5**2,
            0.5**2, 0.5**2, 0.5**2,
            np.deg2rad(6.0)**2, np.deg2rad(6.0)**2, np.deg2rad(10.0)**2,
            0.5**2, 0.5**2, 0.5**2,
            0.08**2, 0.08**2, 0.08**2,
        ]).astype(np.float64)
        self._I15 = np.eye(15, dtype=np.float64)

    def predict(self, accel_meas: np.ndarray, gyro_meas: np.ndarray, dt: float) -> None:
        a_hat = accel_meas - self.b_a
        w_hat = gyro_meas - self.b_g

        R = quat_to_rotmat(self.q)
        a_world = R @ a_hat + G_WORLD

        # Nominal propagation
        self.p = self.p + self.v * dt + 0.5 * a_world * (dt**2)
        self.v = self.v + a_world * dt
        dq = quat_from_rotvec(w_hat * dt)
        self.q = quat_normalize(quat_mul(self.q, dq))

        # Error-state transition Jacobian F (15x15)
        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ skew(a_hat) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = quat_to_rotmat(dq).T
        F[6:9, 12:15] = -np.eye(3) * dt

        # Process noise Q (15x15)
        sa2 = (1.15 * self.cfg.accel_noise_density) ** 2
        sg2 = (1.15 * self.cfg.gyro_noise_density) ** 2
        sba2 = (1.25 * self.cfg.accel_bias_rw) ** 2
        sbg2 = (1.25 * self.cfg.gyro_bias_rw) ** 2

        Q = np.zeros((15, 15), dtype=np.float64)
        Q[0:3, 0:3] = np.eye(3) * (0.25 * sa2 * (dt**3))
        Q[3:6, 3:6] = np.eye(3) * (sa2 * dt)
        Q[6:9, 6:9] = np.eye(3) * (sg2 * dt)
        Q[9:12, 9:12] = np.eye(3) * (sba2 * dt)
        Q[12:15, 12:15] = np.eye(3) * (sbg2 * dt)

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _measurement_update(self, innovation: np.ndarray, H: np.ndarray, R_meas: np.ndarray, gate: float | None = None) -> bool:
        S = H @ self.P @ H.T + R_meas
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False

        if gate is not None and float(innovation.T @ S_inv @ innovation) > gate:
            return False

        K = self.P @ H.T @ S_inv
        dx = K @ innovation

        # Joseph-form covariance update
        I_KH = self._I15 - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        # Inject error state into nominal state
        self.p += dx[0:3]
        self.v += dx[3:6]
        dtheta = dx[6:9]
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(dtheta)))
        self.b_a += dx[9:12]
        self.b_g += dx[12:15]

        # Reset Jacobian for attitude tangent-space shift
        G = np.eye(15, dtype=np.float64)
        G[6:9, 6:9] = np.eye(3) - 0.5 * skew(dtheta)
        self.P = G @ self.P @ G.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update_gps(self, gps_pos: np.ndarray, gps_vel: np.ndarray) -> bool:
        z = np.concatenate([gps_pos, gps_vel])
        h = np.concatenate([self.p, self.v])
        H = np.zeros((6, 15))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 3:6] = np.eye(3)
        R_meas = np.diag(np.concatenate([self.cfg.gps_pos_std**2, self.cfg.gps_vel_std**2]))
        return self._measurement_update(z - h, H, R_meas, gate=36.0)

    def update_barometer(self, baro_alt: float) -> bool:
        H = np.zeros((1, 15))
        H[0, 2] = 1.0
        return self._measurement_update(np.array([baro_alt - self.p[2]]), H, np.array([[self.cfg.baro_noise_std**2]]), gate=25.0)

    def update_magnetometer(self, mag_body: np.ndarray) -> bool:
        h_mag = quat_to_rotmat(self.q).T @ self.cfg.mag_field_world
        H = np.zeros((3, 15))
        H[0:3, 6:9] = skew(h_mag)
        return self._measurement_update(mag_body - h_mag, H, np.eye(3) * (self.cfg.mag_noise_std**2), gate=25.0)

    def get_estimate(self) -> EKFEstimate:
        std = np.sqrt(np.maximum(np.diag(self.P), 0.0))
        return EKFEstimate(
            pos=self.p.copy(), vel=self.v.copy(), quat=self.q.copy(),
            accel_bias=self.b_a.copy(), gyro_bias=self.b_g.copy(),
            std_pos=std[0:3].copy(), std_vel=std[3:6].copy(),
            std_att=std[6:9].copy(), std_ba=std[9:12].copy(), std_bg=std[12:15].copy(),
        )


class IMUDeadReckoning:
    """Unfused open-loop IMU integrator for benchmarking."""

    def __init__(self, init_pos=None, init_vel=None, init_quat=None) -> None:
        self.p = np.zeros(3) if init_pos is None else np.array(init_pos, dtype=np.float64).copy()
        self.v = np.zeros(3) if init_vel is None else np.array(init_vel, dtype=np.float64).copy()
        self.q = np.array([1.0, 0.0, 0.0, 0.0]) if init_quat is None else quat_normalize(np.array(init_quat, dtype=np.float64))

    def step(self, accel_meas: np.ndarray, gyro_meas: np.ndarray, dt: float) -> None:
        a_world = quat_to_rotmat(self.q) @ accel_meas + G_WORLD
        self.p = self.p + self.v * dt + 0.5 * a_world * (dt**2)
        self.v = self.v + a_world * dt
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(gyro_meas * dt)))