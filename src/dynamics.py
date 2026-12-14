"""6-DOF Quadrotor Rigid-Body Flight Dynamics (Newton-Euler + RK4 + Wind Gusts)."""

from dataclasses import dataclass, field
import numpy as np
from src.math_utils import quat_mul, quat_normalize, quat_to_rotmat

GRAVITY = 9.80665  # m/s^2
G_WORLD = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)


@dataclass
class QuadrotorParams:
    """Physical parameters of a 1.25 kg 450mm-class quadrotor UAV."""

    mass: float = 1.25
    arm_length: float = 0.225  # m
    inertia: np.ndarray = field(
        default_factory=lambda: np.diag([0.014, 0.014, 0.026]).astype(np.float64)
    )
    drag_linear: np.ndarray = field(
        default_factory=lambda: np.array([0.28, 0.28, 0.35], dtype=np.float64)
    )
    drag_angular: np.ndarray = field(
        default_factory=lambda: np.array([0.015, 0.015, 0.025], dtype=np.float64)
    )
    torque_to_thrust: float = 0.016       # c_tau = k_m / k_f
    max_thrust_per_motor: float = 6.5     # N
    motor_tau: float = 0.025              # s (ESC + BLDC first-order lag)

    def __post_init__(self) -> None:
        self.inertia_inv = np.linalg.inv(self.inertia)
        # X-configuration mixer: [f1, f2, f3, f4] -> [T, tau_x, tau_y, tau_z]
        d = self.arm_length / np.sqrt(2.0)
        c = self.torque_to_thrust
        self.mixer = np.array([
            [1.0,  1.0,  1.0, 1.0],
            [  d,   -d,   -d,   d],
            [ -d,   -d,    d,   d],
            [ -c,    c,   -c,   c],
        ], dtype=np.float64)
        self.mixer_inv = np.linalg.inv(self.mixer)


@dataclass
class UAVState:
    """True 6-DOF vehicle state."""

    pos: np.ndarray            # [x, y, z] ENU (m)
    vel: np.ndarray            # [vx, vy, vz] ENU (m/s)
    quat: np.ndarray           # [qw, qx, qy, qz] Body -> World
    omega: np.ndarray          # [p, q, r] Body FLU (rad/s)
    motor_thrusts: np.ndarray  # [f1, f2, f3, f4] (N)
    accel_world: np.ndarray    # True world linear acceleration (m/s^2)

    @classmethod
    def hover_initial(cls, params: QuadrotorParams, pos: np.ndarray | None = None) -> "UAVState":
        hover_f = (params.mass * GRAVITY) / 4.0
        return cls(
            pos=np.zeros(3) if pos is None else pos.astype(np.float64).copy(),
            vel=np.zeros(3),
            quat=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
            motor_thrusts=np.full(4, hover_f),
            accel_world=np.zeros(3),
        )


class WindModel:
    """Smooth ambient wind + localized gust disturbance in ENU frame."""

    def __init__(self, base_wind=None, gust_amp: float = 1.5, enable: bool = True) -> None:
        self.base_wind = np.array([1.2, -0.6, 0.0]) if base_wind is None else np.array(base_wind, dtype=float)
        self.gust_amp = gust_amp
        self.enable = enable

    def velocity(self, t: float) -> np.ndarray:
        if not self.enable:
            return np.zeros(3)
        gx = self.gust_amp * (0.6 * np.sin(0.45 * t) + 0.4 * np.sin(1.3 * t + 0.7))
        gy = self.gust_amp * (0.5 * np.cos(0.35 * t + 0.3) + 0.3 * np.sin(1.1 * t))
        gz = 0.25 * self.gust_amp * np.sin(0.7 * t)
        pulse = 2.8 * np.exp(-0.5 * ((t - 14.5) / 1.5) ** 2)
        return self.base_wind + np.array([gx + pulse, gy - 0.5 * pulse, gz])


class QuadrotorDynamics:
    """4th-order Runge-Kutta (RK4) 6-DOF Quadrotor simulator."""

    def __init__(self, params: QuadrotorParams | None = None, wind: WindModel | None = None) -> None:
        self.params = params or QuadrotorParams()
        self.wind = wind or WindModel()

    def _pack(self, s: UAVState) -> np.ndarray:
        return np.concatenate([s.pos, s.vel, s.quat, s.omega, s.motor_thrusts])

    def _unpack(self, y: np.ndarray, accel_world: np.ndarray) -> UAVState:
        return UAVState(
            pos=y[0:3].copy(),
            vel=y[3:6].copy(),
            quat=quat_normalize(y[6:10]),
            omega=y[10:13].copy(),
            motor_thrusts=np.clip(y[13:17], 0.0, self.params.max_thrust_per_motor),
            accel_world=accel_world.copy(),
        )

    def _derivatives(self, y: np.ndarray, f_cmd: np.ndarray, t: float):
        p = self.params
        vel = y[3:6]
        q = quat_normalize(y[6:10])
        omega = y[10:13]
        f = np.clip(y[13:17], 0.0, p.max_thrust_per_motor)

        wrench = p.mixer @ f
        total_thrust, tau_body = wrench[0], wrench[1:4]

        R = quat_to_rotmat(q)
        v_rel = vel - self.wind.velocity(t)

        # Translational dynamics (World ENU)
        thrust_world = R @ np.array([0.0, 0.0, total_thrust])
        accel_world = G_WORLD + (thrust_world - p.drag_linear * v_rel) / p.mass

        # Quaternion kinematics
        q_dot = 0.5 * quat_mul(q, np.array([0.0, omega[0], omega[1], omega[2]]))

        # Rotational dynamics (Body FLU)
        omega_dot = p.inertia_inv @ (tau_body - np.cross(omega, p.inertia @ omega) - p.drag_angular * omega)

        # First-order motor thrust lag
        f_dot = (f_cmd - f) / p.motor_tau
        return np.concatenate([vel, accel_world, q_dot, omega_dot, f_dot]), accel_world

    def allocate_motors(self, total_thrust: float, torques: np.ndarray) -> np.ndarray:
        wrench = np.array([total_thrust, torques[0], torques[1], torques[2]])
        return np.clip(self.params.mixer_inv @ wrench, 0.0, self.params.max_thrust_per_motor)

    def step(self, state: UAVState, total_thrust: float, torques: np.ndarray, t: float, dt: float) -> UAVState:
        f_cmd = self.allocate_motors(total_thrust, torques)
        y = self._pack(state)

        k1, _ = self._derivatives(y, f_cmd, t)
        k2, _ = self._derivatives(y + 0.5 * dt * k1, f_cmd, t + 0.5 * dt)
        k3, _ = self._derivatives(y + 0.5 * dt * k2, f_cmd, t + 0.5 * dt)
        k4, _ = self._derivatives(y + dt * k3, f_cmd, t + dt)

        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if y_next[2] < 0.0:
            y_next[2] = 0.0
            y_next[5] = max(0.0, y_next[5])

        _, acc_end = self._derivatives(y_next, f_cmd, t + dt)
        return self._unpack(y_next, acc_end)