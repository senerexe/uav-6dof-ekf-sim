"""Realistic Avionics Sensor Suite (MPU6050 IMU, BMP280 Barometer, NEO-6M GPS, Magnetometer)."""

from dataclasses import dataclass, field
import numpy as np
from src.dynamics import G_WORLD, UAVState
from src.math_utils import quat_to_rotmat


@dataclass
class SensorConfig:
    """Datasheet-inspired noise & sampling parameters."""

    # MPU6050 IMU @ 200 Hz
    imu_rate_hz: float = 200.0
    accel_noise_density: float = 0.04        # m / s^2 / sqrt(Hz)
    gyro_noise_density: float = 0.0035       # rad / s / sqrt(Hz)
    accel_bias_rw: float = 0.002             # m / s^3 / sqrt(Hz)
    gyro_bias_rw: float = 0.0002             # rad / s^2 / sqrt(Hz)

    # Hidden initial turn-on biases (ESKF must discover these online)
    init_accel_bias: np.ndarray = field(
        default_factory=lambda: np.array([0.18, -0.14, 0.22], dtype=np.float64)
    )
    init_gyro_bias: np.ndarray = field(
        default_factory=lambda: np.array([0.025, -0.018, 0.032], dtype=np.float64)
    )

    # BMP280 Barometer @ 50 Hz
    baro_rate_hz: float = 50.0
    baro_noise_std: float = 0.25             # m

    # 3-Axis Magnetometer @ 25 Hz (Earth field ~57 deg inclination for Turkey)
    mag_rate_hz: float = 25.0
    mag_noise_std: float = 0.035
    mag_field_world: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.545, -0.838], dtype=np.float64)
    )

    # NEO-6M GPS @ 5 Hz + intentional outage window
    gps_rate_hz: float = 5.0
    gps_pos_std: np.ndarray = field(default_factory=lambda: np.array([1.2, 1.2, 2.2], dtype=np.float64))
    gps_vel_std: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.15, 0.25], dtype=np.float64))
    gps_outage: tuple[float, float] | None = (12.0, 18.0)


@dataclass
class SensorMeasurements:
    accel: np.ndarray
    gyro: np.ndarray
    true_accel_bias: np.ndarray
    true_gyro_bias: np.ndarray
    baro_alt: float | None = None
    mag_body: np.ndarray | None = None
    gps_pos: np.ndarray | None = None
    gps_vel: np.ndarray | None = None
    gps_outage_active: bool = False


class SensorSuite:
    """Multi-rate noisy avionics sensor generator with drifting IMU biases."""

    def __init__(self, config: SensorConfig | None = None, seed: int = 42) -> None:
        self.cfg = config or SensorConfig()
        self.rng = np.random.default_rng(seed)
        self.accel_bias = self.cfg.init_accel_bias.copy()
        self.gyro_bias = self.cfg.init_gyro_bias.copy()

        self._baro_period = max(1, int(round(self.cfg.imu_rate_hz / self.cfg.baro_rate_hz)))
        self._mag_period = max(1, int(round(self.cfg.imu_rate_hz / self.cfg.mag_rate_hz)))
        self._gps_period = max(1, int(round(self.cfg.imu_rate_hz / self.cfg.gps_rate_hz)))

    def sample(self, state: UAVState, step_idx: int, t: float, dt: float) -> SensorMeasurements:
        cfg = self.cfg
        R_wb = quat_to_rotmat(state.quat).T  # World -> Body

        # Bias random walk evolution
        self.accel_bias += self.rng.normal(0.0, cfg.accel_bias_rw * np.sqrt(dt), size=3)
        self.gyro_bias += self.rng.normal(0.0, cfg.gyro_bias_rw * np.sqrt(dt), size=3)

        # Specific force + white noise + bias
        specific_force = R_wb @ (state.accel_world - G_WORLD)
        accel_meas = specific_force + self.accel_bias + self.rng.normal(0.0, cfg.accel_noise_density / np.sqrt(dt), size=3)
        gyro_meas = state.omega + self.gyro_bias + self.rng.normal(0.0, cfg.gyro_noise_density / np.sqrt(dt), size=3)

        baro_alt = float(state.pos[2] + self.rng.normal(0.0, cfg.baro_noise_std)) if step_idx % self._baro_period == 0 else None
        mag_body = (R_wb @ cfg.mag_field_world) + self.rng.normal(0.0, cfg.mag_noise_std, size=3) if step_idx % self._mag_period == 0 else None

        outage = cfg.gps_outage is not None and (cfg.gps_outage[0] <= t <= cfg.gps_outage[1])
        gps_pos = gps_vel = None
        if (not outage) and (step_idx % self._gps_period == 0):
            gps_pos = state.pos + self.rng.normal(0.0, cfg.gps_pos_std, size=3)
            gps_vel = state.vel + self.rng.normal(0.0, cfg.gps_vel_std, size=3)

        return SensorMeasurements(
            accel=accel_meas,
            gyro=gyro_meas,
            true_accel_bias=self.accel_bias.copy(),
            true_gyro_bias=self.gyro_bias.copy(),
            baro_alt=baro_alt,
            mag_body=mag_body,
            gps_pos=gps_pos,
            gps_vel=gps_vel,
            gps_outage_active=outage,
        )