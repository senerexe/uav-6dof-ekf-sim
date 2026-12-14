"""Quaternion, rotation matrix, and Euler angle utilities (Hamilton scalar-first).

Coordinate convention:
- World frame: ENU (East-North-Up: +X East, +Y North, +Z Up)
- Body frame:  FLU (Forward-Left-Up: +x Forward, +y Left, +z Up)
- q = [qw, qx, qy, qz] maps vectors from Body -> World: v_w = R(q) @ v_b
"""

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x such that [v]_x @ u = v x u."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -vz,  vy],
        [ vz, 0.0, -vx],
        [-vy,  vx, 0.0],
    ], dtype=np.float64)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion to unit length without sign-flipping."""
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 (x) q2."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate (inverse for unit quaternions)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Convert 3D rotation vector (rad) to unit quaternion."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        half = 0.5 * rotvec
        return quat_normalize(np.array([1.0, half[0], half[1], half[2]], dtype=np.float64))
    axis = rotvec / angle
    s = np.sin(0.5 * angle)
    return np.array([np.cos(0.5 * angle), axis[0]*s, axis[1]*s, axis[2]*s], dtype=np.float64)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion to 3x3 rotation matrix R (Body -> World)."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (rad) to quaternion."""
    cr, sr = np.cos(0.5*roll), np.sin(0.5*roll)
    cp, sp = np.cos(0.5*pitch), np.sin(0.5*pitch)
    cy, sy = np.cos(0.5*yaw), np.sin(0.5*yaw)
    return quat_normalize(np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ], dtype=np.float64))


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion to ZYX Euler angles [roll, pitch, yaw] in radians."""
    w, x, y, z = quat_normalize(q)
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def quat_error_rotvec(q_true: np.ndarray, q_est: np.ndarray) -> np.ndarray:
    """Compute local body-frame attitude error delta_theta between q_true and q_est."""
    q_err = quat_normalize(quat_mul(quat_conj(q_est), q_true))
    if q_err[0] < 0.0:
        q_err = -q_err
    sin_half = float(np.linalg.norm(q_err[1:]))
    if sin_half < 1e-10:
        return 2.0 * q_err[1:]
    angle = 2.0 * np.arctan2(sin_half, q_err[0])
    return angle * (q_err[1:] / sin_half)


def wrap_angle(angle: float) -> float:
    """Wrap angle (rad) to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)