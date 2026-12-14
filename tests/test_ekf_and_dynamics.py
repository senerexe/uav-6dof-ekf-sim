import unittest
import numpy as np
from main import run_simulation
from src.dynamics import GRAVITY, QuadrotorDynamics, QuadrotorParams, UAVState, WindModel
from src.math_utils import euler_to_quat, quat_error_rotvec, quat_from_rotvec, quat_mul, quat_to_euler, quat_to_rotmat
from src.metrics import compute_metrics


class TestUAVAndESKF(unittest.TestCase):
    def test_euler_quat_roundtrip(self):
        q = euler_to_quat(0.3, -0.2, 1.4)
        np.testing.assert_allclose(quat_to_euler(q), [0.3, -0.2, 1.4], atol=1e-6)

    def test_hover_equilibrium(self):
        p = QuadrotorParams()
        dyn = QuadrotorDynamics(p, WindModel(enable=False))
        s = UAVState.hover_initial(p, np.array([0.0, 0.0, 5.0]))
        for k in range(200):
            s = dyn.step(s, p.mass * GRAVITY, np.zeros(3), k * 0.005, 0.005)
        np.testing.assert_allclose(s.pos, [0.0, 0.0, 5.0], atol=1e-6)

    def test_eskf_helix_convergence(self):
        hist = run_simulation("helix", duration_s=25.0, gps_outage=(12.0, 16.0), seed=123)
        m = compute_metrics(hist)
        self.assertLess(m["ekf_pos_rmse_3d_m"], 0.9)
        self.assertLess(m["ekf_att_rmse_roll_deg"], 2.0)
        self.assertLess(m["ekf_ba_final_rmse_ms2"], 0.12)
        self.assertGreater(m["dr_pos_rmse_3d_m"], 10.0 * m["ekf_pos_rmse_3d_m"])


if __name__ == "__main__":
    unittest.main()