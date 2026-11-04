"""Regression checks for the simulator-to-policy coordinate conventions."""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np
import torch
from sim2sim import HERE, Simulation, OnnxPolicy


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads((HERE / 'config.json').read_text())
        policy = torch.jit.load(str(HERE / 'policies/policy_5000.pt'))
        self.sim = Simulation(0., policy, self.config, 1)

    def test_yaw_frame_and_heading_command(self):
        sim = self.sim
        sim.data.qpos[3:7] = [np.sqrt(0.5), 0., 0., np.sqrt(0.5)]
        sim.data.qpos[sim.qadr] = sim.default
        sim.data.qvel[:] = 0.
        mujoco.mj_forward(sim.model, sim.data)
        sim.push_obs()
        np.testing.assert_allclose(sim.history[:3], [1.2, 0., -np.pi/16], atol=1e-6)
        np.testing.assert_allclose(sim.history[6:9], [0., 0., -1.], atol=1e-6)
        np.testing.assert_allclose(sim.history[9:21], 0., atol=1e-6)
        self.assertAlmostEqual(float(sim.history[45]), 0., places=6)

    def test_local_gyro_and_roll_gravity(self):
        sim = self.sim
        sim.data.qpos[3:7] = [np.sqrt(0.5), np.sqrt(0.5), 0., 0.]
        sim.data.qvel[:] = 0.
        sim.data.qvel[3:6] = [0.1, 0.2, 0.3]
        mujoco.mj_forward(sim.model, sim.data)
        sim.push_obs()
        np.testing.assert_allclose(sim.history[3:6], np.array([0.1, 0.2, 0.3])*0.25, atol=1e-6)
        np.testing.assert_allclose(sim.history[6:9], [0., -1., 0.], atol=1e-6)

    def test_history_previous_action_and_named_joint_mapping(self):
        sim = self.sim
        previous = sim.history[:46].copy()
        sim.action = np.linspace(-1., 1., 12, dtype=np.float32)
        sim.data.qpos[sim.qadr] = sim.default + np.arange(12)*0.01
        sim.data.qvel[sim.vadr] = np.arange(12)*0.1
        mujoco.mj_forward(sim.model, sim.data)
        sim.push_obs()
        np.testing.assert_allclose(sim.history[46:92], previous)
        np.testing.assert_allclose(sim.history[9:21], np.arange(12)*0.01, atol=1e-6)
        np.testing.assert_allclose(sim.history[21:33], np.arange(12)*0.005, atol=1e-6)
        np.testing.assert_allclose(sim.history[33:45], sim.action)
        np.testing.assert_array_equal(sim.model.actuator_trnid[sim.aids, 0], sim.ids)

    def test_top_landing_goal_requires_all_nine_risers(self):
        sim = self.sim
        sim.cfg['goal_distance_m'] = 4.5
        sim.height = 0.2
        sim.data.qpos[0] = sim.start[0]+4.51
        sim.data.qpos[2] = sim.start[2]+4*sim.height
        mujoco.mj_forward(sim.model,sim.data)
        self.assertFalse(sim.success())
        sim.data.qpos[2] = sim.start[2]+9*sim.height
        mujoco.mj_forward(sim.model,sim.data)
        self.assertTrue(sim.success())

    def test_onnx_matches_torchscript_with_dynamic_batch_and_live_history(self):
        onnx = OnnxPolicy(HERE/'policies/policy_5000.onnx')
        torch.manual_seed(42)
        for history in (torch.zeros(1,276), torch.randn(32,276)):
            with torch.inference_mode():
                reference = self.sim.policy(history).numpy()
            np.testing.assert_allclose(onnx(history).numpy(),reference,atol=1e-5,rtol=1e-5)
        for _ in range(30):
            history = torch.from_numpy(self.sim.history[None].copy())
            with torch.inference_mode():
                reference = self.sim.policy(history).numpy()
            np.testing.assert_allclose(onnx(history).numpy(),reference,atol=1e-5,rtol=1e-5)
            self.sim.step()


if __name__ == '__main__':
    unittest.main()
