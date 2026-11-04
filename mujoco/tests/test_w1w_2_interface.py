"""CPU checks for the W1W HIMLoco interface and MuJoCo model."""
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w1w_2"))
from play_gui import (ActorObservation, DEFAULT_Q, DEFAULT_HEIGHT, JOINTS, WHEELS,
                      control_torques, prepare_robot, inverse_rotate, ASSET_DIR,
                      Player, flat_map, compose_scene)


class InterfaceTests(unittest.TestCase):
    def test_history_and_wheel_angles(self):
        obs = ActorObservation()
        q = DEFAULT_Q.copy()
        q[WHEELS] = 1000
        first = obs.build([.5, -.2, .8, .45], [1, 2, 3], [1, 0, 0, 0], q,
                          np.arange(16), np.arange(16)/10)
        np.testing.assert_allclose(first[0, :9], [1, -.4, .2, .25, .5, .75, 0, 0, -1])
        np.testing.assert_array_equal(first[0, 9:25], 0)
        np.testing.assert_allclose(first[0, 25:41], np.arange(16)*.05)
        np.testing.assert_allclose(first[0, 41:57], np.arange(16)/10)
        self.assertAlmostEqual(float(first[0, 57]), -.06/.11, places=6)
        np.testing.assert_array_equal(first[0, 58:], 0)
        second = obs.build([0, 0, 0, .62], [0, 0, 0], [1, 0, 0, 0], DEFAULT_Q,
                           np.zeros(16), np.zeros(16))
        np.testing.assert_array_equal(second[0, 58:116], first[0, :58])
        obs.reset()
        np.testing.assert_array_equal(obs.history, 0)

    def test_rotation_and_wheel_control(self):
        s = np.sqrt(.5)
        np.testing.assert_allclose(inverse_rotate([s, s, 0, 0], [0, 0, -1]),
                                   [0, -1, 0], atol=1e-7)
        limits = np.tile([120., 120., 175.38, 28.68], 4)
        torque = control_torques(np.ones(16), DEFAULT_Q, np.zeros(16), limits)
        np.testing.assert_allclose(torque[WHEELS], [-2.25, 2.25, -2.25, 2.25])
        np.testing.assert_allclose(torque[[0, 1, 2]], [20, 20, 20])
        clipped = control_torques(np.ones(16)*1e6, DEFAULT_Q, np.zeros(16), limits)
        np.testing.assert_allclose(np.abs(clipped), limits)

    def test_individual_motor_gains_change_only_selected_torques(self):
        from runtime_control.pd_gains import resolve_pd_gains, resolve_velocity_gains
        from play_gui import PD_PROFILE
        limits = np.tile([120., 120., 175.38, 28.68], 4)
        action = np.full(16, .1)
        velocity = np.full(16, .2)
        baseline = control_torques(action, DEFAULT_Q, velocity, limits)
        state = dict(kp=80., kd=2., pd_kp_0=120., pd_kd_1=4., pd_velocity_kp_2=3.)
        kp, kd = resolve_pd_gains(PD_PROFILE, state)
        edited = control_torques(action, DEFAULT_Q, velocity, limits,
                                 kp=np.asarray(kp), kd=np.asarray(kd),
                                 wheel_velocity_kp=np.asarray(resolve_velocity_gains(PD_PROFILE, state)))
        np.testing.assert_array_equal(np.flatnonzero(np.abs(edited-baseline)>1e-8), [0,1,11])
        self.assertAlmostEqual(edited[0]-baseline[0], 40.*.025)
        self.assertAlmostEqual(edited[1]-baseline[1], -2.*.2)
        self.assertAlmostEqual(edited[11], baseline[11]*2)

    def test_urdf_mass_collision_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"robot.xml"
            effort = prepare_robot(path)
            model = mujoco.MjModel.from_xml_path(str(path))
            urdf = ET.parse(ASSET_DIR/"urdf/w1w_urdf1.urdf").getroot()
            self.assertEqual((model.nq, model.nv, model.nu), (23, 22, 16))
            self.assertEqual(tuple(model.joint(i).name for i in range(1,17)), JOINTS)
            mass = sum(float(v.get("value")) for v in urdf.findall("link/inertial/mass"))
            # MjSpec.to_xml serializes six significant digits.
            np.testing.assert_allclose(model.body_mass.sum(), mass, rtol=5e-6)
            np.testing.assert_allclose(effort, np.tile([120, 120, 175.38, 28.68], 4))
            collisions = model.geom_contype != 0
            self.assertEqual(int(collisions.sum()), 17)
            np.testing.assert_array_equal(model.geom_contype[collisions], 2)
            np.testing.assert_array_equal(model.geom_conaffinity[collisions], 1)
            np.testing.assert_array_equal(model.geom_group[collisions], 3)

    def test_reset_clears_policy_history_and_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            prepare_robot(path/"robot.xml")
            scene = compose_scene(path/"robot.xml", {"flat": flat_map(path/"flat.xml")},
                                  path/"scene.xml", robot_body_name="base")
            p = Player(mujoco.MjModel.from_xml_path(str(scene)), None, (0,0,.48,.3))
            # An asymmetric inertia rotates BODY axes relative to the link.
            # Ensure the actual actor receives link-frame angular velocity.
            p.data.qvel[p.root_dof+3:p.root_dof+6] = [.1, .2, .3]
            mujoco.mj_forward(p.model, p.data)
            p.step([0,0,0,DEFAULT_HEIGHT])
            np.testing.assert_allclose(p.obs.history[0, 3:6], [.025,.05,.075], atol=1e-6)
            p.reset()
            for _ in range(20):
                p.step([0,0,0,DEFAULT_HEIGHT])
            p.last_action[:] = 3
            p.reset()
            np.testing.assert_array_equal(p.obs.history, 0)
            np.testing.assert_array_equal(p.last_action, 0)
            np.testing.assert_array_equal(p.data.qvel, 0)
            np.testing.assert_allclose(p.data.qpos[p.qpos_ids], DEFAULT_Q)


if __name__ == "__main__":
    unittest.main()
