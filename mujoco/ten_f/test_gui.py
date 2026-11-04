"""10f GUI contracts: commands, history/reset, PD limits, browser controls."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from urllib.request import Request, urlopen

import numpy as np
from play_gui import HERE, TenFAdapter, GuiPlayer, gui_config, make_maps
from runtime_control import RuntimeScene


class GuiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = json.loads((HERE/'config.json').read_text())
        self.maps,self.labels = make_maps(self.directory.name)

    def scene(self, gui=False):
        args = SimpleNamespace(headless=not gui,gui_port=0,no_open_browser=True,map='flat')
        runtime_config = gui_config(self.config,self.labels,args)
        scene = RuntimeScene.for_adapter(TenFAdapter(self.config),HERE/'10f.xml',self.maps,runtime_config).open()
        self.addCleanup(scene.close)
        player = GuiPlayer(scene,HERE/'policies/v2/policy_5000.onnx',self.config)
        player.step()  # Activate the initial map and consume its reset.
        return scene,player

    def test_manual_yaw_strafe_height_and_training_joint_mapping(self):
        scene,player = self.scene()
        scene.adapter.reset(scene.model,scene.data,scene.runtime.config)
        history = scene.adapter.build_observation(scene.model,scene.data,[.6,-.1,.4,.41])
        self.assertEqual(history.shape,(1,276))
        np.testing.assert_allclose(history[0,:3],[1.2,-.2,.1],atol=1e-6)
        np.testing.assert_allclose(history[0,6:9],[0,0,-1],atol=1e-6)
        np.testing.assert_allclose(history[0,9:21],0.,atol=1e-6)
        self.assertAlmostEqual(float(history[0,45]),1.,places=5)
        np.testing.assert_array_equal(scene.model.actuator_trnid[scene.adapter.actuator_ids,0],
                                      [scene.model.joint(n).id for n in self.config['joint_names']])

    def test_reset_clears_policy_state_and_nominal_torque_limits(self):
        scene,player = self.scene()
        for _ in range(8):
            player.step([.6,0.,0.,.39])
        self.assertGreater(np.linalg.norm(scene.adapter.history),0)
        player.reset()
        np.testing.assert_array_equal(scene.adapter.history,0.)
        np.testing.assert_array_equal(scene.adapter.last_action,0.)
        np.testing.assert_array_equal(player.action,0.)
        np.testing.assert_array_equal(scene.data.ctrl,0.)
        self.assertEqual(scene.data.time,0.)
        state = scene.runtime._initial_state()
        scene.adapter.apply_control(scene.model,scene.data,np.full(12,100.),state)
        np.testing.assert_array_equal(scene.adapter.effective_limits,[120.,120.,240.]*4)
        self.assertTrue(np.all(np.abs(scene.data.ctrl[scene.adapter.actuator_ids])<=scene.adapter.effective_limits))

    def test_zero_walk_stop_and_turn_use_unmodified_rl_actions_and_nominal_pd(self):
        scene,player = self.scene()
        records = []
        original = player.policy

        class RecordingPolicy:
            def run(self, outputs, inputs):
                result = original.run(outputs,inputs)
                records.append((inputs[player.input].copy(),result[0].copy()))
                return result

        player.policy = RecordingPolicy()
        for command in ([0.,0.,0.,.39],[1.,0.,0.,.39],[0.,0.,0.,.39],
                        [0.,0.,.4,.39],[-.5,.1,0.,.39],[0.,0.,0.,.39]):
            before = len(records)
            for _ in range(4):player.step(command)
            self.assertEqual(len(records),before+1)
            observation,raw = records[-1]
            np.testing.assert_allclose(observation[0,:3],np.array(command[:3])*[2.,2.,.25],atol=1e-6)
            np.testing.assert_array_equal(player.action,np.clip(raw[0],-self.config['clip_actions'],self.config['clip_actions']))
            state = scene.runtime._initial_state()
            control = scene.adapter.compute_control(scene.model,scene.data,player.action,state)
            target = scene.adapter.default_positions+self.config['action_scale']*player.action
            expected = self.config['kp']*(target-scene.data.qpos[scene.adapter.qpos_adr])-self.config['kd']*scene.data.qvel[scene.adapter.qvel_adr]
            np.testing.assert_allclose(control,np.clip(expected,-scene.adapter.nominal_limits,scene.adapter.nominal_limits),atol=1e-6)
            if np.max(np.abs(command[:3]))==0:
                self.assertGreater(np.linalg.norm(player.action),.1)

    def test_http_keys_stop_pause_reset_and_map_switch(self):
        scene,player = self.scene(gui=True)
        base = scene.runtime.panel.url

        def post(path, value):
            with urlopen(Request(base+path,data=json.dumps(value).encode(),
                                  headers={'Content-Type':'application/json'}),timeout=5) as response:
                self.assertEqual(response.status,200)

        self.assertEqual(scene.runtime.panel.snapshot()['linear_x'],1.)
        for key,expected in [('w',[2.,0,0]),('s',[-2.,0,0]),('a',[0,.2,0]),
                              ('d',[0,-.2,0]),('q',[0,0,.1]),('e',[0,0,-.1])]:
            post('/api/key',{'key':key,'pressed':True})
            for _ in range(4):player.step()
            np.testing.assert_allclose(scene.adapter.history[:3],expected,atol=1e-6)
            post('/api/key',{'key':key,'pressed':False})
        post('/api/key',{'key':'w','pressed':True})
        post('/api/action',{'action':'stop_key'})
        for _ in range(4):player.step()
        np.testing.assert_array_equal(player.command[:3],0.)
        self.assertEqual(scene.runtime.panel.snapshot()['linear_x'],1.)
        post('/api/action',{'action':'pause'})
        before = scene.data.time
        player.step(); player.step()
        self.assertTrue(player.paused)
        self.assertEqual(scene.data.time,before)
        post('/api/action',{'action':'pause'});player.step()
        self.assertGreater(scene.data.time,before)
        post('/api/action',{'action':'reset_key'});player.step()
        self.assertLess(scene.data.time,.01)
        post('/api/map',{'map':'stairs_20cm'});player.step()
        self.assertEqual(scene.runtime.maps.active_map,'stairs_20cm')
        self.assertLess(scene.data.time,.01)
        ids = scene.runtime.maps.groups['stairs_20cm']['ids']
        self.assertTrue(np.all(scene.model.geom_contype[ids]==1))
        self.assertTrue(np.all(scene.model.geom_conaffinity[ids]==2))
        self.assertTrue(np.all(scene.model.geom_contype[scene.runtime.maps.groups['flat']['ids']]==0))


if __name__ == '__main__':
    unittest.main()
