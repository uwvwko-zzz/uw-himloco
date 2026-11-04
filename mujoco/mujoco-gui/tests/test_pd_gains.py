"""Check displayed gains against actual heterogeneous controller gains."""
import json
import shutil
import subprocess
import tempfile
import unittest
from urllib.request import Request, urlopen

from runtime_control.pd_gains import make_pd_gain_profile, pd_gain_rows, resolve_pd_gains, resolve_velocity_gains
from runtime_control.panel import RuntimeControlPanel


class PDGainTests(unittest.TestCase):
    def profile(self):
        profile = make_pd_gain_profile(['hip', 'thigh', 'calf'],
                                       [60, 60, 80], [2, 2, 2.5], 80, 2.5)
        profile['velocity_gains'] = [dict(label='wheel', kp=1.5, state_key='wheel_velocity_kp')]
        return profile

    def test_nonuniform_gains_follow_reference_scaling(self):
        rows = pd_gain_rows(self.profile(), dict(kp=40, kd=1.25))
        self.assertEqual([r['kp'] for r in rows], [30, 30, 40])
        self.assertEqual([r['kd'] for r in rows], [1, 1, 1.25])

    def test_uniform_gains_collapse_and_bad_profiles_fail(self):
        p = make_pd_gain_profile(['a', 'b'], [80, 80], [2, 2], 80, 2)
        self.assertEqual(len(p['rows']), 1)
        for kp, kd, ref in [([1], [2, 2], 80), ([1, float('nan')], [2, 2], 80),
                            ([1, 2], [2, 2], 0)]:
            with self.assertRaises(ValueError):
                make_pd_gain_profile(['a', 'b'], kp, kd, ref, 2)

    def test_overrides_reach_torques_and_restore_with_snapshot(self):
        import numpy as np
        import mujoco
        from runtime_control import PositionPDAdapter
        xml = '<mujoco><worldbody><body name="base"><freejoint/><geom type="sphere" size=".1" mass="1"/><body name="link" pos="0 0 .2"><joint name="motor_joint"/><geom type="sphere" size=".05" mass=".1"/></body></body></worldbody><actuator><motor name="motor" joint="motor_joint"/></actuator></mujoco>'
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        adapter = PositionPDAdapter(root_body_name='base', expected_dimensions=(8,7,1),
                                    joint_names=['motor_joint'], actuator_names=['motor'],
                                    default_positions=[0], kp=[10], kd=[1], action_scale=.1,
                                    torque_limits=[100], observation_builder=lambda *a,**kw:None).bind_and_validate(model)
        adapter.reset(model, data, {'simulation':{'initial_position':[0,0,0], 'initial_quaternion':[1,0,0,0]}})
        state = dict(kp=10,kd=1,torque_limit=100,motor_strength=1,motor_delay_ms=0)
        nominal=adapter.compute_control(model,data,np.array([1]),state)
        changed=adapter.compute_control(model,data,np.array([1]),dict(state,pd_kp_0=30))
        np.testing.assert_allclose(changed, nominal*3)
        p=self.profile();a,d=resolve_pd_gains(p,dict(kp=40,kd=1.25,pd_kp_0=90,pd_kd_0=4))
        self.assertEqual(a,[45,30,40]);self.assertEqual(d,[2,1,1.25])
        self.assertEqual(resolve_velocity_gains(p,dict(wheel_velocity_kp=2,pd_velocity_kp_0=3)),[4])
        with tempfile.TemporaryDirectory() as folder:
            panel=RuntimeControlPanel(dict(kp=80,kd=2.5),ui_config=dict(port=0,pd_gains=p),snapshot_path=folder+'/params.json')
            self.addCleanup(panel.close)
            panel._handle_post('/api/state',dict(pd_kp_0=90,pd_kd_0=4,pd_velocity_kp_0=3))
            panel.save_snapshot();panel.restore_nominal()
            self.assertEqual(panel.snapshot()['pd_kp_0'],60)
            panel.load_snapshot();self.assertEqual(panel.snapshot()['pd_kp_0'],90)
            self.assertEqual(panel.snapshot()['pd_velocity_kp_0'],3)

    @unittest.skipUnless(shutil.which('google-chrome'), 'Chrome is not installed')
    def test_browser_renders_actual_joint_gains_and_updates(self):
        panel = RuntimeControlPanel(dict(kp=80, kd=2.5, wheel_velocity_kp=1.5),
                                    ui_config=dict(host='127.0.0.1', port=0, pd_gains=self.profile()))
        self.addCleanup(panel.close)
        checks = '''<script>
try {
 function check(v,m){if(!v)throw Error(m)}
 updatePdGains({kp:80,kd:2.5,wheel_velocity_kp:1.5});
 const rows=document.querySelectorAll('#pdGainRows tr');
 check(rows.length===4,'row count');
 check(rows[0].children[3].textContent==='60','hip Kp');
 check(rows[2].children[4].textContent==='2.5','calf Kd');
 check(rows[3].children[4].textContent==='—','velocity has no position Kd');
 check(document.getElementById('control').textContent.includes('整体倍率'),'slider label');
 updatePdGains({kp:40,kd:1.25,wheel_velocity_kp:2});
 check(rows[0].children[3].textContent==='30','scaled hip Kp');
 check(rows[2].children[4].textContent==='1.25','scaled calf Kd');
 check(rows[3].children[3].textContent==='2','velocity Kp');
 document.getElementById('expandPdGains').click();
 check(document.getElementById('pdEditor').open,'expanded dialog');
 const hip=document.getElementById('pd_kp_0');hip.value=90;hip.oninput();
 check(rows[0].children[3].textContent==='45','individual slider affects displayed gain');
 check(rows[1].children[3].textContent==='30','other joint unchanged');
 const wheel=document.getElementById('pd_velocity_kp_0');wheel.value=3;wheel.oninput();
 check(rows[3].children[3].textContent==='4','velocity independent override and global factor');
 check(document.querySelectorAll('#pdGainRows input').length===7,'motor slider count');
 document.getElementById('pdEditor').close();
 document.body.setAttribute('data-pd-test','passed');
} catch(e) {document.body.setAttribute('data-pd-test',String(e))}
</script>'''
        panel.html += checks
        with tempfile.TemporaryDirectory(prefix='pd-browser-') as profile:
            result = subprocess.run([shutil.which('google-chrome'), '--headless', '--no-sandbox',
                                     '--disable-gpu', '--disable-dev-shm-usage', '--no-first-run',
                                     '--user-data-dir='+profile, '--dump-dom', '--timeout=5000', panel.url],
                                    capture_output=True, text=True, timeout=20)
        self.assertIn('data-pd-test="passed"', result.stdout, result.stdout[-2000:]+result.stderr[-500:])
        # HTTP updates are the same state the browser polls, including restoration.
        for state in [dict(kp=40, kd=1.25), dict(kp=80, kd=2.5)]:
            req = Request(panel.url+'/api/state', data=json.dumps(state).encode(),
                          headers={'Content-Type':'application/json'})
            with urlopen(req, timeout=2) as response:
                self.assertEqual(response.status, 200)
            current=json.loads(urlopen(panel.url+'/api/state', timeout=2).read())
            self.assertEqual(current['kp'], state['kp'])
            self.assertEqual(current['kd'], state['kd'])


if __name__ == '__main__':
    unittest.main()
