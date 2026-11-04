"""10f HIM policy in MuJoCo: batch validation, interactive viewer, or video."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'glfw' if '--gui' in sys.argv else 'egl')
import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


class OnnxPolicy:
    def __init__(self, path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name
        self.output = self.session.get_outputs()[0].name
        if self.session.get_inputs()[0].shape[-1] != 276 or self.session.get_outputs()[0].shape[-1] != 12:
            raise ValueError('Expected full HIM policy: 276 history inputs, 12 actions')

    def __call__(self, history):
        output = self.session.run([self.output],{self.input:history.numpy()})[0]
        return torch.from_numpy(output)


def load_policy(path):
    return OnnxPolicy(path) if path.suffix.lower() == '.onnx' else torch.jit.load(str(path),map_location='cpu').eval()


def load_config(policy_path):
    # 新模型优先用随模型导出的配置，旧模型沿用当前默认配置。
    sidecar = Path(policy_path).parent/'config.json'
    return json.loads((sidecar if sidecar.is_file() else HERE/'config.json').read_text())


def load_model(height):
    root = ET.parse(HERE / '10f.xml').getroot()
    root.find('compiler').set('meshdir', str(HERE.parents[1] / 'resources/robots/10f/meshes'))
    if height > 0:
        world = root.find('worldbody')
        # Match the actual 0.1m-discretized Isaac Gym forward staircase:
        # central landing edge 1.3m; 0.30m treads; nine risers.
        for step in range(9):
            top = (step + 1) * height
            ET.SubElement(world, 'geom', name='stair_' + str(step), type='box',
                          pos='{} 0 {}'.format(1.45 + step * 0.30, top / 2),
                          size='0.15 2 {}'.format(top / 2),
                          contype='1', conaffinity='2', rgba='0.55 0.60 0.68 1')
        ET.SubElement(world, 'geom', name='top_landing', type='box',
                      pos='6 0 {}'.format(9 * height / 2),
                      size='2 2 {}'.format(9 * height / 2),
                      contype='1', conaffinity='2', rgba='0.55 0.60 0.68 1')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Simulation:
    def __init__(self, height, policy, config, seed, noise=False):
        self.model = load_model(height)
        self.data = mujoco.MjData(self.model)
        self.policy, self.cfg = policy, config
        self.height, self.noise = height, noise
        self.rng = np.random.default_rng(seed)
        self.ids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                             for name in config['joint_names']])
        if np.any(self.ids < 0):
            raise ValueError('Joint name missing')
        self.qadr = self.model.jnt_qposadr[self.ids]
        self.vadr = self.model.jnt_dofadr[self.ids]
        self.aids = np.array([np.flatnonzero(self.model.actuator_trnid[:, 0] == j)[0] for j in self.ids])
        self.limits = self.model.actuator_ctrlrange[self.aids]
        self.default = np.array(config['default_angles'])
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'BASE')
        self.history = np.zeros(276, dtype=np.float32)
        self.action = np.zeros(12, dtype=np.float32)
        self.effort_torques = []
        self.effort_targets = []
        self.effort_joint_offsets = []
        self.collect_effort = False
        self.data.qpos[:3] = [0, self.rng.uniform(-0.2, 0.2), 0.42]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        initial = self.default * self.rng.uniform(0.8, 1.2, 12)
        self.data.qpos[self.qadr] = np.clip(initial, self.model.jnt_range[self.ids, 0],
                                           self.model.jnt_range[self.ids, 1])
        mujoco.mj_forward(self.model, self.data)
        self.start = self.data.qpos[:3].copy()
        self.push_obs()

    def gravity(self):
        rotation = self.data.xmat[self.base].reshape(3, 3)
        return rotation.T @ np.array([0., 0., -1.])

    def push_obs(self):
        scales = self.cfg['obs_scales']
        gyro = self.data.sensor('Body_Gyro').data.copy()
        height_min, height_max = self.cfg['height_range']
        normalized_height = (self.cfg['height_command'] - (height_min + height_max) / 2) / ((height_max-height_min) / 2)
        rotation = self.data.xmat[self.base].reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        error = (self.cfg['heading_target'] - heading + np.pi) % (2*np.pi) - np.pi
        yaw_command = np.clip(0.5 * error, -2., 2.) if self.cfg['heading_command'] else 0.
        obs = np.concatenate(([self.cfg.get('command_x', 0.6) * scales['lin_vel'], 0., yaw_command * scales['ang_vel']],
                              gyro * scales['ang_vel'], self.gravity(),
                              (self.data.qpos[self.qadr] - self.default) * scales['dof_pos'],
                              self.data.qvel[self.vadr] * scales['dof_vel'],
                              self.action, [normalized_height])).astype(np.float32)
        if self.noise:
            magnitude = np.concatenate((np.zeros(3), np.full(3, 0.3*1.3*0.25),
                                        np.full(3, 0.1*1.3), np.full(12, 0.02*1.3),
                                        np.full(12, 1.5*1.3*0.05), np.zeros(13)))
            obs += self.rng.uniform(-1, 1, 46) * magnitude
        self.history[46:] = self.history[:-46].copy()
        self.history[:46] = obs
        np.clip(self.history, -100, 100, out=self.history)

    def step(self):
        with torch.inference_mode():
            self.action = self.policy(torch.from_numpy(self.history[None])).numpy()[0]
        self.action = np.clip(self.action, -self.cfg['clip_actions'], self.cfg['clip_actions'])
        target = self.default + self.action * self.cfg['action_scale']
        if self.collect_effort:
            self.effort_targets.append((target-self.default).copy())
        for _ in range(self.cfg['decimation']):
            torque = self.cfg['kp'] * (target - self.data.qpos[self.qadr]) - self.cfg['kd'] * self.data.qvel[self.vadr]
            self.data.ctrl[self.aids] = np.clip(torque, self.limits[:, 0], self.limits[:, 1])
            if self.collect_effort:
                self.effort_torques.append(self.data.ctrl[self.aids].copy())
                self.effort_joint_offsets.append((self.data.qpos[self.qadr]-self.default).copy())
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.push_obs()

    def effort_metrics(self):
        """All physics substeps, not just the last torque of each policy tick."""
        torque = np.asarray(self.effort_torques)
        target = np.asarray(self.effort_targets)
        joint = np.asarray(self.effort_joint_offsets)
        if not torque.size:
            return {}
        return {
            'torque_abs_mean_nm': float(np.abs(torque).mean()),
            'torque_rms_nm': float(np.sqrt(np.square(torque).mean())),
            'torque_abs_p95_nm': float(np.percentile(np.abs(torque), 95)),
            'torque_peak_nm': float(np.abs(torque).max()),
            'torque_saturation_joint_fraction': float((np.abs(torque) >= .99*self.limits[:, 1]).mean()),
            'target_offset_rms_rad': float(np.sqrt(np.square(target).mean())),
            'target_offset_abs_p95_rad': float(np.percentile(np.abs(target), 95)),
            'joint_offset_rms_rad': float(np.sqrt(np.square(joint).mean())),
            'joint_offset_abs_p95_rad': float(np.percentile(np.abs(joint), 95)),
        }

    def failed(self):
        if not np.isfinite(self.data.qpos).all() or self.gravity()[2] > -0.2:
            return True
        force = np.zeros(6)
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            if self.base in self.model.geom_bodyid[[contact.geom1, contact.geom2]]:
                mujoco.mj_contactForce(self.model, self.data, contact_id, force)
                if np.linalg.norm(force[:3]) > 1.:
                    return True
        return False

    def success(self):
        delta = self.data.qpos[:3] - self.start
        required_risers = 9 if self.cfg.get('goal_distance_m', 2.8) >= 4.2 else 4
        return bool(delta[0] >= self.cfg.get('goal_distance_m', 2.8) and abs(delta[1]) < 0.75 and
                    (self.height == 0 or delta[2] >= required_risers*self.height-0.12) and
                    np.linalg.norm(self.gravity()[:2]) < 0.5)


def trial(sim, video=None, viewer=False):
    sim.collect_effort = True
    renderer, writer, window = None, None, None
    if video:
        import imageio_ffmpeg
        renderer = mujoco.Renderer(sim.model, height=540, width=960)
        writer = imageio_ffmpeg.write_frames(str(video), (960, 540), fps=25,
                                            codec='libx264', macro_block_size=1,
                                            output_params=['-crf', '20'])
        writer.send(None)
    if viewer:
        from mujoco import viewer as mjviewer
        window = mjviewer.launch_passive(sim.model, sim.data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 3.4, -90, -18
    peak_dx, peak_dz, passed, fallen = 0., 0., False, False
    trajectory = []
    try:
        for step in range(int(sim.cfg.get('duration_s', 10.) / (sim.cfg['sim_dt'] * sim.cfg['decimation']))):
            wall_start = time.monotonic()
            sim.step()
            delta = sim.data.qpos[:3] - sim.start
            peak_dx, peak_dz = max(peak_dx, delta[0]), max(peak_dz, delta[2])
            fallen = sim.failed()
            passed |= sim.success() and not fallen
            trajectory.append([float(sim.data.time), *sim.data.qpos[:3].tolist(), *sim.gravity().tolist()])
            camera.lookat[:] = sim.data.qpos[:3] + np.array([0.4, 0., 0.])
            if renderer and step % 2 == 0:
                renderer.update_scene(sim.data, camera)
                writer.send(renderer.render())
            if window:
                window.cam.lookat[:] = camera.lookat
                window.cam.distance, window.cam.azimuth, window.cam.elevation = camera.distance, camera.azimuth, camera.elevation
                window.sync()
                if not window.is_running():
                    break
                time.sleep(max(0., 0.02 - (time.monotonic() - wall_start)))
            if fallen or (passed and not video and not viewer) or ((video or viewer) and delta[0] >= max(3.7,sim.cfg.get('goal_distance_m',2.8))):
                break
    finally:
        if writer:
            writer.close()
        if renderer:
            renderer.close()
        if window:
            window.close()
    return {'success': passed and not fallen, 'fall': bool(fallen),
            'duration_s': float(sim.data.time), 'peak_forward_m': float(peak_dx),
            'peak_ascent_m': float(peak_dz), 'effort': sim.effort_metrics()}, trajectory


def main():
    if '--gui' in sys.argv[1:]:
        from play_gui import main as gui_main
        return gui_main(sys.argv[1:])
    parser = argparse.ArgumentParser()
    parser.add_argument('--heights', type=float, nargs='+', default=[0., 0.05, 0.10, 0.15, 0.20])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--trials', type=int, default=16, help='Trials per seed and height')
    parser.add_argument('--trial-start', type=int, default=0)
    parser.add_argument('--goal-distance', type=float, default=2.8)
    parser.add_argument('--noise', action='store_true')
    parser.add_argument('--gui', action='store_true', help='Interactive browser controls (use --gui --help for options)')
    parser.add_argument('--policy', '--onnx', dest='policy', type=Path,
                        default=HERE / 'policies/policy_5000.pt',
                        help='Path to an ONNX or TorchScript policy (--onnx is an alias)')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--output', type=Path, default=HERE / 'results/validation.json')
    args = parser.parse_args()
    if (args.video or args.viewer) and (len(args.heights) != 1 or len(args.seeds) != 1 or args.trials != 1):
        parser.error('Video/viewer requires one height, one seed, and --trials 1')
    torch.set_num_threads(1)
    config = load_config(args.policy)
    config['goal_distance_m'] = args.goal_distance
    policy = load_policy(args.policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for height in args.heights:
        for seed in args.seeds:
            for index in range(args.trial_start, args.trial_start + args.trials):
                sim = Simulation(height, policy, config, seed*10000+index, args.noise)
                result, trajectory = trial(sim, args.video, args.viewer)
                rows.append({'step_height_m': height, 'seed': seed, 'trial': index, **result})
                print(json.dumps(rows[-1]), flush=True)
                if args.video:
                    args.video.with_suffix('.trajectory.json').write_text(json.dumps(trajectory))
    summaries = []
    for height in args.heights:
        group = [r for r in rows if r['step_height_m'] == height]
        summaries.append({'step_height_m': height, 'trials': len(group),
                          'successes': sum(r['success'] for r in group),
                          'falls': sum(r['fall'] for r in group),
                          'success_rate': sum(r['success'] for r in group) / len(group)})
    report = {'engine': 'MuJoCo', 'mujoco_version': mujoco.__version__,
              'policy': str(args.policy),
              'inference_backend': 'ONNX Runtime CPU' if args.policy.suffix.lower() == '.onnx' else 'TorchScript CPU',
              'policy_sha256': hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              'sensor_noise': args.noise, 'domain_randomization': False,
              'heading_command': config['heading_command'],
              'command_x_m_s': config.get('command_x',0.6),
              'goal_distance_m': args.goal_distance,
              'deadline_s': config.get('duration_s',10.),
              'kp': config['kp'], 'kd': config['kd'],
              'sim_dt': config['sim_dt'], 'control_dt': config['sim_dt']*config['decimation'],
              'criterion': '{}m forward, >={} risers minus 0.12m ascent, lateral <0.75m, upright, no fall'.format(args.goal_distance,9 if args.goal_distance >= 4.2 else 4),
              'summary': summaries, 'trials': rows}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
