"""Measure full-RL standing, strafe, yaw, speed and walk-to-stop transitions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from sim2sim import HERE, Simulation, load_policy, load_config


class CommandSimulation(Simulation):
    def __init__(self, policy, config, seed, command):
        self.command = np.array(command, dtype=np.float32)
        super().__init__(0., policy, config, seed)

    def push_obs(self):
        super().push_obs()
        scales = self.cfg['obs_scales']
        self.history[:3] = self.command*[scales['lin_vel'], scales['lin_vel'], scales['ang_vel']]


def evaluate(policy_path, seeds, extended=False):
    torch.set_num_threads(1)
    policy = load_policy(policy_path)
    config = load_config(policy_path)
    config['heading_command'] = False
    cases = {'stand': [0., 0., 0.], 'left_slow': [0., .1, 0.],
             'right_slow': [0., -.1, 0.], 'left': [0., .25, 0.],
             'right': [0., -.25, 0.], 'forward': [.6, 0., 0.],
             'fast_forward': [1.2, 0., 0.], 'yaw_left': [0., 0., .4],
             'yaw_right': [0., 0., -.4], 'walk_stop': [0., 0., 0.],
             'stand_walk': [1., 0., 0.]}
    if extended:
        cases.update(backward=[-.6,0.,0.], forward_slow=[.1,0.,0.],
                     left_fast=[0.,1.,0.], right_fast=[0.,-1.,0.],
                     diagonal_left=[.4,.3,0.], diagonal_right=[.4,-.3,0.],
                     moving_turn=[.4,.2,.4])
    rows = []
    for name, command in cases.items():
        for seed in seeds:
            initial = [.6, 0., 0.] if name == 'walk_stop' else command
            if name == 'stand_walk':
                initial = [0., 0., 0.]
            sim = CommandSimulation(policy, config, seed, initial)
            samples, foot_heights, support_samples, base_heights, joint_errors = [], [], [], [], []
            fallen = False
            full_run_heights, transition_heights = [], []
            foot_geoms = [mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, foot+'_geom_1')
                          for foot in ('LF_FOOT2', 'RF_FOOT2', 'LB_FOOT2', 'RB_FOOT2')]
            if min(foot_geoms) < 0:
                raise ValueError('Missing 10f foot collision sphere')
            for step in range(round(8./(config['sim_dt']*config['decimation']))):
                if name == 'stand_walk' and sim.data.time >= 2.:
                    sim.command[:] = command
                    scales = config['obs_scales']
                    sim.history[:3] = sim.command*[scales['lin_vel'], scales['lin_vel'], scales['ang_vel']]
                if name == 'walk_stop' and sim.data.time >= 4.:
                    sim.command[:] = command
                    # Update the newest command without inserting a spurious
                    # extra frame in the observation history.
                    sim.history[:3] = 0.
                sim.step()
                clearance = sim.data.geom_xpos[foot_geoms, 2]-sim.model.geom_size[foot_geoms, 0]
                peak_clearance = float(np.maximum(clearance, 0.).max())
                full_run_heights.append(peak_clearance)
                if (name == 'stand_walk' and sim.data.time >= 2.) or (name == 'walk_stop' and sim.data.time >= 4.):
                    transition_heights.append(peak_clearance)
                if sim.failed() or sim.data.qpos[2] < .2:
                    fallen = True
                    break
                if sim.data.time >= 6.:
                    # This evaluator uses a flat floor at world z=0.
                    clearance = sim.data.geom_xpos[foot_geoms, 2]-sim.model.geom_size[foot_geoms, 0]
                    foot_heights.append(float(np.maximum(clearance, 0.).max()))
                    rotation = sim.data.xmat[sim.base].reshape(3, 3)
                    body_velocity = rotation.T@sim.data.qvel[:3]
                    # MuJoCo free-joint angular qvel is expressed locally.
                    errors = np.abs(sim.data.qpos[sim.qadr]-sim.default)*180/np.pi
                    joint_errors.append(errors)
                    base_heights.append(float(sim.data.qpos[2]))
                    forces = np.zeros(4)
                    for contact_id in range(sim.data.ncon):
                        contact = sim.data.contact[contact_id]
                        for foot_index, geom in enumerate(foot_geoms):
                            if geom in (contact.geom1, contact.geom2):
                                wrench = np.zeros(6)
                                mujoco.mj_contactForce(sim.model, sim.data, contact_id, wrench)
                                forces[foot_index] += abs((contact.frame.reshape(3, 3).T@wrench[:3])[2])
                    support_samples.append(float(np.all(forces > 5.)))
                    samples.append([body_velocity[0], body_velocity[1], sim.data.qvel[5],
                                    errors.mean(), errors.max()])
            metrics = np.mean(samples, axis=0) if samples else np.full(5, np.inf)
            tolerance = np.maximum(.04, np.abs(command)*.15)
            passed = not fallen and bool(np.all(np.abs(metrics[:3]-command) <= tolerance))
            if name in ('stand', 'walk_stop'):
                passed &= bool(metrics[3] <= 3. and metrics[4] <= 8.)
                passed &= bool(support_samples and np.mean(support_samples) >= .95)
            rows.append({'case': name, 'seed': seed, 'command': command,
                         'fell': fallen, 'passed': bool(passed),
                         'all_four_support_fraction': float(np.mean(support_samples)) if support_samples else None,
                         'mean_base_height_m': float(np.mean(base_heights)) if base_heights else None,
                         'mean_joint_errors_deg': np.mean(joint_errors, axis=0).tolist() if joint_errors else None,
                         'passed_flat_clearance': bool(not fallen and foot_heights and max(foot_heights) <= .10
                                                       and (not transition_heights or max(transition_heights) <= .10)),
                         'full_run_peak_foot_clearance_m': max(full_run_heights) if full_run_heights else None,
                         'transition_peak_foot_clearance_m': max(transition_heights) if transition_heights else None,
                         'flat_peak_foot_clearance_m': max(foot_heights) if foot_heights else None,
                         'flat_p95_foot_clearance_m': float(np.percentile(foot_heights, 95)) if foot_heights else None,
                         'mean_vx_vy_yaw_joint_error_deg_max_joint_error_deg':
                         [float(v) if np.isfinite(v) else None for v in metrics]})
    return {'policy': str(policy_path), 'policy_sha256': hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            'seeds': seeds, 'duration_s': 8., 'measurement_window_s': [6., 8.],
            'transition_windows_s': {'stand_walk': [2., 8.], 'walk_stop': [4., 8.]},
            'velocity_tolerance': 'max(0.04, 15% of commanded component)',
            'standing_mean_joint_error_limit_deg': 3., 'standing_max_joint_error_limit_deg': 8.,
            'standing_all_four_support_fraction_limit': .95,
            'flat_foot_clearance_limit_m': .10,  # 8cm 训练阈值 + 2cm 验收余量。
            'passed_flat_clearance_gate': all(r['passed_flat_clearance'] for r in rows),
            'passed_command_gate': all(r['passed'] for r in rows), 'trials': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[10000, 10001, 10002])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    report = evaluate(args.onnx.resolve(), args.seeds, args.extended)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed_command_gate': report['passed_command_gate'],
                      'passed_trials': sum(r['passed'] for r in report['trials']),
                      'trials': len(report['trials']), 'report': str(args.output)}))
