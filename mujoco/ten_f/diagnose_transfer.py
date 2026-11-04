"""Controlled v1 transfer experiments, with foot/terrain contact telemetry."""
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from mujoco.ten_f.sim2sim import HERE, Simulation


def run_case(config, policy, seed, overrides, detailed=False):
    config = dict(config, goal_distance_m=3.7, duration_s=15., **overrides.get('config', {}))
    sim = Simulation(0.20, policy, config, seed)
    if 'friction' in overrides:
        sim.model.geom_friction[:, 0] = overrides['friction']
    if 'dt' in overrides:
        sim.model.opt.timestep = overrides['dt']
    foot_ids = [mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in ['LF_FOOT2', 'RF_FOOT2', 'LB_FOOT2', 'RB_FOOT2']]
    rows, stalled, foot_wall, contact_samples, saturation = [], 0, 0, 0, 0
    for step in range(750):
        sim.step()
        delta = sim.data.qpos[:3] - sim.start
        wall = np.zeros(4)
        support = np.zeros(4)
        for ci in range(sim.data.ncon):
            contact = sim.data.contact[ci]
            bodies = sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
            for i, foot in enumerate(foot_ids):
                if foot in bodies:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(sim.model, sim.data, ci, force)
                    normal = np.array(contact.frame[:3])
                    if abs(normal[2]) < 0.5:
                        wall[i] += abs(force[0])
                    else:
                        support[i] += abs(force[0])
        saturation += np.count_nonzero(np.abs(sim.data.ctrl[sim.aids]) >= 0.99*sim.limits[:, 1])
        if delta[0] > 1.:
            contact_samples += 1
            foot_wall += int(np.any(wall > 5.))
            stalled += int(abs(sim.data.qvel[0]) < 0.08)
        rotation = sim.data.xmat[sim.base].reshape(3, 3)
        pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0]))
        rows.append({'t': float(sim.data.time), 'x': float(delta[0]), 'z': float(delta[2]),
                     'vx': float(sim.data.qvel[0]), 'pitch_deg': float(np.degrees(pitch)),
                     'foot_wall_force_N': wall.tolist(), 'foot_support_force_N': support.tolist(),
                     'feet_z_m': sim.data.xpos[foot_ids, 2].tolist(),
                     'feet_x_m': sim.data.xpos[foot_ids, 0].tolist(),
                     'torque_Nm': sim.data.ctrl[sim.aids].tolist()})
        failed = sim.failed()
        if failed or sim.success():
            break
    result = {'seed': seed, 'success': bool(sim.success() and not failed),
              'fall': bool(failed), 'final_x_m': float(delta[0]),
              'wall_contact_fraction_on_stairs': foot_wall/max(1, contact_samples),
              'stall_fraction_on_stairs': stalled/max(1, contact_samples),
              'torque_saturation_fraction': saturation/(len(rows)*12),
              'max_pitch_deg': max(abs(r['pitch_deg']) for r in rows)}
    return result, rows if detailed else None


if __name__ == '__main__':
    torch.set_num_threads(1)
    config = json.loads((HERE/'config.json').read_text())
    policy = torch.jit.load(str(HERE/'policies/policy_5000.pt')).eval()
    conditions = {'baseline': {}, 'slower_0.4m_s': {'config': {'command_x': 0.4}},
                  'kd_plus_15pct': {'config': {'kd': config['kd']*1.15}},
                  'friction_0.7': {'friction': 0.7}, 'friction_1.25': {'friction': 1.25},
                  'dt_2.5ms': {'dt': 0.0025, 'config': {'sim_dt': 0.0025, 'decimation': 8}}}
    report = {'step_height_m': 0.20, 'goal_m': 3.7, 'deadline_s': 15., 'conditions': {}}
    for name, changes in conditions.items():
        results = []
        for seed in (10000, 10001, 10002, 10003, 20000, 20001, 20002, 20003):
            result, trace = run_case(config, policy, seed, changes, detailed=name=='baseline' and seed==10002)
            results.append(result)
            if trace is not None:
                (HERE/'analysis/v1_failure_trace.json').write_text(json.dumps(trace))
        report['conditions'][name] = {'successes': sum(r['success'] for r in results),
                                     'falls': sum(r['fall'] for r in results), 'trials': len(results),
                                     'mean_wall_fraction': float(np.mean([r['wall_contact_fraction_on_stairs'] for r in results])),
                                     'mean_stall_fraction': float(np.mean([r['stall_fraction_on_stairs'] for r in results])),
                                     'mean_torque_saturation_fraction': float(np.mean([r['torque_saturation_fraction'] for r in results])),
                                     'trials_detail': results}
        print(name, report['conditions'][name]['successes'], '/', len(results), flush=True)
    (HERE/'analysis/v1_sensitivity.json').write_text(json.dumps(report, indent=2)+'\n')
