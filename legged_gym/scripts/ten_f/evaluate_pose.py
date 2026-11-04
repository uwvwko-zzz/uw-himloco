"""Measure physical stance width and signed hip splay; run on the server only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import mujoco


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--framework', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[10000, 10001, 20000, 20001, 30000, 30001])
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework/'mujoco/ten_f'))
    from sim2sim import Simulation, load_config, load_policy
    from evaluate_commands import CommandSimulation
    torch.set_num_threads(1)
    policy = load_policy(args.policy)
    cfg = load_config(args.policy)
    cfg['goal_distance_m'] = 4.5
    rows = []
    for case, height, command in [('stand', 0., [0., 0., 0.]),
                                  ('forward', 0., [.6, 0., 0.]),
                                  ('left', 0., [0., .25, 0.]),
                                  ('right', 0., [0., -.25, 0.]),
                                  ('up20', .2, None)]:
        for seed in args.seeds:
            sim = (Simulation(height, policy, dict(cfg), seed) if height else
                   CommandSimulation(policy, dict(cfg), seed, command))
            sim.collect_effort = True
            m, d = sim.model, sim.data
            feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n+'_FOOT2_geom_1')
                    for n in ('LF', 'RF', 'LB', 'RB')]
            assert min(feet) >= 0
            hip = [i for i, name in enumerate(cfg['joint_names']) if '_hip_' in name]
            assert hip == [0, 3, 6, 9]
            nominal = mujoco.MjData(m)
            nominal.qpos[:3] = [0., 0., .42]
            nominal.qpos[3:7] = [1., 0., 0., 0.]
            nominal.qpos[sim.qadr] = sim.default
            mujoco.mj_forward(m, nominal)
            reference = nominal.geom_xpos[feet].copy() - nominal.qpos[:3]
            side = np.sign(reference[:, 1])
            signs = []
            for k, joint in enumerate(hip):
                nominal.qpos[sim.qadr] = sim.default
                nominal.qpos[sim.qadr[joint]] += .01
                mujoco.mj_forward(m, nominal)
                signs.append(float(np.sign((nominal.geom_xpos[feet[k], 1]-reference[k, 1])*side[k])))
            signs = np.array(signs)
            nominal_width = reference[[0, 2], 1]-reference[[1, 3], 1]
            samples, trace = [], []
            for tick in range(500 if height else 400):
                sim.step()
                rotation = d.xmat[sim.base].reshape(3, 3)
                feet_body = (d.geom_xpos[feet]-d.xpos[sim.base]) @ rotation
                width = feet_body[[0, 2], 1]-feet_body[[1, 3], 1]
                dq = d.qpos[sim.qadr]-sim.default
                outward = dq[hip]*signs
                pair = (outward[[0, 2]]+outward[[1, 3]])/2
                roll = np.arctan2(rotation[2, 1], rotation[2, 2])
                pitch = np.arcsin(np.clip(-rotation[2, 0], -1., 1.))
                measured = (1.0 < d.qpos[0] < 4.2) if height else d.time >= 4.
                if measured:
                    samples.append([*dq[hip], *outward, *pair, *width, roll, pitch])
                if tick % 10 == 0:
                    trace.append(dict(t=float(d.time), base_xyz=d.qpos[:3].tolist(),
                        hip_offset_deg=np.rad2deg(dq[hip]).tolist(),
                        outward_hip_deg=np.rad2deg(outward).tolist(),
                        pair_splay_deg=np.rad2deg(pair).tolist(), width_m=width.tolist()))
                if sim.failed() or (height and sim.success()):
                    break
            a = np.array(samples)
            metrics = {}
            if len(a):
                for label, section, scale in [('hip_offset_deg', slice(0, 4), 180/np.pi),
                    ('outward_hip_deg', slice(4, 8), 180/np.pi),
                    ('pair_splay_deg', slice(8, 10), 180/np.pi),
                    ('width_m', slice(10, 12), 1.),
                    ('roll_pitch_deg', slice(12, 14), 180/np.pi)]:
                    metrics[label] = dict(mean=(a[:, section].mean(0)*scale).tolist(),
                        p05=(np.percentile(a[:, section], 5, axis=0)*scale).tolist(),
                        p95=(np.percentile(a[:, section], 95, axis=0)*scale).tolist())
            row = dict(case=case, seed=seed, success=bool(sim.success()) if height else None,
                fall=bool(sim.failed()), duration_s=float(d.time), measurement_samples=len(a),
                default_foot_body_xyz=reference.tolist(), nominal_width_m=nominal_width.tolist(),
                outward_hip_signs=signs.tolist(), metrics=metrics, effort=sim.effort_metrics(), trace=trace)
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in ('trace', 'default_foot_body_xyz')}), flush=True)
    report = dict(policy=str(args.policy), sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        scope='MuJoCo fixed seeds. Up20 uses heading correction and x=1..4.2m measurement. Flat cases use direct commands and t>=4s. Hip splay is actual joint deviation, signed by nominal foot lateral Jacobian; pair mean cancels equal common lateral lean. Width measured in body frame. Effort covers full trial, including startup.',
        rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
