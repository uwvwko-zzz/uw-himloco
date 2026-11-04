"""Single-thread flat-ground forward/backward traces; run on the test server."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate_commands import CommandSimulation, load_config, load_policy


def run(path, seeds):
    torch.set_num_threads(1)
    policy, cfg = load_policy(path), load_config(path)
    cfg['heading_command'] = False
    trials = []
    for speed in (0.3, -0.3, 0.6, -0.6):
        for seed in seeds:
            sim = CommandSimulation(policy, cfg, seed, [0., 0., 0.])
            feet = [mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, f+'_geom_1')
                    for f in ('LF_FOOT2', 'RF_FOOT2', 'LB_FOOT2', 'RB_FOOT2')]
            if min(feet) < 0:
                raise ValueError('Missing foot geometry')
            rows, events = [], [[] for _ in feet]
            supported = np.ones(4, dtype=bool)
            airborne_since = np.full(4, np.nan)
            fell = False
            for _ in range(round(24 / (cfg['sim_dt'] * cfg['decimation']))):
                # Stand 0-2s, move 2-22s, stop 22-24s.
                vx = speed if 2 <= sim.data.time < 22 else 0.
                sim.command[:] = [vx, 0., 0.]
                sim.history[:3] = [vx*cfg['obs_scales']['lin_vel'], 0., 0.]
                sim.step()
                t = float(sim.data.time)
                force = np.zeros(4)
                for ci in range(sim.data.ncon):
                    c = sim.data.contact[ci]
                    for fi, geom in enumerate(feet):
                        if geom in (c.geom1, c.geom2):
                            wrench = np.zeros(6)
                            mujoco.mj_contactForce(sim.model, sim.data, ci, wrench)
                            force[fi] += abs((c.frame.reshape(3, 3).T @ wrench[:3])[2])
                # Hysteresis and 60ms flight requirement reject contact chatter.
                for fi in range(4):
                    if supported[fi] and force[fi] < 2:
                        supported[fi] = False
                        airborne_since[fi] = t
                    elif not supported[fi] and force[fi] > 5:
                        if t-airborne_since[fi] >= .06-1e-8:
                            events[fi].append(t)
                        supported[fi] = True
                rotation = sim.data.xmat[sim.base].reshape(3, 3)
                vel = rotation.T @ sim.data.qvel[:3]
                clearance = sim.data.geom_xpos[feet, 2]-sim.model.geom_size[feet, 0]
                rows.append([t, vx, float(sim.data.qpos[2]), float(vel[0]),
                             *sim.gravity().tolist(), *force.tolist(),
                             *clearance.tolist(), *sim.data.qpos[sim.qadr].tolist()])
                if sim.failed() or sim.data.qpos[2] < .2:
                    fell = True
                    break
            trace = np.asarray(rows)
            windows = []
            for lo, hi in ((0, 2), (2, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, 24)):
                data = trace[(trace[:, 0] > lo) & (trace[:, 0] <= hi+1e-8)]
                if not len(data):
                    continue
                hz = []
                for times in events:
                    intervals = [b-a for a, b in zip(times[:-1], times[1:]) if a >= lo and b <= hi]
                    hz.append(float(1/np.median(intervals)) if intervals else None)
                windows.append(dict(window_s=[lo, hi], samples=len(data),
                    height_mean_m=float(data[:, 2].mean()), height_min_m=float(data[:, 2].min()),
                    vx_mean_m_s=float(data[:, 3].mean()), stride_frequency_hz_per_foot=hz))
            trials.append(dict(command_vx=speed, seed=seed, fell=fell, windows=windows,
                               touchdown_times_s=events, trace=rows))
    return dict(policy=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                config=cfg, trace_columns=['time', 'command_vx', 'base_height', 'body_vx',
                'gravity_x', 'gravity_y', 'gravity_z'] +
                ['force_'+str(i) for i in range(4)] + ['clearance_'+str(i) for i in range(4)] +
                cfg['joint_names'], trials=trials)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[10000, 10001, 10002])
    args = parser.parse_args()
    result = run(args.onnx.resolve(), args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    for trial in result['trials']:
        print(json.dumps({k: v for k, v in trial.items() if k not in ('trace', 'touchdown_times_s')}))
