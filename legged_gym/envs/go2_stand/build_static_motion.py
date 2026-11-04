#!/usr/bin/env python3
"""Generate a contact-consistent reference; this is not a dynamic stability proof."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
JOINT_NAMES = [f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
               for joint in ('hip', 'thigh', 'calf')]


def build():
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/go2/go2_isaac.xml'))
    data = mujoco.MjData(model)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
    positions = model.jnt_qposadr[joint_ids]
    feet = [next(i for i in range(model.ngeom)
                 if model.geom_bodyid[i] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, leg + '_foot')
                 and model.geom_contype[i]) for leg in ('FL', 'FR', 'RL', 'RR')]
    quad = np.array([0, .8, -1.5, 0, .8, -1.5, 0, 1., -1.5, 0, 1., -1.5])

    def state(x, height, pitch, angles):
        data.qpos[:3] = [x, 0, height]
        data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
        data.qpos[positions] = angles
        mujoco.mj_forward(model, data)
        return data.geom_xpos[feet].copy()

    initial = least_squares(lambda v: state(0, v[0], v[1], quad)[[0, 2], 2] - .022,
                            [.33, -.02]).x
    targets = state(0, *initial, quad)
    rear_x = targets[2, 0]
    previous = np.array([.8, -1.5, 1., -1.5])
    front_release = previous[:2].copy()
    profile = dict(joint_names=JOINT_NAMES, progress=[], joint_angles=[], heights=[],
                   pitches=[], root_x=[], com_offsets=[], front_clearances=[])
    min_clearance, max_error = float('inf'), 0.
    for progress in np.linspace(0, 1, 81):
        if progress <= .4:
            fraction = progress / .4
            x = -.12 * fraction
            height = initial[0] + (.32 - initial[0]) * fraction
            pitch = initial[1] + (-.3 - initial[1]) * fraction
        else:
            fraction = (progress - .4) / .6
            x = -.12 + (rear_x + .12) * fraction
            height = .32 + (.59 - .32) * fraction
            pitch = -.3 + (-1.4 + .3) * fraction

        def angles(v):
            return np.array([0, v[0], v[1], 0, v[0], v[1],
                             0, v[2], v[3], 0, v[2], v[3]])

        def residual(v):
            actual = state(x, height, pitch, angles(v))
            front = (actual[0, [0, 2]] - targets[0, [0, 2]] if progress <= .4 else
                     .2 * (v[:2] - front_release * (1 - fraction) - np.array([1.5, -2.4]) * fraction))
            return np.r_[front, actual[2, [0, 2]] - targets[2, [0, 2]]]

        solution = least_squares(residual, previous, bounds=([-.5, -2.70, -.5, -2.70],
                                                            [4.4, -.86, 4.4, -.86]),
                                 xtol=1e-12, ftol=1e-12, gtol=1e-12)
        previous = solution.x
        if progress <= .4:
            front_release = previous[:2].copy()
        q = angles(previous)
        actual = state(x, height, pitch, q)
        max_error = max(max_error, float(np.abs(solution.fun).max()))
        clearance = float('inf')
        for i in range(model.ngeom):
            if not model.geom_contype[i] or i in feet or model.geom_bodyid[i] == 0:
                continue
            row = data.geom_xmat[i].reshape(3, 3)[2]
            size, kind = model.geom_size[i], model.geom_type[i]
            if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = size[0] + size[1] * abs(row[2])
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(row) @ size
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = size[0]
            else:
                raise ValueError('Unverified collision geometry')
            clearance = min(clearance, float(data.geom_xpos[i, 2] - extent))
        min_clearance = min(min_clearance, clearance)
        assert actual[:, 2].min() >= .022 - 1e-5, 'Foot penetrates floor'
        com = (data.xipos * model.body_mass[:, None]).sum(0) / model.body_mass.sum()
        for key, value in dict(progress=float(progress), joint_angles=q.tolist(), heights=float(height),
                               pitches=float(pitch), root_x=float(x),
                               com_offsets=float(com[0] - rear_x),
                               front_clearances=float(actual[:2, 2].min() - .022)).items():
            profile[key].append(value)
    assert max_error < 1e-5, f'IK error {max_error}'
    assert min_clearance > .01, f'Non-foot clearance {min_clearance}'
    profile['geometry_check'] = dict(max_ik_error=max_error, min_nonfoot_clearance_m=min_clearance,
                                     note='Kinematic only; dynamic control still requires validation')
    return profile


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(Path(__file__).with_name('static_motion.json')))
    cli = parser.parse_args()
    result = build()
    Path(cli.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result['geometry_check']))
