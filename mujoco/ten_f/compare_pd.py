"""同一 ONNX、GUI 观测/PD 控制链，配对比较增益和物理步长；无需窗口。"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
import onnxruntime as ort
from play_gui import TenFAdapter
from sim2sim import load_config, load_model


def run_trial(policy, configuration, height, trial_id, kp, kd, dt, speed):
    config = dict(configuration, kp=kp, kd=kd, sim_dt=dt,
                  decimation=int(round(.02 / dt)))
    model = load_model(height)
    model.opt.timestep = dt
    data = mujoco.MjData(model)
    adapter = TenFAdapter(config).bind_and_validate(model)
    adapter.reset(model, data, {'simulation': {
        'initial_position': [0., 0., .42], 'initial_quaternion': [1., 0., 0., 0.]}})
    rng = np.random.default_rng(1000 + trial_id)
    if trial_id:
        data.qpos[:2] += rng.uniform(-.05, .05, 2)
        data.qpos[adapter.qpos_adr] += rng.uniform(-.02, .02, 12)
        yaw = rng.uniform(-.03, .03)
        data.qpos[3:7] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)
    initial_qpos = data.qpos.copy()
    start = data.qpos[:3].copy()
    runtime = dict(kp=kp, kd=kd, motor_strength=1., motor_delay_ms=0., torque_limit=120.)
    command = [speed, 0., 0., config['height_command']]
    action = np.zeros(12, dtype=np.float32)
    peak_x = peak_z = peak_speed = peak_requested = 0.
    saturation = samples = 0
    gyro_norms, tilts = [], []
    passed = fallen = False
    for step in range(int(12. / dt)):
        if step % config['decimation'] == 0:
            observation = adapter.build_observation(model, data, command)
            action = policy.run(None, {'history': observation})[0][0]
            action = np.clip(action, -config['clip_actions'], config['clip_actions']).astype(np.float64)
            assert np.isfinite(action).all()
        target = adapter.default_positions + config['action_scale'] * action
        requested = kp * (target - data.qpos[adapter.qpos_adr]) - kd * data.qvel[adapter.qvel_adr]
        peak_requested = max(peak_requested, float(np.abs(requested).max()))
        control = adapter.apply_control(model, data, action, runtime)
        np.testing.assert_allclose(control, np.clip(requested, -120., 120.), atol=1e-10)
        saturation += int((np.abs(control) >= 119.9).sum())
        samples += 12
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        delta = data.qpos[:3] - start
        peak_x = max(peak_x, float(delta[0]))
        peak_z = max(peak_z, float(delta[2]))
        peak_speed = max(peak_speed, float(np.abs(data.qvel[adapter.qvel_adr]).max()))
        gravity = data.xmat[adapter.base_id].reshape(3, 3).T @ [0., 0., -1.]
        tilt = float(np.linalg.norm(gravity[:2]))
        gyro_norms.append(float(np.linalg.norm(data.sensor('Body_Gyro').data)))
        tilts.append(tilt)
        if not np.isfinite(data.qpos).all() or gravity[2] > -.2:
            fallen = True
        for i in range(data.ncon):
            contact = data.contact[i]
            if adapter.base_id in model.geom_bodyid[[contact.geom1, contact.geom2]]:
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                fallen |= np.linalg.norm(force[:3]) > 1.
        passed = bool(delta[0] >= 4.2 and abs(delta[1]) < .75 and
                      delta[2] >= 9 * height - .12 and tilt < .5 and not fallen)
        if fallen or passed:
            break
    return dict(kp=kp, kd=kd, dt=dt, policy_period=.02, height=height,
                trial=trial_id, initial_qpos=initial_qpos.tolist(),
                success=passed, fall=bool(fallen), duration_s=float(data.time),
                peak_x_m=peak_x, peak_ascent_m=peak_z,
                peak_joint_speed_rad_s=peak_speed,
                peak_requested_torque_nm=peak_requested,
                torque_saturation_fraction=saturation / max(1, samples),
                gyro_norm_p95_rad_s=float(np.percentile(gyro_norms, 95)),
                tilt_p95=float(np.percentile(tilts, 95)))


def isolated_pd(configuration, kp, kd, dt, calf_angle):
    model = load_model(0.)
    model.opt.timestep = dt
    model.opt.gravity[:] = 0.
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    data = mujoco.MjData(model)
    adapter = TenFAdapter(configuration).bind_and_validate(model)
    target = adapter.default_positions.copy()
    calfs = np.array([2, 5, 8, 11])
    target[calfs] = np.sign(target[calfs]) * calf_angle
    data.qpos[:3] = [0., 0., 2.]
    data.qpos[3:7] = [1., 0., 0., 0.]
    data.qpos[adapter.qpos_adr] = target
    data.qpos[adapter.qpos_adr[8]] += .01
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    inertia = 1 / np.diag(np.linalg.inv(mass))[adapter.qvel_adr]
    peak_speed = peak_error = 0.
    saturated = samples = 0
    for _ in range(int(1. / dt)):
        requested = kp * (target - data.qpos[adapter.qpos_adr]) - kd * data.qvel[adapter.qvel_adr]
        data.ctrl[adapter.actuator_ids] = np.clip(requested, -120., 120.)
        saturated += int((np.abs(requested) >= 120.).sum())
        samples += 12
        mujoco.mj_step(model, data)
        peak_speed = max(peak_speed, float(np.abs(data.qvel[adapter.qvel_adr]).max()))
        peak_error = max(peak_error, float(np.abs(data.qpos[adapter.qpos_adr] - target).max()))
    return dict(kp=kp, kd=kd, dt=dt, calf_angle=calf_angle,
                effective_calf_inertia_kgm2=inertia[calfs].tolist(),
                peak_joint_speed_rad_s=peak_speed, peak_error_rad=peak_error,
                saturation_fraction=saturated / samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--speed', type=float, default=.6)
    args = parser.parse_args()
    config = load_config(args.policy)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    policy = ort.InferenceSession(str(args.policy), sess_options=options,
                                 providers=['CPUExecutionProvider'])
    arms = [(120., 3., .005), (80., 2., .005),
            (120., 3., .0025), (80., 2., .0025)]
    rows = []
    for kp, kd, dt in arms:
        for height in (.15, .20):
            for trial_id in range(args.trials):
                row = run_trial(policy, config, height, trial_id, kp, kd, dt, args.speed)
                rows.append(row)
                print(json.dumps(row), flush=True)
    # All arms start from exactly the same physical state for each paired trial.
    for height in (.15, .20):
        for trial_id in range(args.trials):
            paired = [r for r in rows if r['height'] == height and r['trial'] == trial_id]
            assert all(r['initial_qpos'] == paired[0]['initial_qpos'] for r in paired)
    summary = []
    for kp, kd, dt in arms:
        for height in (.15, .20):
            group = [r for r in rows if (r['kp'], r['kd'], r['dt'], r['height']) == (kp, kd, dt, height)]
            summary.append(dict(kp=kp, kd=kd, dt=dt, height=height,
                                trials=len(group), successes=sum(r['success'] for r in group),
                                falls=sum(r['fall'] for r in group),
                                median_peak_speed_rad_s=float(np.median([r['peak_joint_speed_rad_s'] for r in group])),
                                median_saturation_fraction=float(np.median([r['torque_saturation_fraction'] for r in group]))))
    isolated = [isolated_pd(config, kp, kd, dt, angle)
                for kp, kd, dt in arms for angle in (1.5, .5, .1)]
    report = dict(policy=str(args.policy), policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                  mujoco_version=mujoco.__version__, command_x=args.speed,
                  scope='Same frozen ONNX, TenFAdapter GUI observation and PD chain, paired initial states, nine-riser stairs, 12s deadline. Trial0 exact GUI default spawn; remaining trials small XY/joint/yaw perturbations. Zero yaw-rate command without heading correction. No DR or imposed velocity clipping. All arms 50Hz policy and 120Nm torque limit.',
                  summary=summary, trials=rows, isolated_pd=isolated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
