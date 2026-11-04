#!/usr/bin/env python3
"""DS006 Isaac Gym -> MuJoCo sim2sim validator."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import yaml


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_ONNX = PROJECT_ROOT / "logs/ds_rough/Aug27_00-52-43_/model_4500.onnx"
DEFAULT_XML = PROJECT_ROOT / "resources/robots/ds/ds006/urdf/ds006.xml"
DEFAULT_CONFIG = HERE / "config/ds.yaml"
OBS_DIM = 46
HISTORY_LEN = 6
ACTION_DIM = 12


def quat_rotate_inverse(q_xyzw: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q_vec = q_xyzw[:3]
    q_w = q_xyzw[3]
    return (
        vector * (2.0 * q_w * q_w - 1.0)
        - 2.0 * q_w * np.cross(q_vec, vector)
        + 2.0 * q_vec * np.dot(q_vec, vector)
    )


class ObservationHistory:
    def __init__(self) -> None:
        self.data = np.zeros(OBS_DIM * HISTORY_LEN, dtype=np.float32)

    def push(self, observation: np.ndarray) -> None:
        self.data[OBS_DIM:] = self.data[:-OBS_DIM].copy()
        self.data[:OBS_DIM] = observation

    def reset(self) -> None:
        self.data.fill(0.0)


def named_joint_layout(model: mujoco.MjModel, isaac_names: list[str]):
    mj_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        for joint_id in range(1, model.njnt)
    ]
    actuator_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i, 0]))
        for i in range(model.nu)
    ]
    if len(mj_names) != ACTION_DIM or set(mj_names) != set(isaac_names):
        raise ValueError(f"XML 关节与策略不匹配: MuJoCo={mj_names}, Isaac={isaac_names}")
    if actuator_names != mj_names:
        raise ValueError(f"执行器顺序必须与 MuJoCo 关节顺序一致: {actuator_names} != {mj_names}")
    # q_isaac = q_mujoco[mj_to_isaac]；action_mujoco = action_isaac[isaac_to_mj]
    mj_to_isaac = np.array([mj_names.index(name) for name in isaac_names], dtype=np.int64)
    isaac_to_mj = np.array([isaac_names.index(name) for name in mj_names], dtype=np.int64)
    return mj_names, mj_to_isaac, isaac_to_mj


def build_observation(
    data: mujoco.MjData,
    q_isaac: np.ndarray,
    dq_isaac: np.ndarray,
    default_isaac: np.ndarray,
    last_action: np.ndarray,
    command: np.ndarray,
    height_command: float,
    config: dict,
) -> np.ndarray:
    quat_wxyz = np.asarray(data.qpos[3:7], dtype=np.float64)
    quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:3] = command * np.asarray(config["cmd_scale"], dtype=np.float32)
    # MuJoCo free-joint 的转动速度位于机身局部坐标系，与 Isaac base_ang_vel 对齐。
    obs[3:6] = data.qvel[3:6] * float(config["ang_vel_scale"])
    obs[6:9] = quat_rotate_inverse(quat_xyzw, np.array([0.0, 0.0, -1.0]))
    obs[9:21] = (q_isaac - default_isaac) * float(config["dof_pos_scale"])
    obs[21:33] = dq_isaac * float(config["dof_vel_scale"])
    obs[33:45] = last_action
    low, high = map(float, config["height_range"])
    obs[45] = (height_command - 0.5 * (low + high)) / (0.5 * (high - low))
    return np.clip(obs, -float(config["clip_observations"]), float(config["clip_observations"]))


def reset_robot(model, data, default_mj, base_height, history):
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = [0.0, 0.0, base_height]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:7 + ACTION_DIM] = default_mj
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    history.reset()
    mujoco.mj_forward(model, data)


def parse_args():
    parser = argparse.ArgumentParser(description="DS006 MuJoCo sim2sim 验证")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--duration", type=float, default=None, help="仿真秒数")
    parser.add_argument("--vx", type=float, default=0.30)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--height", type=float, default=None)
    parser.add_argument("--headless", action="store_true", help="不打开窗口，用于自动验证")
    parser.add_argument("--no-realtime", action="store_true", help="不按真实时间限速")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for label, path in (("ONNX", args.onnx), ("XML", args.xml), ("配置", args.config)):
        if not path.expanduser().is_file():
            raise FileNotFoundError(f"找不到{label}文件: {path}")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    duration = float(args.duration if args.duration is not None else config["simulation_duration"])
    command = np.array([args.vx, args.vy, args.wz], dtype=np.float32)
    height_command = float(args.height if args.height is not None else config["default_height"])
    height_low, height_high = map(float, config["height_range"])
    if not height_low <= height_command <= height_high:
        raise ValueError(f"height 必须在 [{height_low}, {height_high}] 内")

    model = mujoco.MjModel.from_xml_path(str(args.xml.expanduser().resolve()))
    model.opt.timestep = float(config["simulation_dt"])
    if (model.nq, model.nv, model.nu) != (19, 18, ACTION_DIM):
        raise ValueError(f"模型自由度不符合 DS006: nq={model.nq}, nv={model.nv}, nu={model.nu}")
    data = mujoco.MjData(model)
    isaac_names = list(config["isaac_joint_order"])
    mj_names, mj_to_isaac, isaac_to_mj = named_joint_layout(model, isaac_names)
    defaults = config["default_joint_angles"]
    default_isaac = np.array([defaults[name] for name in isaac_names], dtype=np.float64)
    default_mj = default_isaac[isaac_to_mj]
    torque_limits = np.max(np.abs(model.actuator_ctrlrange), axis=1)

    session = ort.InferenceSession(str(args.onnx.expanduser().resolve()), providers=["CPUExecutionProvider"])
    policy_input, policy_output = session.get_inputs()[0], session.get_outputs()[0]
    if policy_input.shape[-1] != OBS_DIM * HISTORY_LEN or policy_output.shape[-1] != ACTION_DIM:
        raise ValueError(f"策略维度错误: {policy_input.shape} -> {policy_output.shape}")

    print("[OK] DS006 sim2sim 契约检查通过")
    print(f"  policy: {policy_input.name}{policy_input.shape} -> {policy_output.name}{policy_output.shape}")
    print(f"  MuJoCo: dt={model.opt.timestep}, joints={mj_names}")
    print(f"  Isaac:  joints={isaac_names}")
    print(f"  command: vx={command[0]:.2f}, vy={command[1]:.2f}, wz={command[2]:.2f}, height={height_command:.2f}")

    history = ObservationHistory()
    reset_robot(model, data, default_mj, float(config["initial_base_height"]), history)
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    target_mj = default_mj.copy()
    decimation = int(config["control_decimation"])
    action_scale = float(config["action_scale"])
    action_clip = float(config["clip_actions"])
    kp, kd = float(config["kp"]), float(config["kd"])
    reset_requested = False

    # 训练环境 reset 后历史帧为零；第一控制周期开始写入最新一帧。
    def key_callback(keycode: int):
        nonlocal reset_requested, height_command
        step = 0.1
        if keycode in (265, ord("W")): command[0] += step
        elif keycode in (264, ord("S")): command[0] -= step
        elif keycode in (263, ord("A")): command[1] += step
        elif keycode in (262, ord("D")): command[1] -= step
        elif keycode == ord("Q"): command[2] += step
        elif keycode == ord("E"): command[2] -= step
        elif keycode == ord("X"): command[:] = 0.0
        elif keycode == ord("R"): reset_requested = True
        elif keycode == ord("["): height_command = max(height_low, height_command - 0.01)
        elif keycode == ord("]"): height_command = min(height_high, height_command + 0.01)
        command[:] = np.clip(command, [-1.0, -1.0, -3.14], [1.0, 1.0, 3.14])
        print(f"[CMD] vx={command[0]:+.2f} vy={command[1]:+.2f} wz={command[2]:+.2f} height={height_command:.2f}")

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 135.0, -25.0
        print("  按键: W/S 前后，A/D 横移，Q/E 转向，X 停止，R 重置，[ / ] 调高度")

    start_wall = time.perf_counter()
    step_count = 0
    min_height = float(data.qpos[2])
    max_tilt = 0.0
    try:
        while data.time < duration and (viewer is None or viewer.is_running()):
            wall_step = time.perf_counter()
            if reset_requested:
                reset_robot(model, data, default_mj, float(config["initial_base_height"]), history)
                last_action.fill(0.0)
                target_mj[:] = default_mj
                reset_requested = False

            q_mj = np.asarray(data.qpos[7:19], dtype=np.float64)
            dq_mj = np.asarray(data.qvel[6:18], dtype=np.float64)
            q_isaac, dq_isaac = q_mj[mj_to_isaac], dq_mj[mj_to_isaac]
            if step_count % decimation == 0:
                obs = build_observation(data, q_isaac, dq_isaac, default_isaac, last_action, command, height_command, config)
                history.push(obs)
                raw_action = session.run([policy_output.name], {policy_input.name: history.data.reshape(1, -1)})[0][0]
                if not np.all(np.isfinite(raw_action)):
                    raise FloatingPointError("策略输出出现 NaN/Inf")
                last_action = np.clip(raw_action, -action_clip, action_clip).astype(np.float32)
                target_mj = (default_isaac + action_scale * last_action)[isaac_to_mj]

            torque = kp * (target_mj - q_mj) - kd * dq_mj
            data.ctrl[:] = np.clip(torque, -torque_limits, torque_limits)
            mujoco.mj_step(model, data)
            step_count += 1

            quat = np.asarray(data.qpos[3:7])[[1, 2, 3, 0]]
            gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
            min_height = min(min_height, float(data.qpos[2]))
            max_tilt = max(max_tilt, float(np.arccos(np.clip(-gravity[2], -1.0, 1.0))))
            if step_count % int(round(1.0 / model.opt.timestep)) == 0:
                print(f"[SIM] t={data.time:5.1f}s h={data.qpos[2]:.3f} tilt={np.degrees(max_tilt):.1f}deg action=[{last_action.min():+.2f},{last_action.max():+.2f}]")
            if viewer is not None:
                viewer.sync()
            if not args.no_realtime:
                delay = model.opt.timestep - (time.perf_counter() - wall_step)
                if delay > 0: time.sleep(delay)
    finally:
        if viewer is not None: viewer.close()

    elapsed = time.perf_counter() - start_wall
    finite = np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
    print(f"[RESULT] finite={finite}, simulated={data.time:.2f}s, wall={elapsed:.2f}s, min_height={min_height:.3f}m, max_tilt={np.degrees(max_tilt):.1f}deg")
    return 0 if finite else 2


if __name__ == "__main__":
    raise SystemExit(main())
