#!/usr/bin/env python3
"""10f Isaac Gym -> MuJoCo sim2sim validator."""

from __future__ import annotations

import argparse
import time
import sys
import tempfile
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import yaml


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "mujoco_gui/src"))
from runtime_control.map_manager import MapSpec, MapManager, compose_scene
from runtime_control.runtime import RuntimeControl
from runtime_control.integration import make_runtime_config, make_standard_robot_cameras, standard_camera_options
from runtime_control.resources import bundled_map_specs
from runtime_control.control import MotorCommandDelay, scale_torque_limits

DEFAULT_ONNX = PROJECT_ROOT / "logs/10_f/policy_5000.onnx"
DEFAULT_XML = HERE / "10f.xml"
DEFAULT_CONFIG = HERE / "config/10f.yaml"
MAP_LABELS = {
    "flat": "平地", "rc26_track": "26RC赛道", "race_track": "竞速赛道",
    "stairs": "楼梯赛道", "cross_stairs": "交叉楼梯赛道",
    "cross_slope": "交叉斜坡赛道", "google_barkour": "Google Barkour赛道",
    "gap_jump": "沟槽跳跃赛道", "hurdles": "跨栏赛道",
    "suspended_steps": "悬空踏板赛道", "perlin_rough": "Perlin崎岖地形",
    "dynamic_obstacles": "动态随机障碍赛道",
}
MAP_SPECS = {"flat": MapSpec(HERE / "flat.xml"), **bundled_map_specs()}


def map_spawns(base_height):
    spawns = {name: {"position": [0., 0., base_height], "quaternion": [1., 0., 0., 0.]}
              for name in MAP_LABELS}
    spawns["rc26_track"] = {"position": [3.7, -9., base_height],
                            "quaternion": [-0.7071068, 0., 0., 0.7071068]}
    spawns["google_barkour"]["position"] = [1., -1.5, base_height]
    return spawns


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


def reset_robot(model, data, default_mj, base_height, history, spawn=None):
    mujoco.mj_resetData(model, data)
    spawn = spawn or {}
    data.qpos[:3] = spawn.get("position", [0.0, 0.0, base_height])
    data.qpos[3:7] = spawn.get("quaternion", [1.0, 0.0, 0.0, 0.0])
    data.qpos[7:7 + ACTION_DIM] = default_mj
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    history.reset()
    mujoco.mj_forward(model, data)


def parse_args():
    parser = argparse.ArgumentParser(description="10f MuJoCo sim2sim 验证")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--duration", type=float, default=None, help="仿真秒数")
    parser.add_argument("--vx", type=float, default=0.30)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--map", choices=list(MAP_LABELS), default="flat", help="初始地图")
    parser.add_argument("--height", type=float, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="打开浏览器实时控制面板")
    mode.add_argument("--viewer", action="store_true", help="打开原生 MuJoCo 窗口（默认）")
    parser.add_argument("--port", type=int, default=8765, help="浏览器面板端口")
    mode.add_argument("--headless", action="store_true", help="不打开窗口，用于自动验证")
    parser.add_argument("--no-realtime", action="store_true", help="不按真实时间限速")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for label, path in (("ONNX", args.onnx), ("XML", args.xml), ("配置", args.config)):
        if not path.expanduser().is_file():
            raise FileNotFoundError(f"找不到{label}文件: {path}")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    duration = float(args.duration if args.duration is not None else (float("inf") if args.gui else config["simulation_duration"]))
    command = np.array([args.vx, args.vy, args.wz], dtype=np.float32)
    height_command = float(args.height if args.height is not None else config["default_height"])
    height_low, height_high = map(float, config["height_range"])
    if not height_low <= height_command <= height_high:
        raise ValueError(f"height 必须在 [{height_low}, {height_high}] 内")

    scene_dir = tempfile.TemporaryDirectory(prefix="10f_sim2sim_")
    scene_xml = compose_scene(args.xml, MAP_SPECS, Path(scene_dir.name) / "scene.xml", robot_body_name="BASE", robot_cameras=make_standard_robot_cameras())
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    spawns = map_spawns(float(config["initial_base_height"]))
    model.opt.timestep = float(config["simulation_dt"])
    if (model.nq, model.nv, model.nu) != (19, 18, ACTION_DIM):
        raise ValueError(f"模型自由度不符合 10f: nq={model.nq}, nv={model.nv}, nu={model.nu}")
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

    print("[OK] 10f sim2sim 契约检查通过")
    print(f"  policy: {policy_input.name}{policy_input.shape} -> {policy_output.name}{policy_output.shape}")
    print(f"  MuJoCo: dt={model.opt.timestep}, joints={mj_names}")
    print(f"  Isaac:  joints={isaac_names}")
    print(f"  command: vx={command[0]:.2f}, vy={command[1]:.2f}, wz={command[2]:.2f}, height={height_command:.2f}")

    initial_maps = MapManager(MAP_LABELS, spawns=spawns)
    initial_maps.activate(model, data, args.map)
    history = ObservationHistory()
    reset_robot(model, data, default_mj, float(config["initial_base_height"]), history, spawns[args.map])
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
        command[:] = np.clip(command, [-1.0, -0.5, -1.0], [1.0, 0.5, 1.0])
        print(f"[CMD] vx={command[0]:+.2f} vy={command[1]:+.2f} wz={command[2]:+.2f} height={height_command:.2f}")

    runtime = None
    motor_delay = MotorCommandDelay(model.opt.timestep)
    if args.gui:
        ui_config = make_runtime_config(
            gui=True, title="10f sim2sim 实时控制", maps=MAP_LABELS, map_spawns=spawns,
            kp=kp, kd=kd, torque_limit=float(torque_limits.max()),
            initial_position=spawns[args.map]["position"],
            initial_quaternion=spawns[args.map]["quaternion"],
            command=(abs(args.vx) or 0.3, abs(args.vy) or 0.2, abs(args.wz) or 0.5, height_command),
            height_range=config["height_range"], port=args.port,
            render={"fps": 30}, cameras=standard_camera_options(),
            snapshot_path=HERE / "runtime_snapshot.json",
            randomization=config["runtime_randomization"],
        )
        # Keep the panel torque ceiling aligned with the model actuator limits.
        for spec in ui_config["runtime_parameter_schema"]["control"]:
            if spec[0] == "torque_limit":
                spec[3] = float(torque_limits.max())
        ui_config["runtime_ui"]["default_map"] = args.map
        runtime = RuntimeControl(ui_config, map_names=MAP_LABELS, base_body_name="BASE",
                                 dynamic_obstacle_map="dynamic_obstacles")
        # Preserve original masks captured before inactive terrains were disabled.
        runtime.maps = initial_maps
        from runtime_control.map_manager import randomize_box_obstacles
        runtime.maps.randomizers["dynamic_obstacles"] = lambda m, group: randomize_box_obstacles(m, group)
        print("  浏览器中按住 W/S 前后、A/D 横移、Q/E 转向；松开停止。Ctrl+C 退出。")
    viewer = None
    if not args.headless and not args.gui:
        viewer = mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "BASE")
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 135.0, -25.0
        print("  按键: W/S 前后，A/D 横移，Q/E 转向，X 停止，R 重置，[ / ] 调高度")

    start_wall = time.perf_counter()
    step_count = 0
    min_height = float(data.qpos[2])
    max_tilt = 0.0
    measured_velocities = []
    try:
        while data.time < duration and (viewer is None or viewer.is_running()) and (runtime is None or runtime.is_running()):
            wall_step = time.perf_counter()
            state = None
            if runtime is not None:
                runtime.update_command()
                ui_command = runtime.config["command"]
                command[:] = [ui_command["linear_x"], ui_command["linear_y"], ui_command["yaw"]]
                height_command = ui_command["height"]
                state = runtime.runtime_control(model, data)
                reset_requested = reset_requested or runtime.consume_reset()
                kp, kd = state["kp"], state["kd"]
            if reset_requested:
                spawn = spawns[args.map] if runtime is None else {
                    "position": runtime.config["simulation"]["initial_position"],
                    "quaternion": runtime.config["simulation"]["initial_quaternion"],
                }
                reset_robot(model, data, default_mj, float(config["initial_base_height"]), history, spawn)
                last_action.fill(0.0)
                target_mj[:] = default_mj
                reset_requested = False
                step_count = 0
                motor_delay.reset()
                if runtime is not None:
                    runtime.reset_simulation_state()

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

            limits = torque_limits
            applied_target = target_mj
            strength = 1.0
            if state is not None:
                applied_target = motor_delay.apply(target_mj, state["motor_delay_ms"])
                strength = state["motor_strength"]
                limits = np.minimum(torque_limits, scale_torque_limits(torque_limits, state["torque_limit"]))
                runtime.apply_external_forces(model, data)
            torque = strength * (kp * (applied_target - q_mj) - kd * dq_mj)
            data.ctrl[:] = np.clip(torque, -limits, limits)
            if runtime is None:
                mujoco.mj_step(model, data)
            else:
                with runtime.model_lock:
                    mujoco.mj_step(model, data)
            step_count += 1

            quat = np.asarray(data.qpos[3:7])[[1, 2, 3, 0]]
            gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
            if data.time > 2.0:
                local_velocity = quat_rotate_inverse(quat, np.asarray(data.qvel[:3]))
                measured_velocities.append([local_velocity[0], local_velocity[1], data.qvel[5]])
            min_height = min(min_height, float(data.qpos[2]))
            max_tilt = max(max_tilt, float(np.arccos(np.clip(-gravity[2], -1.0, 1.0))))
            if step_count % int(round(1.0 / model.opt.timestep)) == 0:
                print(f"[SIM] t={data.time:5.1f}s h={data.qpos[2]:.3f} tilt={np.degrees(max_tilt):.1f}deg action=[{last_action.min():+.2f},{last_action.max():+.2f}]")
            if viewer is not None:
                viewer.sync()
            if not args.no_realtime:
                delay = model.opt.timestep - (time.perf_counter() - wall_step)
                if delay > 0: time.sleep(delay)
    except KeyboardInterrupt:
        print("\n[EXIT] 用户停止仿真")
    finally:
        if viewer is not None: viewer.close()
        if runtime is not None: runtime.close()
        scene_dir.cleanup()

    elapsed = time.perf_counter() - start_wall
    finite = np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
    print(f"[RESULT] finite={finite}, simulated={data.time:.2f}s, wall={elapsed:.2f}s, min_height={min_height:.3f}m, max_tilt={np.degrees(max_tilt):.1f}deg")
    if measured_velocities:
        mean_velocity = np.mean(measured_velocities, axis=0)
        print(f"[TRACKING] mean_vx={mean_velocity[0]:.3f}, mean_vy={mean_velocity[1]:.3f}, mean_wz={mean_velocity[2]:.3f}")
    stable = finite and min_height > 0.20 and max_tilt < np.radians(60)
    print(f"[VALIDATION] stable={stable} (height>0.20m, tilt<60deg)")
    return 0 if stable else 2


if __name__ == "__main__":
    raise SystemExit(main())
