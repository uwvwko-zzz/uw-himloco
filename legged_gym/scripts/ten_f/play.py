"""在原 Isaac Gym 环境播放 10f 策略；键盘只修改 RL 的速度命令。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "rsl_rl"))

import isaacgym
from isaacgym import gymapi, gymtorch
import torch

from legged_gym.envs import *
from legged_gym.ten_f_compat.utils import get_args, task_registry


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--policy", type=Path, default=ROOT / "mujoco/ten_f/policies/jqg_framework_20261011/iteration_5000/policy_5000.pt")
    parser.add_argument("--level", type=int, choices=range(10), default=9)
    parser.add_argument("--direction", choices=["ascent", "descent"], default="ascent")
    parser.add_argument("--vx", type=float, default=0.6)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="0: 播放直到窗口关闭")
    opts, remaining = parser.parse_known_args()
    if not opts.policy.is_file():
        parser.error("策略文件不存在: {}".format(opts.policy))
    sys.argv = [sys.argv[0]] + remaining
    args = get_args()
    args.task, args.num_envs = "10f", 1
    cfg, _ = task_registry.get_cfgs("10f")
    cfg.commands.curriculum = False
    cfg.commands.heading_command = False
    cfg.commands.resampling_time = 10000.0
    cfg.terrain.curriculum = True  # 仍由原 Terrain 接口生成全部课程地形。
    cfg.viewer.debug_viz = False
    if not opts.randomize:
        for name in ["randomize_payload_mass", "randomize_com_displacement", "randomize_link_mass", "randomize_friction", "randomize_kp", "randomize_kd", "randomize_motor_strength", "randomize_external_disturbance", "push_robots", "disturbance", "delay"]:
            setattr(cfg.domain_rand, name, False)
        cfg.noise.add_noise = False
    env, _ = task_registry.make_env("10f", args=args, env_cfg=cfg)
    env.cfg.terrain.curriculum = False  # 播放固定楼高，避免自动升降级。
    if opts.randomize:
        env.common_step_counter = cfg.domain_rand.external_disturbance_curriculum_steps
    policy = torch.jit.load(str(opts.policy), map_location=env.device).eval()
    ids = torch.arange(1, device=env.device)
    held, automatic, completed_wait = set(), True, 0

    def set_command():
        env.commands[:] = 0.0
        if automatic:
            env.commands[0, :3] = torch.tensor([opts.vx, opts.vy, opts.yaw], device=env.device)
        else:
            env.commands[0, 0] = 0.6 * (("W" in held) - ("S" in held))
            env.commands[0, 1] = 0.6 * (("A" in held) - ("D" in held))
            env.commands[0, 2] = 0.8 * (("Q" in held) - ("E" in held))
        if completed_wait:
            env.commands[0, :3] = 0.0
        env.commands[0, 4] = 0.39

    def reset():
        nonlocal completed_wait
        completed_wait = 0
        terrain_type = 4 if opts.direction == "ascent" else 10
        env.terrain_levels[:] = opts.level
        env.terrain_types[:] = terrain_type
        env.env_origins[:] = env.terrain_origins[opts.level, terrain_type]
        env.reset_idx(ids)
        # 普通播放从默认姿态、中央平台开始；--randomize 保留训练的随机出生状态。
        if not opts.randomize:
            env.root_states[:, :3] = env.env_origins + torch.tensor([0., 0., .42], device=env.device)
            env.root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.], device=env.device)
            env.root_states[:, 7:] = 0.
            env.dof_pos[:] = env.default_dof_pos
            env.dof_vel[:] = 0.
        env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env.root_states))
        env.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state))
        env.actions[:] = 0.; env.last_actions[:] = 0.; env.last_last_actions[:] = 0.
        env.last_dof_vel[:] = 0.; env.obs_buf[:] = 0.
        env.base_quat[:] = env.root_states[:, 3:7]
        from isaacgym.torch_utils import quat_rotate_inverse
        env.projected_gravity[:] = quat_rotate_inverse(env.base_quat, env.gravity_vec)
        env.base_ang_vel[:] = quat_rotate_inverse(env.base_quat, env.root_states[:, 10:13])
        env.base_lin_vel[:] = quat_rotate_inverse(env.base_quat, env.root_states[:, 7:10])
        env.measured_heights = env._get_heights()
        set_command(); env.compute_observations()
        actual_height = int((.05 + .18 * opts.level / cfg.terrain.num_rows) / cfg.terrain.vertical_scale) * cfg.terrain.vertical_scale
        print("楼梯: {}，实际台阶 {:.1f} cm，物理 dt={}，策略周期={} s".format(opts.direction, actual_height * 100, cfg.sim.dt, env.dt), flush=True)

    bindings = {name: getattr(gymapi, "KEY_" + name) for name in ["W", "S", "A", "D", "Q", "E", "SPACE", "R", "P", "G", "1", "2", "3"]}
    if env.viewer:
        for name, key in bindings.items():
            env.gym.subscribe_viewer_keyboard_event(env.viewer, key, name)
    print("模型: {}".format(opts.policy.resolve()), flush=True)
    print("W/S 前后，A/D 侧移，Q/E 转向；空格零命令；P 连续前进；R 重置；1/2/3=10/15.5/21cm；G 上下楼；Esc 退出。", flush=True)
    try:
        reset()
        step = 0
        while opts.steps == 0 or step < opts.steps:
            if env.viewer:
                if env.gym.query_viewer_has_closed(env.viewer):
                    break
                for event in env.gym.query_viewer_action_events(env.viewer):
                    name = event.action
                    if name in ["W", "S", "A", "D", "Q", "E"]:
                        if event.value > 0:
                            automatic = False; completed_wait = 0; held.add(name)
                        else:
                            held.discard(name)
                    elif event.value > 0:
                        if name == "QUIT":
                            return
                        if name == "SPACE":
                            automatic = False; completed_wait = 0; held.clear()
                        elif name == "P":
                            automatic = True; completed_wait = 0; held.clear()
                        elif name == "R":
                            reset()
                        elif name in ["1", "2", "3"]:
                            opts.level = {"1": 3, "2": 6, "3": 9}[name]; reset()
                        elif name == "G":
                            opts.direction = "descent" if opts.direction == "ascent" else "ascent"; reset()
                        elif name == "toggle_viewer_sync":
                            env.enable_viewer_sync = not env.enable_viewer_sync
                position = env.root_states[0, :3].detach().cpu().numpy()
                env.set_camera(position + [-3.5, -4., 2.6], position + [1., 0., .1])
            set_command()
            with torch.inference_mode():
                actions = policy(env.get_observations())
            result = env.step(actions)
            step += 1
            if not torch.isfinite(env.root_states).all():
                raise RuntimeError("仿真状态出现非有限值")
            if bool(result[3][0]):
                reset()
            elif completed_wait:
                completed_wait -= 1
                if completed_wait == 0:
                    reset()
            elif automatic and torch.linalg.vector_norm(env.root_states[0, :2] - env.env_origins[0, :2]) > 3.9:
                print("本段播放结束，返回中央平台。", flush=True)
                completed_wait = 25
        print("播放结束：{} 步".format(step), flush=True)
    finally:
        if env.viewer:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
