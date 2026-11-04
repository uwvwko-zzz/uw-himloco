"""Short headless stability check for the DS006 asset and nominal pose."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import isaacgym  # must be imported before torch
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry


def main():
    command_x = 0.5
    command_height = 0.32
    for flag, target in (("--diag-x", "x"), ("--diag-height", "height")):
        if flag in sys.argv:
            index = sys.argv.index(flag)
            value = float(sys.argv[index + 1])
            del sys.argv[index:index + 2]
            if target == "x":
                command_x = value
            else:
                command_height = value

    args = get_args()
    env_cfg, train_cfg = task_registry.get_cfgs("ds")
    env_cfg.env.num_envs = 4
    env_cfg.noise.add_noise = False
    env_cfg.commands.ranges.lin_vel_x = [0.0, 0.0]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.domain_rand.randomize_payload_mass = False
    env_cfg.domain_rand.randomize_com_displacement = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_motor_strength = False
    env_cfg.domain_rand.randomize_kp = False
    env_cfg.domain_rand.randomize_kd = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.disturbance = False

    env, _ = task_registry.make_env("ds", args, env_cfg=env_cfg)
    obs, _ = env.reset()
    env.commands[:, 0] = command_x
    env.commands[:, 1:3] = 0.0
    env.commands[:, 4] = command_height
    body_names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
    print("DOFs:", env.dof_names)
    print("feet:", [body_names[i] for i in env.feet_indices.cpu().tolist()])
    print("termination bodies:", [body_names[i] for i in env.termination_contact_indices.cpu().tolist()])
    print("default q:", env.default_dof_pos[0].cpu().tolist())
    print("reset q:", env.dof_pos[0].cpu().tolist())

    if args.model:
        train_cfg.runner.resume = False
        runner, _ = task_registry.make_alg_runner(
            env=env, name="ds", args=args, train_cfg=train_cfg
        )
        # Load explicitly onto the selected device so this diagnostic can also
        # inspect CUDA-trained checkpoints with CPU PhysX.
        checkpoint = torch.load(args.model, map_location=env.device)
        runner.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"])
        policy = runner.get_inference_policy(device=env.device)
        actions = policy(obs.detach())
        print("policy:", args.model)
    else:
        policy = None
        actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)

    hip_indices = [i for i, name in enumerate(env.dof_names) if "1J" in name]
    print("hip order:", [env.dof_names[i] for i in hip_indices])
    print("command:", command_x, command_height)
    contact_sum = torch.zeros((env.num_envs, len(env.feet_indices)), device=env.device)
    base_height_sum = torch.zeros(env.num_envs, device=env.device)
    relative_foot_height_sum = torch.zeros_like(contact_sum)
    completed_steps = 0
    for step in range(100):
        env.commands[:, 0] = command_x
        env.commands[:, 1:3] = 0.0
        env.commands[:, 4] = command_height
        obs, _, _, dones, _, _, _ = env.step(actions)
        contact_sum += (env.contact_forces[:, env.feet_indices, 2] > 1.0).float()
        base_height_sum += env.root_states[:, 2]
        relative_foot_height_sum += env.root_states[:, 2].unsqueeze(1) - env.feet_pos[:, :, 2]
        completed_steps += 1
        if policy is not None:
            actions = policy(obs.detach())
        if step < 10 or (step + 1) % 10 == 0:
            print(
                f"step={step + 1:02d}",
                f"base_z={env.root_states[:, 2].cpu().tolist()}",
                f"gravity_xy={env.projected_gravity[0, :2].cpu().tolist()}",
                f"done={dones.cpu().tolist()}",
                f"hip_action={actions[0, hip_indices].cpu().tolist()}",
                f"hip_q={env.dof_pos[0, hip_indices].cpu().tolist()}",
                f"feet_xyz={env.feet_pos[0].cpu().tolist()}",
            )
    print("mean_base_height:", (base_height_sum / completed_steps).cpu().tolist())
    print("contact_ratio:", (contact_sum / completed_steps).cpu().tolist())
    print("mean_base_to_foot:", (relative_foot_height_sum / completed_steps).cpu().tolist())


if __name__ == "__main__":
    # Example: python legged_gym/envs/ds/diagnose_ds.py --task=ds --headless
    main()
