#!/usr/bin/env python3
"""Headless command-tracking benchmark for 196-D Go2 stand checkpoints."""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

import isaacgym  # noqa: F401
import torch

import legged_gym.envs  # noqa: F401 -- register tasks
from legged_gym.envs.go2_stand.go2_stand_config import Go2StandCfg
from legged_gym.utils import get_args, task_registry
from rl.Stand.actor_critic import StandActorCritic
from rl.Stand.config_utils import restore_stand_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--num_eval_envs", type=int, default=16)
    parser.add_argument("--report", help="Write per-command measurements as JSON")
    parser.add_argument("--nominal", action="store_true", help="Disable physical randomization and noise")
    cli, remaining = parser.parse_known_args()
    if cli.steps <= 0 or cli.num_eval_envs <= 0:
        parser.error("--steps and --num_eval_envs must be positive")
    sys.argv = [sys.argv[0], *remaining]
    args = get_args()
    args.task = "go2_stand"
    args.headless = True
    args.num_envs = cli.num_eval_envs

    checkpoint = torch.load(cli.model, map_location="cpu")
    metadata = checkpoint["stand_config"]
    if metadata["motion"]["cycle"] or metadata["commands"]["balance_only"]:
        parser.error("Expected a walking checkpoint")
    cfg = Go2StandCfg()
    restore_stand_environment(cfg, metadata)
    if cli.nominal:
        for name in ("randomize_friction", "randomize_base_mass", "randomize_center",
                     "randomize_joint_friction", "randomize_motor_strength",
                     "randomize_damping", "randomize_lag_timesteps", "randomize_armature",
                     "randomize_observation_delay"):
            setattr(cfg.domain_rand, name, False)
        cfg.noise.add_noise = False
    cfg.seed = args.seed if args.seed is not None else 1
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    policy = StandActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions,
                              **metadata["policy"]).to(env.device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    policy.eval()

    print("command [vx, vy, yaw] | actual [vx, vy, yaw] | early resets / env | minimum height")
    results = []
    with torch.inference_mode():
        for command in ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (-0.15, 0.0, 0.0),
                        (0.0, 0.1, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, 0.3)):
            env.set_commands(command)
            env.reset_buf[:] = 1
            obs = env.reset()
            velocity_sum = torch.zeros(3, device=env.device)
            early_resets = 0
            minimum_height = float("inf")
            for _ in range(cli.steps):
                actions = policy.act_inference(obs["obs"])
                obs, _, done, _ = env.step(actions)
                velocity_sum += torch.cat((env.heading_velocity[:, :2],
                                           env.world_yaw_rate[:, None]), dim=1).mean(0)
                early_resets += int((done & ~env.time_out_buf).sum().item())
                minimum_height = min(minimum_height, env.root_states[:, 2].min().item())
            actual = (velocity_sum / cli.steps).tolist()
            results.append(dict(command=list(command), velocity=actual,
                                early_resets=early_resets, num_envs=cli.num_eval_envs,
                                minimum_height=minimum_height))
            print(f"{command} | {[round(v, 3) for v in actual]} | "
                  f"{early_resets}/{cli.num_eval_envs} | {minimum_height:.3f} m", flush=True)
    if cli.report:
        os.makedirs(os.path.dirname(os.path.abspath(cli.report)), exist_ok=True)
        with open(cli.report, "w") as stream:
            json.dump(results, stream, indent=2)


if __name__ == "__main__":
    main()
