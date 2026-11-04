#!/usr/bin/env python3
"""Evaluate a full Go2 four-foot / rear-foot / four-foot policy cycle."""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

import isaacgym  # noqa: F401
import torch

import legged_gym.envs  # noqa: F401 -- register tasks
from legged_gym.envs.go2_stand.go2_stand_config import Go2StandCycleCfg
from legged_gym.utils import get_args, task_registry
from rl.Stand.actor_critic import StandActorCritic
from rl.Stand.config_utils import restore_stand_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--num_eval_envs", type=int, default=16)
    parser.add_argument("--velocity", nargs=3, type=float,
                        help="Evaluate one command instead of the standard six")
    parser.add_argument("--trace", action="store_true", help="Print half-second pose samples")
    parser.add_argument("--report", help="Write per-command measurements as JSON")
    parser.add_argument("--nominal", action="store_true", help="Disable physical randomization and noise")
    cli, remaining = parser.parse_known_args()
    if cli.num_eval_envs <= 0:
        parser.error("--num_eval_envs must be positive")
    sys.argv = [sys.argv[0], *remaining]
    args = get_args()
    args.task = "go2_stand_cycle"
    args.headless = True
    args.num_envs = cli.num_eval_envs

    checkpoint = torch.load(cli.model, map_location="cpu")
    metadata = checkpoint["stand_config"]
    if not metadata["motion"]["cycle"]:
        parser.error("Expected a go2_stand_cycle checkpoint")
    cfg = Go2StandCycleCfg()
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

    motion = cfg.motion
    walk_start = int(round((motion.quad_hold_s + motion.rise_s) / env.dt))
    walk_end = int(round((motion.quad_hold_s + motion.rise_s + motion.walk_s) / env.dt))
    lower_end = int(round((motion.quad_hold_s + motion.rise_s + motion.walk_s
                           + motion.lower_s) / env.dt))
    steps = env.max_episode_length
    scenarios = ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (-0.15, 0.0, 0.0),
                 (0.0, 0.1, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, 0.3))
    if cli.velocity is not None:
        scenarios = (tuple(cli.velocity),)
    results = []
    with torch.inference_mode():
        for command in scenarios:
            env.set_commands(command)
            env.reset_buf[:] = 1
            obs = env.reset()
            alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            first_failure = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            speed_sum = torch.zeros(3, device=env.device)
            speed_count = 0
            for step in range(1, steps + 1):
                actions = policy.act_inference(obs["obs"])
                obs, _, done, _ = env.step(actions)
                failed = done & ~env.time_out_buf & alive
                first_failure[failed] = step
                alive &= ~failed
                if cli.trace and step % 25 == 0:
                    print(f"t={step * env.dt:.2f} z={env.root_states[0, 2].item():.3f} "
                          f"gravity_x={env.projected_gravity[0, 0].item():.3f} "
                          f"ref_x={env.reference_gravity[0, 0].item():.3f} "
                          f"q_error={(env.dof_pos[0] - env.reference_dof_pos[0]).abs().mean().item():.3f} "
                          f"action_norm={env.actions[0].norm().item():.2f}", flush=True)
                if walk_start < step <= walk_end:
                    speed = torch.cat((env.heading_velocity[:, :2],
                                       env.world_yaw_rate[:, None]), dim=1)
                    speed_sum += speed[alive].sum(dim=0)
                    speed_count += int(alive.sum())
            failures = first_failure[first_failure > 0]
            stages = (
                int((failures <= walk_start).sum()),
                int(((failures > walk_start) & (failures <= walk_end)).sum()),
                int(((failures > walk_end) & (failures <= lower_end)).sum()),
                int((failures > lower_end).sum()),
            )
            actual = (speed_sum / max(1, speed_count)).tolist()
            results.append(dict(command=list(command), velocity=actual,
                                complete=int(alive.sum()), num_envs=env.num_envs,
                                failure_stages=list(stages)))
            print(f"command={command} complete={int(alive.sum())}/{env.num_envs} "
                  f"fail[quad+rise,walk,lower,quad]={stages} "
                  f"walk_velocity={[round(v, 3) for v in actual]}", flush=True)
    if cli.report:
        os.makedirs(os.path.dirname(os.path.abspath(cli.report)), exist_ok=True)
        with open(cli.report, "w") as stream:
            json.dump(results, stream, indent=2)


if __name__ == "__main__":
    main()
