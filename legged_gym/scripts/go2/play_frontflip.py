#!/usr/bin/env python3
"""Interactive Isaac Gym validation for a trained Go2 front-flip policy."""

import argparse
import os
import sys

# Allow running this file directly from a source checkout without requiring
# ``pip install -e .`` first.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import isaacgym  # noqa: F401
import torch

from legged_gym.envs.dog.play import Keyboard, _load_checkpoint, _make_nominal
from legged_gym.envs.go2_frontflip import (
    Go2FrontflipCfg,
    Go2FrontflipCfgPPO,
)
from legged_gym.utils import task_registry
from legged_gym.utils.helpers import class_to_dict, get_args
from rl.Backflip import AsymmetricActorCritic


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize a Go2 front-flip checkpoint."
    )
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--num_envs", default=1, type=int)
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--randomized", action="store_true")
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return args


def main():
    play_args = _parse_args()
    sim_args = get_args()
    sim_args.task = "go2_frontflip"
    sim_args.headless = False
    sim_args.num_envs = play_args.num_envs
    sim_args.seed = play_args.seed

    env_cfg = Go2FrontflipCfg()
    train_cfg = Go2FrontflipCfgPPO()
    env_cfg.seed = play_args.seed
    env_cfg.env.num_envs = play_args.num_envs
    if not play_args.randomized:
        _make_nominal(env_cfg)

    env, _ = task_registry.make_env(
        "go2_frontflip", args=sim_args, env_cfg=env_cfg
    )
    if not play_args.randomized:
        env.env_delay_steps.fill_(1)

    actor_critic = AsymmetricActorCritic(
        env.num_obs,
        env.num_privileged_obs,
        env.num_actions,
        **class_to_dict(train_cfg.policy),
    ).to(sim_args.rl_device)
    model_path, iteration = _load_checkpoint(
        actor_critic, play_args.model, sim_args.rl_device
    )
    obs_dict = env.reset()
    if not play_args.randomized:
        env.env_delay_steps.fill_(1)

    def disable_automatic_reset():
        env.time_out_buf.zero_()
        env.reset_buf.zero_()

    env.check_termination = disable_automatic_reset
    keyboard = Keyboard()
    keyboard.start()
    active = False
    hold_phase = 0
    step = 0

    print("=" * 72)
    print(f"Go2 model      : {os.path.abspath(model_path)}")
    print(f"Iteration      : {iteration}")
    print("Controls       : SPACE one front flip | P reset | ESC quit")
    print(
        "Physics mode   : "
        + ("randomized" if play_args.randomized else "nominal, 20-ms delay")
    )
    print("=" * 72)
    try:
        while keyboard.running:
            if env.viewer is not None and env.gym.query_viewer_has_closed(
                env.viewer
            ):
                break
            if keyboard.consume_reset():
                obs_dict = env.reset()
                if not play_args.randomized:
                    env.env_delay_steps.fill_(1)
                active = False
                hold_phase = 0
                print("[P] robot and phase reset")
            if keyboard.consume_trigger() and not active:
                # Phase zero is only a one-step initial condition in training;
                # repeatedly evaluating the phase-zero policy while waiting
                # makes the robot slowly collapse. Start every requested flip
                # from the same physical state used at training reset.
                obs_dict = env.reset()
                if not play_args.randomized:
                    env.env_delay_steps.fill_(1)
                env.episode_length_buf.zero_()
                env.compute_observations()
                obs_dict = env.get_observations()
                active = True
                print("[SPACE] Go2 front flip triggered")

            with torch.inference_mode():
                if not active and hold_phase == 0:
                    # Zero action means the configured default joint pose.
                    # It provides a stable pre-trigger waiting state without
                    # advancing the learned phase-conditioned maneuver.
                    actions = torch.zeros(
                        env.num_envs,
                        env.num_actions,
                        device=sim_args.rl_device,
                    )
                else:
                    actor_obs = obs_dict["obs"].to(sim_args.rl_device)
                    actions = (
                        actor_critic.act(actor_obs)
                        if play_args.sampled
                        else actor_critic.act_inference(actor_obs)
                    )
                obs_dict, rewards, _, _ = env.step(actions.detach())

            if active and env.episode_length_buf[0] >= env.max_episode_length:
                active = False
                hold_phase = int(env.max_episode_length)
                print("[FRONTFLIP] cycle complete; RL continues holding")
            if not active:
                env.episode_length_buf[:] = hold_phase
                env.compute_observations()
                obs_dict = env.get_observations()

            if step % 10 == 0:
                phase = env.episode_length_buf[0].item() * env.dt
                print(
                    f"step {step:5d} | "
                    f"{'FLIP' if active else 'WAIT':4s} | "
                    f"phase {phase:4.2f}s | "
                    f"base_z {env.root_states[0, 2].item():5.3f}m | "
                    f"pitch_rate {env.base_ang_vel[0, 1].item():+6.3f} | "
                    f"reward {rewards[0].item():+7.3f}",
                    flush=True,
                )
            step += 1
    finally:
        keyboard.stop()


if __name__ == "__main__":
    main()
