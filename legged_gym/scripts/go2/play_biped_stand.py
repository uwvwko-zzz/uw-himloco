#!/usr/bin/env python3
"""Switch Go2 between four-foot and rear-foot standing with SPACE."""

import argparse
import os
import sys
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)

import isaacgym  # noqa: F401 -- must precede torch
import torch

import legged_gym.envs  # noqa: F401 -- register tasks
from legged_gym.envs.go2_sit import Go2BipedCycleCfg, Go2BipedCycleCfgPPO
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
from rl.Backflip.actor_critic import AsymmetricActorCritic


class SpaceKey:
    def __init__(self):
        from pynput import keyboard

        self._pressed = False
        self._requested = False
        self._lock = threading.Lock()

        def on_press(key):
            if key == keyboard.Key.space:
                with self._lock:
                    if not self._pressed:
                        self._requested = True
                    self._pressed = True

        def on_release(key):
            if key == keyboard.Key.space:
                with self._lock:
                    self._pressed = False

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

    def consume(self):
        with self._lock:
            requested = self._requested
            self._requested = False
        return requested

    def stop(self):
        self.listener.stop()


def main():
    parser = argparse.ArgumentParser(description="SPACE: four feet / rear feet")
    parser.add_argument("--model", "--checkpoint_model", dest="model", required=True)
    parser.add_argument("--steps", type=int, default=0, help="0 runs until viewer closes")
    play_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    args = get_args()
    args.task = "go2_sit"
    if args.num_envs is None:
        args.num_envs = 1
    if args.num_envs != 1:
        raise ValueError("Interactive SPACE control requires --num_envs=1")

    env_cfg = Go2BipedCycleCfg()
    env_cfg.seed = args.seed if args.seed is not None else 1
    env_cfg.motion.biped_reset_probability = 0.0
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    policy = AsymmetricActorCritic(
        env.num_obs, env.num_privileged_obs, env.num_actions,
        **class_to_dict(Go2BipedCycleCfgPPO.policy),
    ).to(env.device)
    checkpoint = torch.load(play_args.model, map_location=env.device)
    weights = checkpoint["model_state_dict"]
    if weights["actor.0.weight"].shape[1] != env.num_obs:
        raise ValueError(
            "SPACE switching needs the former go2_stand / current go2_sit checkpoint (56 observations). "
            "The old go2_biped_stand checkpoint only supports holding the biped pose."
        )
    policy.load_state_dict(weights)
    policy.eval()

    motion = env_cfg.motion
    def tick(seconds):
        return int(round(seconds / env.dt))

    rise_start = tick(motion.quad_hold_s)
    rise_end = tick(motion.quad_hold_s + motion.rise_s)
    lower_start = tick(motion.quad_hold_s + motion.rise_s + motion.biped_hold_s)
    lower_end = tick(motion.quad_hold_s + motion.rise_s
                     + motion.biped_hold_s + motion.lower_s)
    phase_end = tick(motion.phase_duration_s)

    keys = None if args.headless else SpaceKey()
    state = "quad"
    obs = env.reset()
    print("四足站立。按空格起身，再按空格回到四足；ESC 退出。")
    try:
        with torch.inference_mode():
            step = 0
            while play_args.steps == 0 or step < play_args.steps:
                if keys is not None and keys.consume():
                    if state == "quad":
                        state = "rising"
                        env.episode_length_buf.fill_(rise_start)
                        print("切换到双足站立")
                    elif state == "biped":
                        state = "lowering"
                        env.episode_length_buf.fill_(lower_start)
                        print("切换到四足站立")

                if state == "quad":
                    if env.episode_length_buf.item() >= lower_end:
                        env.episode_length_buf.clamp_(max=phase_end)
                    else:
                        env.episode_length_buf.zero_()
                elif state == "rising" and env.episode_length_buf.item() >= rise_end:
                    state = "biped"
                elif state == "biped":
                    env.episode_length_buf.clamp_(max=lower_start - 1)
                elif state == "lowering" and env.episode_length_buf.item() >= lower_end:
                    state = "quad"
                    env.episode_length_buf.fill_(lower_end)

                # The virtual clock controls both the position reference and
                # the phase observation used by the actor.
                env.compute_observations()
                obs["obs"] = torch.clamp(env.obs_buf, -env.clip_obs, env.clip_obs)
                obs, _, done, _ = env.step(policy.act_inference(obs["obs"]))
                if done.any():
                    state = "quad"
                step += 1
    finally:
        if keys is not None:
            keys.stop()


if __name__ == "__main__":
    main()
