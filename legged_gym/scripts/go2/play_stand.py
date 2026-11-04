#!/usr/bin/env python3
"""View a 196-observation Go2 rear-foot stand policy in Isaac Gym."""

import argparse
import os
import sys
import threading
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'mujoco', 'go2', 'stand'))
from manual_cycle import ManualCycle

import isaacgym  # noqa: F401 -- must load before torch
import torch

import legged_gym.envs  # noqa: F401 -- register tasks
from legged_gym.envs.go2_stand import (
    Go2StandBalanceCfg, Go2StandCfg, Go2StandCycleCfg,
)
from legged_gym.utils import get_args, task_registry
from rl.Stand import StandActorCritic
from rl.Stand.config_utils import restore_stand_environment


class VelocityKeys:
    def __init__(self, initial, manual=False):
        from pynput import keyboard

        self.value = list(initial)
        self.lock = threading.Lock()
        self.dirty = False
        self.quit = False
        self.toggles = 0
        self.space_down = False

        def on_press(key):
            if key == keyboard.Key.esc:
                with self.lock:
                    self.quit = True
                return False
            try:
                letter = key.char.lower()
            except AttributeError:
                letter = " " if key == keyboard.Key.space else ""
            changes = {
                "w": (0, 0.05), "s": (0, -0.05),
                "a": (1, 0.05), "d": (1, -0.05),
                "q": (2, 0.05), "e": (2, -0.05),
            }
            with self.lock:
                if letter == " ":
                    if manual:
                        if not self.space_down:
                            self.toggles += 1
                        self.space_down = True
                        return
                    self.value[:] = [0.0, 0.0, 0.0]
                elif letter in changes:
                    axis, delta = changes[letter]
                    self.value[axis] += delta
                else:
                    return
                self.dirty = True

        def on_release(key):
            if key == keyboard.Key.space:
                with self.lock:
                    self.space_down = False

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

    def consume(self):
        with self.lock:
            if not self.dirty:
                return None
            self.dirty = False
            return self.value.copy()

    def stop(self):
        self.listener.stop()

    def consume_toggles(self):
        with self.lock:
            count, self.toggles = self.toggles, 0
            return count

    def should_quit(self):
        with self.lock:
            return self.quit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="196-input stand checkpoint")
    parser.add_argument("--velocity", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                        metavar=("VX", "VY", "YAW"))
    parser.add_argument("--steps", type=int, default=0,
                        help="Policy steps; 0 runs until the viewer closes")
    parser.add_argument('--auto-cycle', action='store_true', help='Use the original timed cycle')
    play_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    args = get_args()
    if args.num_envs is None:
        args.num_envs = 1
    if args.num_envs != 1:
        parser.error("Playback requires --num_envs=1")
    if args.headless and play_args.steps <= 0:
        parser.error("Headless playback requires --steps")

    checkpoint = torch.load(play_args.model, map_location="cpu")
    metadata = checkpoint.get("stand_config")
    if metadata is None:
        raise ValueError("Expected a 196-input go2_stand checkpoint with stand_config")
    if metadata["motion"]["cycle"]:
        args.task, cfg = "go2_stand_cycle", Go2StandCycleCfg()
    elif metadata["commands"]["balance_only"]:
        args.task, cfg = "go2_stand_balance", Go2StandBalanceCfg()
    else:
        args.task, cfg = "go2_stand", Go2StandCfg()
    restore_stand_environment(cfg, metadata)
    cfg.seed = args.seed if args.seed is not None else 1

    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    policy = StandActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions,
                              **metadata["policy"]).to(env.device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    policy.eval()
    env.set_commands(play_args.velocity)
    manual = bool(metadata['motion']['cycle'] and not args.headless and not play_args.auto_cycle)
    cycle = ManualCycle(metadata['motion'], metadata.get('rewards', {}), metadata['episode_length_s']) if manual else None
    keys = None if args.headless else VelocityKeys(play_args.velocity, manual=manual)
    print(f"Task: {args.task}; checkpoint iteration: {checkpoint.get('iteration')}")
    print('SPACE: 四足/双足切换, ESC: quit' if manual else
          "W/S: forward, A/D: sideways, Q/E: turn, SPACE: stop, ESC: quit")
    try:
        obs = env.reset()
        if manual:
            original_post_step = env.post_physics_step

            def manual_post_step(self):
                old_mode = cycle.mode
                cycle.advance(self.dt)
                phase_step = round(cycle.phase_time / self.dt)
                # The original post step increments the phase counter once.
                self.episode_length_buf[:] = phase_step - 1
                self.reset_phase_steps[:] = phase_step - round(cycle.elapsed / self.dt)
                original_post_step()
                if cycle.mode != old_mode:
                    print('[HOLD]', cycle.mode)

            env.post_physics_step = types.MethodType(manual_post_step, env)
            env.episode_length_buf[:] = 0
        step = 0
        early_resets = 0
        timeouts = 0
        min_height = float("inf")
        with torch.inference_mode():
            while play_args.steps == 0 or step < play_args.steps:
                if keys is not None:
                    if keys.should_quit():
                        break
                    command = keys.consume()
                    if command is not None:
                        env.set_commands(command)
                        print("Command:", [round(v, 2) for v in command])
                    if manual:
                        for _ in range(keys.consume_toggles()):
                            if cycle.toggle():
                                print('[SPACE]', cycle.mode)
                                phase_step = round(cycle.phase_time / env.dt)
                                env.episode_length_buf[:] = phase_step
                                env.reset_phase_steps[:] = phase_step
                                # Refresh only the newest history frame after the command.
                                past = env.history[:, :-1].clone()
                                env.compute_observations()
                                env.history[:, :-1] = past
                                env.obs_buf = env.history.reshape(env.num_envs, -1)
                                obs['obs'] = env.obs_buf
                            else:
                                print('[SPACE] 正在切换，忽略重复指令')
                actions = policy.act_inference(obs["obs"])
                obs, _, dones, _ = env.step(actions)
                step += 1
                min_height = min(min_height, env.root_states[0, 2].item())
                if bool(dones[0]):
                    if manual:
                        cycle = ManualCycle(metadata['motion'], metadata.get('rewards', {}), metadata['episode_length_s'])
                    if bool(env.time_out_buf[0]):
                        timeouts += 1
                    else:
                        early_resets += 1
                if step % 100 == 0:
                    print(f"step={step} base_z={env.root_states[0, 2].item():.3f}m "
                          f"reset={bool(dones[0])}")
        print(f"steps={step} early_resets={early_resets} timeouts={timeouts} "
              f"min_base_z={min_height:.3f}m")
    finally:
        if keys is not None:
            keys.stop()


if __name__ == "__main__":
    main()
