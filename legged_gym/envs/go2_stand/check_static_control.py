#!/usr/bin/env python3
"""GPU preflight for policy-rate targets, delayed feedback and reset isolation."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import isaacgym  # noqa: F401 -- before torch
import torch
import numpy as np
import legged_gym.envs
from legged_gym.envs.go2_stand.go2_stand_config import Go2StandStaticCycleCfg, Go2StandCfgPPO
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
from rl.Stand import StandRunner
from go2_stand_control import shape_target


def main():
    args = get_args()
    args.task, args.headless = 'go2_stand', True
    args.num_envs = args.num_envs or 4096
    cfg = Go2StandStaticCycleCfg()
    cfg.seed = 1
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    env.reset()
    assert cfg.control.target_update_unit == 'policy' and abs(env.dt - .02) < 1e-7
    props = env.gym.get_actor_dof_properties(env.envs[0], env.actor_handles[0])
    assert (props['armature'] >= .001).all() and (props['armature'] <= .01).all()
    assert set(env.sensor_delay_steps.cpu().tolist()) == {0, 1, 2}
    print('Armature props / 50 Hz policy / feedback delay buckets: PASSED', flush=True)

    original = env._compute_torques
    calls, expected = [0], [None]
    def inspect(actions):
        if calls[0] == 0:
            expected[0] = shape_target(env._compute_poses(actions), env.filtered_target,
                                       env.dt, .02, 12.).clone()
        before = env.filtered_target.clone()
        result = original(actions)
        torch.testing.assert_close(env.filtered_target, expected[0], atol=1e-6, rtol=0)
        assert (env.filtered_target - before).abs().max() <= .240001
        calls[0] += 1
        return result
    env._compute_torques = inspect
    env.step(torch.randn_like(env.actions) * 3)
    env._compute_torques = original
    assert calls[0] == 20
    print('One target update, twenty fresh PD updates, 0.24 rad maximum target step: PASSED', flush=True)

    cfg.noise.add_noise = False
    env.history_dirty[:] = False
    env.sensor_delay_steps[:3] = torch.tensor([0, 1, 2], device=env.device)
    env.sensor_queue.zero_()
    env.sensor_queue[0, :, 6:18] = .11
    env.sensor_queue[1, :, 6:18] = .22
    env._sensor_queue_step = None
    env.compute_observations()
    frame = env.obs_buf.reshape(env.num_envs, 4, 49)[:, -1]
    for i, value in ((0, env.dof_pos[0]), (1, env.dof_pos[1].new_full((12,), .11)),
                     (2, env.dof_pos[2].new_full((12,), .22))):
        torch.testing.assert_close(frame[i, 9:21], (value - env.reference_dof_pos[i]) * env.obs_scales.dof_pos,
                                   atol=1e-6, rtol=0)
    queue = env.sensor_queue.clone()
    env.compute_observations()
    torch.testing.assert_close(env.sensor_queue, queue, atol=0, rtol=0)
    env.sensor_queue[:] = 99.
    env.reset_idx(torch.arange(3, device=env.device))
    env.compute_observations()
    assert (env.sensor_queue[:, :3].abs() < 10).all()
    assert torch.isfinite(env.obs_buf[:3]).all()
    print('Delayed physical channels / current reference / no sensor queue leakage across resets: PASSED', flush=True)

    env.reset_phase_steps[:] = 0
    lower = cfg.motion.quad_hold_s + cfg.motion.rise_s + cfg.motion.walk_s
    for t in (2.1, 4., 5.9, lower + .1, lower + 2., lower + 3.9):
        env.episode_length_buf[:] = round(t / env.dt)
        assert (env._transition_mask() == 1).all()
    for t in (0., 1., 7., 12., lower + 5., lower + 9.):
        env.episode_length_buf[:] = round(t / env.dt)
        assert not env._transition_mask().any()
    env.episode_length_buf[:] = round(5. / env.dt)
    env._update_task_state()
    for name in ('pitch_rate_tracking', 'pitch_overshoot', 'rear_hip_deviation', 'rear_load_imbalance'):
        cost = getattr(env, '_reward_' + name)()
        assert cost.shape == (env.num_envs,) and torch.isfinite(cost).all() and (cost >= 0).all()
    env.dof_pos[:, env.rear_hip_ids] = env.reference_dof_pos[:, env.rear_hip_ids]
    assert not env._reward_rear_hip_deviation().any()
    env.dof_pos[:, env.rear_hip_ids] += .8
    assert (env._reward_rear_hip_deviation() > 0).all()
    env.base_ang_vel[:, 1] = env.reference_pitch_rate
    assert not env._reward_pitch_rate_tracking().any()
    env.projected_gravity[:, 0] = env.reference_pitch.sin()
    env.projected_gravity[:, 2] = -env.reference_pitch.cos()
    assert not env._reward_pitch_overshoot().any()
    angle = env.reference_pitch - .3
    env.projected_gravity[:, 0], env.projected_gravity[:, 2] = angle.sin(), -angle.cos()
    assert (env._reward_pitch_overshoot() > 0).all()
    assert (env.friction_coeffs <= .65).float().mean() > .30
    cfg.noise.add_noise = True
    env.reset()
    train = Go2StandCfgPPO()
    train.policy.init_noise_std = .3
    train.policy.zero_init_actor_output = True
    with tempfile.TemporaryDirectory(prefix='go2_v8_preflight_') as logdir:
        runner = StandRunner(env, class_to_dict(train), logdir, device=env.device)
        runner.learn(8, init_at_random_ep_len=False)
        assert torch.isfinite(runner.actor_critic.actor(torch.zeros(1, 196, device=env.device))).all()
        assert runner.stand_config['control']['target_update_unit'] == 'policy'
    print('V9 PREFLIGHT PASSED: new stability rewards, friction coverage, transition masks, 4096-env control/reset checks, eight fresh PPO updates', flush=True)


if __name__ == '__main__':
    main()
