"""10f 训练入口；使用与 jqg 相同的注册环境和 PPO 设置。"""
import argparse
import copy
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]/'rsl_rl'))
import isaacgym
import torch
from legged_gym.envs import *
from legged_gym.ten_f_compat.utils import get_args, task_registry, class_to_dict


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--warm-start')
    parser.add_argument('--resume-checkpoint', type=Path)
    parser.add_argument('--resume-context', type=Path)
    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]]+remaining
    args = get_args()
    args.task = '10f'
    if extra.resume_checkpoint and (extra.warm_start or args.resume):
        raise ValueError('Choose one checkpoint loading mode')
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    runner, cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    if extra.warm_start and args.resume:
        raise ValueError('Choose warm-start or resume')
    if extra.warm_start:
        runner.load(extra.warm_start, load_optimizer=False)
        runner.current_learning_iteration = 0
        with torch.no_grad():
            runner.alg.actor_critic.std.fill_(cfg.policy.init_noise_std)
        print('10f warm-started policy weights; new optimizer and iteration counter.')
    resume_report = None
    if extra.resume_checkpoint:
        checkpoint = torch.load(str(extra.resume_checkpoint), map_location=runner.device)
        previous_cfg = json.loads(extra.resume_checkpoint.with_name('configuration.json').read_text())
        assert previous_cfg['environment'] == class_to_dict(env_cfg), 'Environment parameters changed'
        for section in ('policy', 'algorithm'):
            assert previous_cfg['training'][section] == class_to_dict(getattr(cfg, section)), section
        runner.load(str(extra.resume_checkpoint), load_optimizer=True)

        def assert_same(actual, expected):
            if torch.is_tensor(expected):
                assert torch.equal(actual.cpu(), expected.cpu())
            elif isinstance(expected, dict):
                assert actual.keys() == expected.keys()
                for key in expected:
                    assert_same(actual[key], expected[key])
            elif isinstance(expected, (list, tuple)):
                assert len(actual) == len(expected)
                for a, b in zip(actual, expected):
                    assert_same(a, b)
            else:
                assert actual == expected

        assert_same(runner.alg.actor_critic.state_dict(), checkpoint['model_state_dict'])
        assert_same(runner.alg.optimizer.state_dict(), checkpoint['optimizer_state_dict'])
        estimator = runner.alg.actor_critic.estimator
        assert_same(estimator.optimizer.state_dict(), checkpoint['estimator_optimizer_state_dict'])
        assert runner.alg.optimizer.state and estimator.optimizer.state
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        estimator.learning_rate = estimator.optimizer.param_groups[0]['lr']
        context = (checkpoint.get('infos') or {}).get('training_state')
        if context is None:
            if not extra.resume_context:
                raise ValueError('Legacy checkpoint requires explicit resume context')
            context = json.loads(extra.resume_context.read_text())
            assert Path(context['checkpoint']).resolve() == extra.resume_checkpoint.resolve()
        runner.current_learning_iteration = context['completed_iterations']
        runner.tot_timesteps = context['total_timesteps']
        runner.tot_time = context['total_time']
        env.common_step_counter = context['common_step_counter']
        env.command_ranges = copy.deepcopy(context['command_ranges'])
        env._resample_commands(torch.arange(env.num_envs, device=env.device))
        if 'terrain_levels' in context:
            env.terrain_levels[:] = torch.as_tensor(context['terrain_levels'], device=env.device)
            env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
            env.reset()
        cfg.runner.resume = True
        cfg.runner.resume_path = str(extra.resume_checkpoint)
        resume_report = {
            'checkpoint': str(extra.resume_checkpoint),
            'completed_iterations': runner.current_learning_iteration,
            'target_iterations': cfg.runner.max_iterations,
            'num_envs': env.num_envs, 'num_steps_per_env': runner.num_steps_per_env,
            'model_exact_match': True, 'ppo_optimizer_exact_match': True,
            'estimator_optimizer_exact_match': True,
            'learning_rate': runner.alg.learning_rate,
            'common_step_counter': env.common_step_counter,
            'command_ranges': env.command_ranges,
            'terrain_levels_restored': 'terrain_levels' in context,
            'physics_episode_state_restored': False,
        }
        print('RESUME_VERIFIED ' + json.dumps(resume_report), flush=True)
        del checkpoint
    Path(runner.log_dir).mkdir(parents=True, exist_ok=True)
    Path(runner.log_dir, 'configuration.json').write_text(json.dumps({
        'environment': class_to_dict(env_cfg), 'training': class_to_dict(cfg),
        'warm_start': extra.warm_start, 'resume': resume_report}, indent=2)+'\n')
    if resume_report:
        Path(runner.log_dir, 'resume_verification.json').write_text(json.dumps(resume_report, indent=2)+'\n')
    original_save = runner.save
    original_log = runner.log
    completed_iterations = runner.current_learning_iteration
    session_start_iteration = completed_iterations
    session_start_time = runner.tot_time

    def log_iteration(locs, *args, **kwargs):
        global completed_iterations
        completed_iterations = locs['it'] + 1
        # The shared runner's ETA formula assumes a fresh run. Correct its
        # console ETA without changing collection, optimization or TB metrics.
        original_log(locs, *args, **kwargs)
        if resume_report:
            elapsed = runner.tot_time - session_start_time
            remaining = cfg.runner.max_iterations - completed_iterations
            print('Resume ETA: {:.1f}s'.format(elapsed / (completed_iterations-session_start_iteration) * remaining))

    runner.log = log_iteration

    def save_checkpoint(path, infos=None):
        previous = runner.current_learning_iteration
        runner.current_learning_iteration = completed_iterations
        infos = dict(infos or {})
        infos['training_state'] = {
            'completed_iterations': completed_iterations,
            'total_timesteps': runner.tot_timesteps, 'total_time': runner.tot_time,
            'common_step_counter': env.common_step_counter,
            'command_ranges': copy.deepcopy(env.command_ranges),
            'terrain_levels': env.terrain_levels.cpu().tolist(),
            'num_steps_per_env': runner.num_steps_per_env,
        }
        try:
            original_save(path, infos)
        finally:
            runner.current_learning_iteration = previous

    runner.save = save_checkpoint
    remaining = cfg.runner.max_iterations - runner.current_learning_iteration
    if remaining <= 0:
        raise ValueError('Checkpoint already reached target iteration')
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
