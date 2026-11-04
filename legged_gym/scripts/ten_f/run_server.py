"""Train to the requested sample budget; validation never stops a running job."""
import json
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT.parent
RESULTS = OUT/'validation'
TARGET_ITERATIONS = 10000


def write_policy_config(configuration, policy):
    """Bind deployment observation scaling and PD settings to this training run."""
    recorded = json.loads(configuration.read_text())
    env = recorded['environment']
    config = json.loads((ROOT/'mujoco/ten_f/config.json').read_text())
    config.update(
        height_range=env['commands']['ranges']['range_height'],
        height_command=env['commands'].get('standing_height', env['rewards']['base_height_target']),
        heading_command=env['commands']['heading_command'],
        default_angles=[env['init_state']['default_joint_angles'][name] for name in config['joint_names']],
        kp=env['control']['stiffness']['joint'], kd=env['control']['damping']['joint'],
        action_scale=env['control']['action_scale'], decimation=env['control']['decimation'],
        sim_dt=env['sim']['dt'], obs_scales=env['normalization']['obs_scales'],
        clip_actions=env['normalization']['clip_actions'],
        clip_observations=env['normalization']['clip_observations'],
        checkpoint_source=str(configuration.parent/('model_{}.pt'.format(recorded['training']['runner']['max_iterations']))),
        training_configuration=str(configuration),
    )
    (policy.parent/'config.json').write_text(json.dumps(config, indent=2)+'\n')


def state(stage, **fields):
    temporary = OUT/'job_status.tmp'
    temporary.write_text(json.dumps({'stage': stage, 'updated_at': datetime.now().isoformat(),
        'supervisor_pid': os.getpid(), 'target_iterations': TARGET_ITERATIONS, **fields}, indent=2)+'\n')
    temporary.replace(OUT/'job_status.json')


def checked(command, name):
    with (RESULTS/(name+'.log')).open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def check_intermediate(checkpoint):
    """Measure actual behavior during training instead of relying on rewards."""
    iteration = int(checkpoint.stem.split('_')[-1])
    directory = RESULTS/'checkpoints'/str(iteration)
    directory.mkdir(parents=True, exist_ok=True)
    policy = directory/('policy_{}.onnx'.format(iteration))
    write_policy_config(checkpoint.parent/'configuration.json', policy)
    config_path = directory/'config.json'
    config = json.loads(config_path.read_text())
    config['checkpoint_source'] = str(checkpoint)
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    checked([sys.executable, 'mujoco/ten_f/export_checkpoint.py', str(checkpoint), str(policy)],
            'export_{}'.format(iteration))
    checked([sys.executable, 'mujoco/ten_f/evaluate_commands.py', '--onnx', str(policy),
             '--extended', '--output', str(directory/'commands.json')], 'commands_{}'.format(iteration))
    checked([sys.executable, 'mujoco/ten_f/diagnose_backward.py', '--onnx', str(policy),
             '--seeds', '10000', '--output', str(directory/'backward_repro.json')],
            'backward_{}'.format(iteration))
    checked([sys.executable, 'mujoco/ten_f/sim2sim.py', '--onnx', str(policy),
             '--heights', '0.10', '0.15', '0.20', '--seeds', '1', '2', '3',
             '--trials', '2', '--goal-distance', '4.5',
             '--output', str(directory/'stairs_probe.json')], 'stairs_{}'.format(iteration))
    checked([sys.executable, 'mujoco/ten_f/sim2sim.py', '--onnx', str(policy),
             '--heights', '0.20', '--seeds', '1', '2', '3', '--noise',
             '--trials', '2', '--goal-distance', '4.5',
             '--output', str(directory/'stairs_noise_probe.json')], 'stairs_noise_{}'.format(iteration))
    report = json.loads((directory/'commands.json').read_text())
    if iteration % 1000 == 0:
        checked([sys.executable, 'mujoco/ten_f/diagnose_stair_contacts.py', '--onnx', str(policy),
                 '--output', str(directory/'stair_contacts.json')], 'contacts_{}'.format(iteration))
    stairs = json.loads((directory/'stairs_probe.json').read_text())['summary']
    standing = [row for row in report['trials'] if row['case'] == 'stand']
    return {'checked_iteration': iteration,
            'standing_falls': sum(row['fell'] for row in standing),
            'standing_trials': len(standing),
            'passed_command_gate': report['passed_command_gate'],
            'passed_flat_clearance_gate': report['passed_flat_clearance_gate'],
            'stairs_probe': stairs,
            'stairs_noise_probe': json.loads((directory/'stairs_noise_probe.json').read_text())['summary'],
            'passed_stair_probe_gate': all(row['success_rate'] >= .8 for row in stairs),
            'stairs_report': str(directory/'stairs_probe.json'),
            'command_report': str(directory/'commands.json')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='current')
    parser.add_argument('--max-iterations', type=int, default=10000)
    parser.add_argument('--warm-start', type=Path, help='显式指定才加载旧权重；默认从头训练')
    parser.add_argument('--resume-checkpoint', type=Path)
    parser.add_argument('--resume-context', type=Path)
    args = parser.parse_args()
    TARGET_ITERATIONS = args.max_iterations
    if args.warm_start and args.resume_checkpoint:
        parser.error('Choose warm-start or resume-checkpoint')
    RESULTS.mkdir(exist_ok=True)
    try:
        command = [sys.executable, '-u', 'legged_gym/scripts/ten_f/train.py',
            '--headless', '--num_envs=4096', '--max_iterations='+str(TARGET_ITERATIONS),
            '--run_name='+args.run_name]
        if args.warm_start is not None:
            command += ['--warm-start', str(args.warm_start)]
        if args.resume_checkpoint is not None:
            command += ['--resume-checkpoint', str(args.resume_checkpoint)]
        if args.resume_context is not None:
            command += ['--resume-context', str(args.resume_context)]
        with (OUT/'train.log').open('w') as log:
            training = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
            monitored_iteration, quality = 0, {}
            while training.poll() is None:
                tail = (OUT/'train.log').read_text(errors='replace')[-20000:]
                iterations = re.findall(r'Learning iteration (\d+)/\d+', tail)
                iteration = int(iterations[-1]) if iterations else 0
                candidate = iteration//500*500
                if candidate > monitored_iteration:
                    runs = sorted((ROOT/'logs/10f_jqg_framework').glob('*_'+args.run_name))
                    checkpoint = runs[-1]/('model_{}.pt'.format(candidate)) if runs else None
                    if checkpoint is not None and checkpoint.is_file():
                        try:
                            quality = check_intermediate(checkpoint)
                        except Exception as error:
                            quality = {'checked_iteration': candidate, 'validation_error': str(error)}
                        monitored_iteration = candidate
                state('training', training_pid=training.pid,
                      current_iteration=iteration, command=command, quality=quality)
                time.sleep(15)
            if training.returncode:
                raise RuntimeError('Training exited {}'.format(training.returncode))
        runs = sorted((ROOT/'logs/10f_jqg_framework').glob('*_'+args.run_name), key=lambda p:p.stat().st_mtime)
        checkpoint = runs[-1]/('model_{}.pt'.format(TARGET_ITERATIONS))
        if not checkpoint.is_file():
            raise RuntimeError('Final checkpoint missing')
        policy = RESULTS/('policy_{}.onnx'.format(TARGET_ITERATIONS))
        write_policy_config(checkpoint.parent/'configuration.json', policy)
        state('exporting', checkpoint=str(checkpoint))
        checked([sys.executable, 'mujoco/ten_f/export_checkpoint.py', str(checkpoint), str(policy)], 'export')
        state('validating', checkpoint=str(checkpoint), policy=str(policy))
        checked([sys.executable, 'mujoco/ten_f/diagnose_stair_contacts.py', '--onnx', str(policy),
                 '--output', str(RESULTS/'stair_contacts.json')], 'contacts')
        checked([sys.executable, 'mujoco/ten_f/diagnose_backward.py', '--onnx', str(policy),
                 '--output', str(RESULTS/'backward_repro.json')], 'backward')
        checked([sys.executable, 'mujoco/ten_f/evaluate_commands.py', '--onnx', str(policy),
                 '--extended', '--output', str(RESULTS/'commands.json')], 'commands')
        checked([sys.executable, 'legged_gym/scripts/ten_f/evaluate_pose.py',
                 '--framework', str(ROOT), '--policy', str(policy),
                 '--output', str(RESULTS/'pose.json')], 'pose')
        for noise in (False, True):
            tag = 'stairs_noise' if noise else 'stairs'
            command = [sys.executable, 'mujoco/ten_f/sim2sim.py', '--onnx', str(policy),
                '--heights', '0.15', '0.20', '--goal-distance', '4.5',
                '--trials', '4' if noise else '16', '--output', str(RESULTS/(tag+'.json'))]
            if noise:
                command.append('--noise')
            checked(command, tag)
        commands = json.loads((RESULTS/'commands.json').read_text())
        stairs = json.loads((RESULTS/'stairs.json').read_text())['summary']
        noise = json.loads((RESULTS/'stairs_noise.json').read_text())['summary']
        # Run native multi-direction regression after training releases the GPU.
        # These are measurements, never an early-stop condition.
        native_reports = {}
        for randomized in (False, True):
            tag = 'native_stairs_random' if randomized else 'native_stairs_clean'
            command = [sys.executable, 'legged_gym/scripts/ten_f/evaluate_stairs.py',
                       '--policy', str(policy.with_suffix('.pt')), '--trials', '4',
                       '--deadline', '15', '--output', str(RESULTS/(tag+'.json'))]
            if randomized:
                command.append('--randomize')
            checked(command, tag)
            native_reports[tag] = str(RESULTS/(tag+'.json'))
        for randomized in (False, True):
            tag = 'native_stopping_random' if randomized else 'native_stopping_clean'
            command = [sys.executable, 'legged_gym/scripts/ten_f/evaluate_stopping.py',
                       '--policy', str(policy.with_suffix('.pt')), '--trials', '3',
                       '--output', str(RESULTS/(tag+'.json'))]
            if randomized:
                command.append('--randomize')
            checked(command, tag)
            native_reports[tag] = str(RESULTS/(tag+'.json'))
        state('completed', checkpoint=str(checkpoint), policy=str(policy),
              pose_report=str(RESULTS/'pose.json'),
              native_reports=native_reports,
              passed_command_gate=commands['passed_command_gate'], stairs=stairs, stairs_noise=noise,
              passed_flat_clearance_gate=commands['passed_flat_clearance_gate'],
              passed_stair_gate=all(row['success_rate'] >= .8 for row in stairs) and
                                all(row['success_rate'] >= .75 for row in noise))
    except Exception as error:
        if 'training' in locals() and training.poll() is None:
            training.terminate()
            try:
                training.wait(timeout=30)
            except subprocess.TimeoutExpired:
                training.kill()
                training.wait()
        state('failed', error=str(error))
        raise
