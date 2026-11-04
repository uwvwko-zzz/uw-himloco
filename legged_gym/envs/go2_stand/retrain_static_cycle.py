#!/usr/bin/env python3
"""Train one stationary cycle actor from scratch, then validate both simulators."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='go2_stand_static_cycle_v3')
    parser.add_argument('--num-envs', type=int, default=4096)
    parser.add_argument('--iterations', type=int, default=3000)
    cli = parser.parse_args()
    output = ROOT / 'outputs' / cli.output
    if output.exists() or cli.num_envs <= 0 or cli.iterations <= 0:
        parser.error('Use a new output directory and positive training sizes')
    reports = ROOT / 'outputs' / (cli.output + '_pipeline')
    reports.mkdir(parents=True, exist_ok=False)

    def status(state, step, **extra):
        record = dict(state=state, step=step, utc=datetime.now(timezone.utc).isoformat(),
                      output=cli.output, num_envs=cli.num_envs, iterations=cli.iterations, **extra)
        temporary = reports / 'status.tmp'
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(reports / 'status.json')
        print(json.dumps(record), flush=True)

    def run(step, arguments):
        with (reports / (step + '.log')).open('w') as stream:
            process = subprocess.Popen([sys.executable, *arguments], cwd=str(ROOT),
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            status('running', step, pid=process.pid, command=arguments)
            return process.wait()

    try:
        code = run('train', ['train.py', '--task=go2_stand', '--algo=PPO',
                            f'--num_envs={cli.num_envs}', f'--max_iterations={cli.iterations}',
                            f'--output_name={cli.output}', '--headless'])
        if code:
            status('failed', 'train', returncode=code)
            raise SystemExit(code)
        model = output / 'stage1_nn' / f'model_{cli.iterations}.pt'
        # Compare late checkpoints: a higher training reward does not guarantee
        # better closed-loop standing. Selection never relaxes the final gates.
        candidates = []
        for iteration in sorted({max(100, cli.iterations - 400),
                                 max(100, cli.iterations - 200), cli.iterations}):
            candidate = output / 'stage1_nn' / f'model_{iteration}.pt'
            if not candidate.exists():
                continue
            prefix = f'candidate_{iteration}'
            isaac_report, mu_report = reports / (prefix + '_isaac.json'), reports / (prefix + '_mujoco.json')
            if run(prefix + '_isaac', ['legged_gym/scripts/go2/eval_cycle.py', '--model', str(candidate),
                    '--num_eval_envs', '16', '--velocity', '0', '0', '0', '--nominal', '--report', str(isaac_report)]):
                continue
            if run(prefix + '_export', ['mujoco/go2/stand/pt2onnx_history.py', str(candidate)]):
                continue
            onnx_candidate = candidate.with_name(candidate.stem + '_actor.onnx')
            mu_code = run(prefix + '_mujoco', ['mujoco/go2/stand/validate_static_cycle.py',
                '--onnx', str(onnx_candidate), '--report', str(mu_report)])
            if mu_code not in (0, 2) or not mu_report.exists():
                continue
            isaac = json.loads(isaac_report.read_text())[0]
            mu = json.loads(mu_report.read_text())
            iv = isaac['velocity']
            isaac_pass = (isaac['complete'] == isaac['num_envs'] and
                          all(abs(v) <= limit for v, limit in zip(iv, (.05, .05, .1))))
            # Prefer strict success, then complete cycles, stationary holding,
            # contact support and finally smaller torque oscillation.
            mv = mu['walk_velocity']
            drift = sum(abs(v) / limit for v, limit in zip(mv, (.05, .05, .1)))
            score = [int(mu['task_passed'] and isaac_pass), int(mu['task_passed']),
                     int(mu['completed']), isaac['complete'],
                     int(mu['forbidden_contact_fraction'] == 0),
                     -drift, mu['rear_support_fraction'],
                     -(mu.get('biped_torque_rate_rms_nm_s') or 1e9)]
            candidates.append(dict(model=str(candidate), iteration=iteration, score=score,
                                   isaac=isaac, mujoco=mu))
        if not candidates:
            raise RuntimeError('No late checkpoint could be evaluated; refusing unverified selection')
        selected = max(candidates, key=lambda row: row['score'])
        model = Path(selected['model'])
        (reports / 'selected_checkpoint.json').write_text(json.dumps(
            dict(selected=selected['model'], candidates=candidates,
                 note='Selection does not constitute deployment approval; final validation follows.'), indent=2))
        failures = []
        for nominal in (True, False):
            name = 'isaac_nominal' if nominal else 'isaac_randomized'
            report = reports / (name + '.json')
            command = ['legged_gym/scripts/go2/eval_cycle.py', '--model', str(model),
                       '--num_eval_envs', '16', '--velocity', '0', '0', '0', '--report', str(report)]
            if nominal:
                command += ['--nominal', '--trace']
            code = run(name, command)
            if code or not report.exists():
                failures.append(dict(step=name, returncode=code))
                continue
            rows = json.loads(report.read_text())
            for row in rows:
                required = row['num_envs'] if nominal else row['num_envs'] - 1
                velocity = row['velocity']
                if (row['complete'] < required or abs(velocity[0]) > .05
                        or abs(velocity[1]) > .05 or abs(velocity[2]) > .10):
                    failures.append(dict(step=name, result=row))
        code = run('export', ['mujoco/go2/stand/pt2onnx_history.py', str(model)])
        if code:
            failures.append(dict(step='export', returncode=code))
        else:
            onnx = model.with_name(model.stem + '_actor.onnx')
            cases = [('mujoco_strict', [])]
            saved = json.loads(onnx.with_suffix('.json').read_text())
            if saved['control'].get('target_update_unit') == 'policy':
                cases += [('mujoco_feedback_20ms', ['--sensor-delay-steps', '1']),
                          ('mujoco_feedback_40ms', ['--sensor-delay-steps', '2']),
                          ('mujoco_armature_high', ['--armature', '0.01']),
                          ('mujoco_friction_low', ['--friction', '0.5']),
                          ('mujoco_friction_high', ['--friction', '1.25'])]
            for name, overrides in cases:
                report = reports / (name + '.json')
                code = run(name, ['mujoco/go2/stand/validate_static_cycle.py',
                                 '--onnx', str(onnx), '--report', str(report), *overrides])
                if code:
                    result = json.loads(report.read_text()) if report.exists() else None
                    failures.append(dict(step=name, returncode=code, result=result))
        status('validation_failed' if failures else 'complete', 'validation', failures=failures)
        if failures:
            raise SystemExit(2)
    except Exception as error:
        status('failed', 'pipeline', error=str(error))
        raise


if __name__ == '__main__':
    main()
