#!/usr/bin/env python3
"""Train walking from scratch, validate, then transfer to the cycle stage."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def tracking_errors(rows, cycle=False, nominal=False):
    errors = []
    for row in rows:
        command = row["command"]
        velocity = row["velocity"]
        if not all(math.isfinite(value) for value in velocity):
            errors.append(f"{command}: nonfinite velocity")
            continue
        if cycle:
            required = row["num_envs"] if nominal else math.ceil(0.75 * row["num_envs"])
            if row["complete"] < required:
                errors.append(f"{command}: only {row['complete']}/{row['num_envs']} cycles completed")
        elif row["early_resets"] > (0 if nominal else row["num_envs"] * 0.25):
            errors.append(f"{command}: {row['early_resets']} early resets")
        if math.hypot(*command[:2]) < 0.01 and abs(command[2]) < 0.01:
            if math.hypot(*velocity[:2]) > 0.08 or abs(velocity[2]) > 0.12:
                errors.append(f"{command}: excessive stationary drift {velocity}")
        else:
            for axis, desired in enumerate(command):
                if abs(desired) < 0.01:
                    continue
                tolerance = max(abs(desired) * 0.5, 0.04 if axis < 2 else 0.1)
                if abs(velocity[axis] - desired) > tolerance:
                    errors.append(f"{command}: tracking mismatch {velocity}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-output", default="go2_stand_track_pd_dr_v1")
    parser.add_argument("--cycle-output", default="go2_stand_cycle_pd_dr_v1")
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--num-envs", type=int, default=2048)
    cli = parser.parse_args()
    if cli.iterations <= 0 or cli.num_envs <= 0:
        parser.error("iterations and num-envs must be positive")
    track = ROOT / "outputs" / cli.track_output
    cycle = ROOT / "outputs" / cli.cycle_output
    for output in (track, cycle):
        if output.exists():
            parser.error(f"Output already exists: {output}; use new run names")
    status_dir = ROOT / "outputs" / (cli.track_output + "_pipeline")
    status_dir.mkdir(parents=True, exist_ok=True)

    def status(state, step, **extra):
        value = dict(state=state, step=step, utc=datetime.now(timezone.utc).isoformat(),
                     track_output=cli.track_output, cycle_output=cli.cycle_output, **extra)
        temporary = status_dir / "status.tmp"
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(status_dir / "status.json")
        print(json.dumps(value), flush=True)

    def run(step, arguments, check=True):
        status("running", step, command=arguments)
        with (status_dir / (step + ".log")).open("w") as stream:
            result = subprocess.run([sys.executable, *arguments], cwd=str(ROOT),
                                    stdout=stream, stderr=subprocess.STDOUT)
        if check and result.returncode:
            status("failed", step, returncode=result.returncode)
            raise SystemExit(result.returncode)
        return result.returncode

    def fail_gate(step, errors):
        status("validation_failed", step, errors=errors)
        raise SystemExit(2)

    def validate(output, is_cycle):
        prefix = "cycle" if is_cycle else "track"
        model = output / "stage1_nn" / f"model_{cli.iterations}.pt"
        if not model.is_file():
            fail_gate(prefix + "_checkpoint", [f"Missing checkpoint {model}"])
        evaluator = "eval_cycle.py" if is_cycle else "eval_stand.py"
        for nominal in (True, False):
            step = prefix + "_isaac_" + ("nominal" if nominal else "randomized")
            report = status_dir / (step + ".json")
            command = ["legged_gym/scripts/go2/" + evaluator, "--model", str(model),
                       "--num_eval_envs", "16", "--report", str(report)]
            if nominal:
                command.append("--nominal")
            run(step, command)
            errors = tracking_errors(json.loads(report.read_text()), is_cycle, nominal)
            if errors:
                fail_gate(step, errors)
        run(prefix + "_export", ["mujoco/go2/stand/pt2onnx_history.py", str(model)])
        onnx = model.with_name(model.stem + "_actor.onnx")
        step = prefix + "_mujoco"
        code = run(step, ["mujoco/go2/stand/sim2sim_history.py", "--onnx", str(onnx),
                          "--suite"], check=False)
        rows = []
        for line in (status_dir / (step + ".log")).read_text().splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                if "command" in row:
                    rows.append(row)
        if code or len(rows) != 6 or not all(row["completed"] for row in rows):
            fail_gate(step, [f"MuJoCo suite failed (exit {code})", *rows])
        errors = tracking_errors([dict(command=r["command"], velocity=r["walk_velocity"],
                                       early_resets=0, num_envs=1) for r in rows], nominal=True)
        if errors:
            fail_gate(step, errors)
        return model

    common = ["--algo=PPO", f"--num_envs={cli.num_envs}",
              f"--max_iterations={cli.iterations}", "--headless"]
    run("train_track", ["train.py", "--task=go2_stand_track",
                        f"--output_name={cli.track_output}", *common])
    walking = validate(track, False)
    run("train_cycle", ["train.py", "--task=go2_stand_cycle",
                        f"--output_name={cli.cycle_output}",
                        f"--checkpoint_model={walking}", *common])
    validate(cycle, True)
    status("complete", "cycle_validated")


if __name__ == "__main__":
    main()
