#!/usr/bin/env python3
"""Benchmark ONNX inference frequency."""
import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort
import time

parser = argparse.ArgumentParser()
parser.add_argument("--onnx", required=True, type=Path)
args = parser.parse_args()
policy_path = args.onnx.expanduser().resolve()
if not policy_path.is_file():
    raise FileNotFoundError(f"找不到 ONNX 模型: {policy_path}")
print(f"Model: {policy_path}")

session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
input_shape = session.get_inputs()[0].shape
print(f"Input: {input_name} {input_shape}")
print(f"Output: {output_name} {session.get_outputs()[0].shape}")

dummy_shape = tuple(
    1 if not isinstance(dim, int) or dim <= 0 else dim
    for dim in input_shape
)
dummy = np.zeros(dummy_shape, dtype=np.float32)

# Warmup
for _ in range(100):
    session.run([output_name], {input_name: dummy})

# Benchmark
N = 10000
t0 = time.perf_counter()
for _ in range(N):
    session.run([output_name], {input_name: dummy})
t1 = time.perf_counter()

total_ms = (t1 - t0) * 1000
per_infer_us = total_ms / N * 1000
freq_hz = N / (t1 - t0)

print(f"\n=== Results ({N} inferences) ===")
print(f"Total time:   {total_ms:.1f} ms")
print(f"Per inference: {per_infer_us:.1f} µs")
print(f"Frequency:    {freq_hz:.0f} Hz ({freq_hz/1000:.1f} kHz)")
