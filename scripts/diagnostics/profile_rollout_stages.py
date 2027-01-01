#!/usr/bin/env python3
"""Time the stages of a lerobot-rollout run.

Pass the same CLI arguments used with ``lerobot-rollout``. Motor commands are
suppressed by default; add ``--allow-actuation`` only for an actual rollout.
"""

from __future__ import annotations

import atexit
import functools
import math
import statistics
import sys
import time
from collections import defaultdict

from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.motors.motors_bus import SerialMotorsBus
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor.pipeline import DataProcessorPipeline
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.rollout.inference import sync as sync_module
from lerobot.rollout.inference.sync import SyncInferenceEngine


timings_ms: dict[str, list[float]] = defaultdict(list)
model_calls = 0
last_observation_start: float | None = None
allow_actuation = "--allow-actuation" in sys.argv
if allow_actuation:
    sys.argv.remove("--allow-actuation")


def record(label: str, started: float) -> None:
    timings_ms[label].append((time.perf_counter() - started) * 1000)


def wrap_method(cls: type, method_name: str, label: str) -> None:
    original = getattr(cls, method_name)

    @functools.wraps(original)
    def timed(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            record(label, started)

    setattr(cls, method_name, timed)


original_observation = SOFollower.get_observation


@functools.wraps(original_observation)
def timed_observation(self, *args, **kwargs):
    global last_observation_start
    started = time.perf_counter()
    if last_observation_start is not None:
        period = started - last_observation_start
        # Ignore setup/reset gaps between episodes, but retain slow control ticks.
        if 0 < period < 0.5:
            timings_ms["control_period"].append(period * 1000)
    last_observation_start = started
    try:
        return original_observation(self, *args, **kwargs)
    finally:
        record("observation_total", started)


SOFollower.get_observation = timed_observation
wrap_method(SerialMotorsBus, "sync_read", "motor_state_read")
if allow_actuation:
    wrap_method(SOFollower, "send_action", "motor_command")
else:
    def suppress_motor_command(self, action):
        return action

    SOFollower.send_action = suppress_motor_command
wrap_method(LeRobotDataset, "add_frame", "record_add_frame")

original_camera_read = OpenCVCamera.read_latest


@functools.wraps(original_camera_read)
def timed_camera_read(self, *args, **kwargs):
    started = time.perf_counter()
    try:
        return original_camera_read(self, *args, **kwargs)
    finally:
        camera_id = self.config.index_or_path
        record(f"camera_{camera_id}_read", started)


OpenCVCamera.read_latest = timed_camera_read

original_predict = ACTPolicy.predict_action_chunk


@functools.wraps(original_predict)
def counted_predict(self, *args, **kwargs):
    global model_calls
    model_calls += 1
    return original_predict(self, *args, **kwargs)


ACTPolicy.predict_action_chunk = counted_predict

original_prepare = sync_module.prepare_observation_for_inference


@functools.wraps(original_prepare)
def timed_prepare(*args, **kwargs):
    started = time.perf_counter()
    try:
        return original_prepare(*args, **kwargs)
    finally:
        record("image_tensor_and_transfer", started)


sync_module.prepare_observation_for_inference = timed_prepare

original_pipeline_call = DataProcessorPipeline.__call__


@functools.wraps(original_pipeline_call)
def timed_pipeline_call(self, *args, **kwargs):
    started = time.perf_counter()
    try:
        return original_pipeline_call(self, *args, **kwargs)
    finally:
        if self.name in ("policy_preprocessor", "policy_postprocessor"):
            record(self.name, started)


DataProcessorPipeline.__call__ = timed_pipeline_call
original_get_action = SyncInferenceEngine.get_action


@functools.wraps(original_get_action)
def timed_get_action(self, *args, **kwargs):
    calls_before = model_calls
    started = time.perf_counter()
    try:
        return original_get_action(self, *args, **kwargs)
    finally:
        label = "inference_new_chunk" if model_calls > calls_before else "inference_cached_action"
        record(label, started)


SyncInferenceEngine.get_action = timed_get_action


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def report() -> None:
    if not timings_ms:
        return
    print("\nSO-101 rollout timing (milliseconds; p95 includes slow spikes):", flush=True)
    print(f"{'stage':<26} {'calls':>6} {'mean':>9} {'p50':>9} {'p95':>9} {'max':>9}", flush=True)
    for label, values in timings_ms.items():
        if not values:
            continue
        print(
            f"{label:<26} {len(values):>6} {statistics.mean(values):>9.1f} "
            f"{statistics.median(values):>9.1f} {percentile(values, 0.95):>9.1f} "
            f"{max(values):>9.1f}",
            flush=True,
        )
    print(f"ACT action-chunk predictions: {model_calls}", flush=True)
    if not allow_actuation:
        print("Motor commands suppressed; motor_command timing is unavailable.", flush=True)
    print("The inference_new_chunk time includes preprocessing, GPU work, and postprocessing.", flush=True)
    print("GPU operations may be asynchronous; trust inference_new_chunk more than a single substage.", flush=True)


atexit.register(report)


if __name__ == "__main__":
    from lerobot.scripts.lerobot_rollout import main

    main()
