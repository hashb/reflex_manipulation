"""Real-time execution: a control loop at control_hz plus an inference thread at the micro-turn rate.

Every micro-turn (spt control steps) the control loop snapshots the robot's state and
camera frames and the actions it has already committed for the next `d` steps
(d = measured inference latency, rounded up, plus a margin). The inference thread
appends the observation to the model's rolling KV cache and denoises a new chunk with
those committed actions as the RTC prefix. When the new chunk arrives the control
loop switches to it at the matching step, so the switch is seamless as long as
inference finishes within d steps; if it overruns, the loop keeps executing the old
chunk (it covers chunk - spt extra steps) and the overrun is counted.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .policy import ReflexPolicy
from .robot.interface import Robot
from .robot.safety import SafetyFilter


@dataclass
class RunStats:
    turns: int = 0
    skipped_denoise: int = 0
    overruns: int = 0
    latencies_ms: list = field(default_factory=list)
    delays: list = field(default_factory=list)


class AsyncRunner:
    def __init__(self, policy: ReflexPolicy, robot: Robot, safety: SafetyFilter | None = None,
                 delay_margin: int = 1, rtc: bool = True):
        self.policy = policy
        self.robot = robot
        self.safety = safety
        self.cfg = policy.cfg
        self.margin = delay_margin
        self.rtc = rtc
        self.requests: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.result = None  # (chunk, obs_step, delay)
        self.latency_s = None
        self.stats = RunStats()
        self._stop = threading.Event()

    # ------------------------------------------------------------------ inference thread
    def _infer_loop(self):
        while not self._stop.is_set():
            try:
                req = self.requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if req is None:
                return
            step, d, state, images, prefix = req
            t0 = time.perf_counter()
            self.policy.observe(state, images)  # every turn enters the KV cache, even if we skip acting
            if not self.requests.empty():  # we're behind: a newer observation is waiting
                self.stats.skipped_denoise += 1
                continue
            chunk = self.policy.act(prefix if self.rtc else None)
            dt = time.perf_counter() - t0
            self.latency_s = dt if self.latency_s is None else 0.8 * self.latency_s + 0.2 * dt
            self.stats.latencies_ms.append(dt * 1000)
            with self.lock:
                self.result = (chunk, step, d)

    # ------------------------------------------------------------------- control loop
    def run(self, instruction: str, duration_s: float, on_step=None) -> RunStats:
        cfg = self.cfg
        spt, H = cfg.steps_per_turn, cfg.chunk
        hz = self.robot.control_hz
        assert abs(hz - cfg.control_hz) < 1e-6, "robot and model control rates must match"
        self.policy.reset(instruction)
        self.robot.start()
        s0 = self.robot.get_state()
        if self.safety is not None:
            self.safety.reset(s0[:6])
        hold = np.concatenate([s0[:6], [1.0 - s0[6]]]).astype(np.float32)
        # Until the first chunk exists, hold the current pose.
        active = (np.repeat(hold[None], H, 0), 0)
        pending = None
        worker = threading.Thread(target=self._infer_loop, daemon=True)
        worker.start()
        try:
            for t in range(int(duration_s * hz)):
                if t % spt == 0:
                    est = 0 if self.latency_s is None else math.ceil(self.latency_s * hz) + self.margin
                    d = int(min(est, cfg.max_delay)) if t > 0 else 0
                    self.stats.delays.append(d)
                    off = t - active[1]
                    prefix = active[0][np.minimum(np.arange(off, off + d), H - 1)]
                    self.requests.put((t, d, self.robot.get_state(), self.robot.get_images(), prefix))
                    self.stats.turns += 1
                with self.lock:
                    if self.result is not None:
                        pending, self.result = self.result, None
                if pending is not None and t >= pending[1] + pending[2]:
                    if t > pending[1] + pending[2]:  # arrived after its committed window ran out
                        self.stats.overruns += 1
                    if t - pending[1] < H:
                        active = pending
                    pending = None
                off = min(t - active[1], H - 1)
                a = active[0][off]
                if self.safety is not None:
                    a = self.safety(a)
                self.robot.command(a)
                if on_step is not None:
                    on_step(t, a)
                self.robot.wait_for_next_tick()
        finally:
            self._stop.set()
            self.requests.put(None)
            worker.join(timeout=2)
            self.robot.stop()
        return self.stats
