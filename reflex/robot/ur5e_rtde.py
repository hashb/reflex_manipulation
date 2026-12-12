"""Real UR5e backend over RTDE (pip install ur_rtde), with an optional Robotiq gripper and cameras.

Joint targets are streamed with servoJ at the control rate. Untested on hardware from
this repo's CI: start with --dry-run, then with low speed limits and a hand on the e-stop.
"""
from __future__ import annotations

import socket
import threading
import time

import numpy as np

from .interface import Robot


class RobotiqGripper:
    """Robotiq 2F-85/140 through the Robotiq URCap socket server on the robot (port 63352)."""

    def __init__(self, host: str, port: int = 63352, speed: int = 255, force: int = 100):
        self.sock = socket.create_connection((host, port), timeout=2.0)
        self.lock = threading.Lock()
        self._cmd("SET ACT 1")
        self._cmd("SET GTO 1")
        self._cmd(f"SET SPE {speed}")
        self._cmd(f"SET FOR {force}")
        self._last_sent = None
        self._pos = 0.0
        self._pending = None
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _cmd(self, s: str) -> str:
        with self.lock:
            self.sock.sendall((s + "\n").encode())
            return self.sock.recv(1024).decode().strip()

    def _loop(self):  # the socket is slow (~10 ms round trip); keep it off the control thread
        while not self._stop:
            target = self._pending
            if target is not None and (self._last_sent is None or abs(target - self._last_sent) > 0.05):
                self._cmd(f"SET POS {int(round(target * 255))}")
                self._last_sent = target
            try:
                self._pos = int(self._cmd("GET POS").split()[-1]) / 255.0
            except (ValueError, IndexError):
                pass
            time.sleep(0.02)

    def set(self, closed: float) -> None:
        """0 = open, 1 = closed."""
        self._pending = float(np.clip(closed, 0, 1))

    def opening(self) -> float:
        return 1.0 - self._pos

    def close(self):
        self._stop = True
        self._thread.join(timeout=1)
        self.sock.close()


class OpenCVCamera:
    """Background-thread frame grabber; get() returns the latest RGB frame."""

    def __init__(self, index: int | str, width: int = 640, height: int = 480):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera {index} returned no frame")
        self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                self.frame = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)

    def get(self) -> np.ndarray:
        return self.frame

    def close(self):
        self._stop = True
        self._t.join(timeout=1)
        self.cap.release()


class UR5eRTDE(Robot):
    def __init__(self, host: str, cameras: dict | None = None, gripper: RobotiqGripper | None = None,
                 control_hz: float = 50.0, lookahead: float = 0.1, gain: float = 300, dry_run: bool = False):
        self.host = host
        self.cameras = cameras or {}
        self.gripper = gripper
        self.control_hz = control_hz
        self.lookahead = lookahead
        self.gain = gain
        self.dry_run = dry_run
        self.ctrl = self.recv = None
        self._last_cmd = None

    def start(self) -> None:
        import rtde_receive

        self.recv = rtde_receive.RTDEReceiveInterface(self.host)
        if not self.dry_run:
            import rtde_control

            self.ctrl = rtde_control.RTDEControlInterface(self.host)

    def stop(self) -> None:
        if self.ctrl is not None:
            self.ctrl.servoStop()
            self.ctrl.stopScript()
        if self.recv is not None:
            self.recv.disconnect()
        for c in self.cameras.values():
            c.close()
        if self.gripper is not None:
            self.gripper.close()

    def move_to(self, q: np.ndarray, speed: float = 0.3, acc: float = 0.5) -> None:
        if self.ctrl is not None:
            self.ctrl.moveJ(list(map(float, q)), speed, acc)

    def get_state(self) -> np.ndarray:
        q = np.asarray(self.recv.getActualQ(), np.float32)
        g = self.gripper.opening() if self.gripper is not None else 1.0
        return np.concatenate([q, [g]]).astype(np.float32)

    def get_images(self) -> dict[str, np.ndarray]:
        return {name: cam.get() for name, cam in self.cameras.items()}

    def command(self, action: np.ndarray) -> None:
        q = list(map(float, action[:6]))
        self._last_cmd = action
        if self.dry_run:
            return
        if not self.recv.isProtectiveStopped() and self.recv.getSafetyMode() == 1:
            self.ctrl.servoJ(q, 0.0, 0.0, 1.0 / self.control_hz, self.lookahead, self.gain)
        else:
            raise RuntimeError("robot is protective-stopped or not in normal safety mode")
        if self.gripper is not None and len(action) > 6:
            self.gripper.set(action[6])
