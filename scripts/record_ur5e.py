"""Record real UR5e demonstrations by kinesthetic teaching (freedrive), in Reflex's episode format.

    python scripts/record_ur5e.py --host 192.168.1.10 --front-cam 0 --wrist-cam 1 --gripper \
        --out data/real_pick --instruction "pick up the red cube"

Controls (type in the terminal, then Enter):
    <Enter>   toggle the gripper (open <-> closed)
    s         stop and save the episode
    d         stop and discard the episode
Labels are the measured joint positions one control step ahead, i.e. the trajectory you
demonstrated, plus the gripper command you gave. To show the model reactive behaviour,
move the object mid-demo yourself and make the robot follow it.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reflex.data import save_episode  # noqa: E402
from reflex.policy import _resize  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--instruction", default="pick up the red cube")
    p.add_argument("--front-cam", default="0")
    p.add_argument("--wrist-cam", default=None)
    p.add_argument("--gripper", action="store_true")
    p.add_argument("--control-hz", type=float, default=50.0)
    p.add_argument("--turn-s", type=float, default=0.2)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--max-s", type=float, default=30.0)
    a = p.parse_args()

    import rtde_control
    import rtde_receive

    from reflex.robot.ur5e_rtde import OpenCVCamera, RobotiqGripper

    recv = rtde_receive.RTDEReceiveInterface(a.host)
    ctrl = rtde_control.RTDEControlInterface(a.host)
    cams = {"front": OpenCVCamera(int(a.front_cam) if a.front_cam.isdigit() else a.front_cam)}
    if a.wrist_cam is not None:
        cams["wrist"] = OpenCVCamera(int(a.wrist_cam) if a.wrist_cam.isdigit() else a.wrist_cam)
    gripper = RobotiqGripper(a.host) if a.gripper else None
    spt = int(round(a.control_hz * a.turn_s))

    keys: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [keys.put(line.strip()) for line in sys.stdin], daemon=True).start()

    ep_idx = len(list(Path(a.out).glob("*.npz")))
    try:
        while True:
            print(f"[episode {ep_idx}] Position the scene, then press Enter to start recording...", flush=True)
            keys.get()  # stdin belongs to the reader thread, so wait on its queue instead of input()
            ctrl.freedriveMode()
            grip = 0.0
            if gripper:
                gripper.set(grip)
            qs, grips, states, imgs = [], [], [], {c: [] for c in cams}
            period, t_next, verdict = 1.0 / a.control_hz, time.perf_counter(), None
            for t in range(int(a.max_s * a.control_hz)):
                while not keys.empty():
                    k = keys.get()
                    if k == "":
                        grip = 1.0 - grip
                        if gripper:
                            gripper.set(grip)
                    elif k in ("s", "d"):
                        verdict = k
                if verdict:
                    break
                q = np.asarray(recv.getActualQ(), np.float32)
                if t % spt == 0:
                    g_open = gripper.opening() if gripper else 1.0 - grip
                    states.append(np.concatenate([q, [g_open]]))
                    for c, cam in cams.items():
                        imgs[c].append(_resize(cam.get(), a.image_size))
                qs.append(q)
                grips.append(grip)
                t_next += period
                time.sleep(max(0.0, t_next - time.perf_counter()))
            ctrl.endFreedriveMode()
            if verdict != "s" and verdict is not None:
                print("discarded")
                continue
            qs = np.array(qs)
            n_turns = len(states)
            target_q = np.concatenate([qs[1:], qs[-1:]])  # action at step t = where the arm is at t+1
            actions = np.concatenate([target_q, np.array(grips)[:, None]], axis=1)
            save_episode(Path(a.out) / f"ep_{ep_idx:05d}.npz", {c: np.stack(v) for c, v in imgs.items()},
                         np.stack(states), actions[: max(len(actions), n_turns * spt)], a.instruction)
            print(f"saved episode {ep_idx}: {n_turns} turns, {len(actions) / a.control_hz:.1f}s")
            ep_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.endFreedriveMode()
        ctrl.stopScript()
        for c in cams.values():
            c.close()
        if gripper:
            gripper.close()


if __name__ == "__main__":
    main()
