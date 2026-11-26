"""Forward / inverse kinematics for the myCobot 320 Pi, built from its URDF."""
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


class Arm:
    """Serial chain read from a URDF (all joints revolute about local +Z)."""

    def __init__(self, urdf_path, tool_offset=(0.0, 0.0, 0.0), yaw_lock=False,
                 tool_dir=(0.0, 0.0, -1.0)):
        self.yaw_lock = yaw_lock
        self.tool_dir = np.asarray(tool_dir, float) / np.linalg.norm(tool_dir)
        joints = ET.parse(urdf_path).getroot().findall('joint')
        self.names, self.fixed, self.lower, self.upper = [], [], [], []
        for j in joints:
            o = j.find('origin')
            xyz = [float(v) for v in o.get('xyz').split()]
            rpy = [float(v) for v in o.get('rpy').split()]
            T = np.eye(4)
            T[:3, :3] = _rpy(*rpy)
            T[:3, 3] = xyz
            lim = j.find('limit')
            self.names.append(j.get('name'))
            self.fixed.append(T)
            self.lower.append(float(lim.get('lower')))
            self.upper.append(float(lim.get('upper')))
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)
        self.tool = np.eye(4)
        self.tool[:3, 3] = tool_offset  # offset in the flange (link6) frame

    def fk(self, q):
        T = np.eye(4)
        for F, a in zip(self.fixed, q):
            T = T @ F @ _rotz(a)
        return T @ self.tool

    def _residual(self, q, target):
        T = self.fk(q)
        e = [target - T[:3, 3], 0.3 * np.cross(T[:3, 2], self.tool_dir)]
        if self.yaw_lock:  # jaw-opening axis (tool X) parallel to world X
            e.append(0.3 * np.cross(T[:3, 0], [1.0, 0, 0]))
        return np.concatenate(e)

    def _solve(self, target, q, iters):
        for _ in range(iters):
            e = self._residual(q, target)
            if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 5e-3:
                return q, True
            J = np.zeros((len(e), len(q)))
            for i in range(len(q)):
                d = np.zeros(len(q))
                d[i] = 1e-6
                J[:, i] = (self._residual(q + d, target) - e) / 1e-6 * -1
            dq = J.T @ np.linalg.solve(J @ J.T + 0.005 ** 2 * np.eye(len(e)), e)
            q = np.clip(q + dq, self.lower, self.upper)
        return q, False

    def ik(self, target, q0, tries=30, iters=150):
        """Reach `target` xyz with the tool +Z along `tool_dir` (default: straight down).

        Rotation about the tool axis is free unless `yaw_lock` is set, in
        which case the tool X axis is held parallel to world X. Tries the seed `q0` first
        (so motion stays continuous), then random seeds. Returns (q, ok).
        """
        rng = np.random.default_rng(0)
        q, ok = self._solve(target, np.array(q0, float), iters)
        for _ in range(tries):
            if ok:
                break
            q, ok = self._solve(target, rng.uniform(self.lower, self.upper) * 0.7, iters)
        return q, ok
