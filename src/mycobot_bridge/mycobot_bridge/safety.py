"""ROS-free safety filter between planned joint targets and the arm (radians)."""
import numpy as np


class SafetyFilter:
    """Clamps targets to the joint limits and moves toward them at a capped speed.

    The first step after `sync` starts from the arm's real pose, so a distant target
    becomes a slow approach instead of a jump. `estop` freezes the output; after `release`
    the filter must be synced to the real pose again before it moves.
    """

    def __init__(self, lower, upper, max_vel, margin=0.05):
        self.lower = np.asarray(lower, float) + margin
        self.upper = np.asarray(upper, float) - margin
        self.max_vel = float(max_vel)
        self.pos = None
        self.stopped = False

    @property
    def synced(self):
        return self.pos is not None

    def sync(self, actual):
        self.pos = np.array(actual, float)

    def estop(self):
        self.stopped = True

    def release(self):
        self.stopped = False
        self.pos = None  # force a re-sync from the real pose

    def clamp(self, target):
        return np.clip(np.asarray(target, float), self.lower, self.upper)

    def step(self, target, dt):
        """Next commanded pose, at most max_vel * dt away from the last one."""
        if self.pos is None:
            raise RuntimeError('SafetyFilter.step before sync')
        if self.stopped:
            return self.pos.copy()
        delta = self.clamp(target) - self.pos
        reach = np.max(np.abs(delta))
        limit = self.max_vel * dt
        if reach > limit:
            delta *= limit / reach  # shrink uniformly so the path stays straight
        self.pos = self.pos + delta
        return self.pos.copy()

    def at_target(self, target, tol=1e-3):
        return self.pos is not None and np.max(np.abs(self.clamp(target) - self.pos)) < tol
