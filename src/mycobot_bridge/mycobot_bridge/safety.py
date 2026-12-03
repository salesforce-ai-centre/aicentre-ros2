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
        # a single cap for every joint, or one per joint (rad/s)
        self.max_vel = np.broadcast_to(np.asarray(max_vel, float), self.lower.shape).copy()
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
        over = np.max(np.abs(delta) / (self.max_vel * dt))  # worst joint's size vs its cap
        if over > 1.0:
            delta = delta / over  # shrink uniformly so the path stays straight
        self.pos = self.pos + delta
        return self.pos.copy()

    def at_target(self, target, tol=1e-3):
        return self.pos is not None and np.max(np.abs(self.clamp(target) - self.pos)) < tol


def auto_speed(step_deg, dt, full_speed_deg_s, cap, floor=5, margin=1.3):
    """pymycobot speed (1-100) that just keeps up with a step of `step_deg` every `dt` seconds.

    `full_speed_deg_s` is how fast the arm's fastest joint moves at speed 100, measured with
    `bridge_probe --speed-map`. `margin` leaves headroom so the arm reaches each point a little
    early instead of dragging, and `cap` is the user's own limit.
    """
    if full_speed_deg_s <= 0:
        return int(cap)
    need = step_deg / dt / full_speed_deg_s * 100.0 * margin
    return int(min(cap, max(floor, round(need))))


class LinkStats:
    """Rolling timing of serial calls and of the control loop itself."""

    def __init__(self, period):
        self.period = period
        self.send_ms, self.read_ms, self.gaps = [], [], []
        self.moving, self.slow = 0, 0   # moving steps, and those below the arm's minimum speed
        self.last_tick = None

    def note_step(self, below_arm_minimum):
        self.moving += 1
        self.slow += bool(below_arm_minimum)

    def tick(self, now):
        if self.last_tick is not None:
            self.gaps.append(now - self.last_tick)
        self.last_tick = now

    def summary(self):
        """One line, then clear. Empty string if nothing was recorded."""
        if not self.gaps:
            return ''
        late = sum(g > 1.5 * self.period for g in self.gaps)
        eff = len(self.gaps) / max(sum(self.gaps), 1e-9)

        def stat(v):
            return f'{np.mean(v):.0f}/{np.max(v):.0f} ms' if v else 'n/a'
        out = (f'link: loop {eff:.1f} Hz (wanted {1 / self.period:.0f}), late ticks '
               f'{late}/{len(self.gaps)}, send avg/max {stat(self.send_ms)}, '
               f'read avg/max {stat(self.read_ms)}')
        if self.moving:
            out += (f', {100 * self.slow / self.moving:.0f}% of moving steps slower than the '
                    "arm's minimum speed")
        self.send_ms, self.read_ms, self.gaps = [], [], []
        self.moving = self.slow = 0
        return out


class SpeedMap:
    """The arm's measured speed (deg/s) at pymycobot speed settings, used to pick a setting.

    The settings are not proportional to real speed (the slowest ones are fast, the fastest
    ones saturate), so a single "deg/s at 100" figure picks badly. This interpolates the
    measured points instead.
    """

    def __init__(self, table):
        pts = sorted((float(k), float(v)) for k, v in table.items() if v)
        if len(pts) < 2:
            raise ValueError('a speed map needs at least two measured settings')
        speeds = np.array([p[0] for p in pts])
        rates = np.maximum.accumulate([p[1] for p in pts])  # faster settings are never slower
        keep = np.unique(rates, return_index=True)[1]       # lowest setting per distinct speed
        self.speeds, self.rates = speeds[keep], rates[keep]

    def rate_at(self, speed):
        return float(np.interp(speed, self.speeds, self.rates))

    def speed_for(self, deg_s, cap=100, floor=1, margin=1.15):
        """Lowest setting that moves at least `deg_s` (plus margin), within [floor, cap]."""
        want = deg_s * margin
        if want <= self.rates[0]:
            pick = self.speeds[0]       # even the slowest measured setting is fast enough
        elif want >= self.rates[-1]:
            pick = self.speeds[-1]
        else:
            pick = np.interp(want, self.rates, self.speeds)
        return int(min(cap, max(floor, round(float(pick)))))
