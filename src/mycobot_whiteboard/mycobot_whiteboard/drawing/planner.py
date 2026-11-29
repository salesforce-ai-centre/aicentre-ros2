"""Turns strokes on a Board into a timed joint trajectory with pen up/down state."""
import bisect

import numpy as np


class DrawPlanner:
    def __init__(self, arm, board, draw_speed=0.03, travel_speed=0.12, lift=0.015,
                 press=0.0):
        self.arm, self.board = arm, board
        self.draw_speed, self.travel_speed = draw_speed, travel_speed
        self.lift, self.press = lift, press
        seed = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
        self.p = board.to_base(0, 0, lift)
        q, ok = arm.ik(board.to_base(0, 0, 0), seed, tries=300)  # surface first: most constrained
        if ok:
            self.q, ok = arm.ik(self.p, q)
        if not ok:
            raise RuntimeError('no arm pose found for the board centre; the board (or pen length) '
                               'may be out of reach')
        self.keys = [(0.0, self.q, False)]  # (time, joints, pen_down)
        self.skipped = 0

    def _go(self, target, speed, step, pen, last_pen=None):
        target = np.asarray(target, float)
        dist = np.linalg.norm(target - self.p)
        n = max(1, int(np.ceil(dist / step)))
        t, q = self.keys[-1][0], self.q
        new = []
        for i in range(1, n + 1):
            q, ok = self.arm._solve(self.p + (target - self.p) * i / n, q, 60)
            if not ok:
                return False
            t += dist / n / speed
            new.append((t, q, pen))
        if last_pen is not None and new:
            new[-1] = (*new[-1][:2], last_pen)
        self.keys += new
        self.q, self.p = q, target
        return True

    def _stroke(self, s):
        b, lift = self.board, self.lift
        up = lambda pt: b.to_base(*pt, lift)                # noqa: E731
        dn = lambda pt: b.to_base(*pt, -self.press)         # noqa: E731
        ok = (self._go(up(s[0]), self.travel_speed, 0.005, False)
              and self._go(dn(s[0]), self.draw_speed * 2, 0.002, False, last_pen=True))
        for pt in s[1:] if ok else []:
            ok = ok and self._go(dn(pt), self.draw_speed, 0.002, True)
        return ok and self._go(up(s[-1]), self.draw_speed * 2, 0.002, False)

    def plan(self, strokes):
        """Appends the strokes; unreachable ones are skipped. Returns number skipped."""
        skipped = 0
        for s in strokes:
            saved = (len(self.keys), self.q, self.p.copy())
            if not self._stroke(s):
                del self.keys[saved[0]:]
                self.q, self.p = saved[1], saved[2]
                skipped += 1
        self.skipped += skipped
        self._go(self.board.to_base(0, 0, self.lift), self.travel_speed, 0.005, False)
        self.times = [k[0] for k in self.keys]
        return skipped

    @property
    def duration(self):
        return self.keys[-1][0]

    def _locate(self, t):
        times = [k[0] for k in self.keys]
        i = min(max(bisect.bisect_right(times, t) - 1, 0), len(times) - 2)
        return i, times

    def q_at(self, t):
        if len(self.keys) < 2 or t <= 0:
            return self.keys[0][1]
        if t >= self.duration:
            return self.keys[-1][1]
        i, times = self._locate(t)
        (t0, q0, _), (t1, q1, _) = self.keys[i], self.keys[i + 1]
        return q0 + (q1 - q0) * ((t - t0) / (t1 - t0))

    def pen_at(self, t):
        if len(self.keys) < 2 or t <= 0 or t >= self.duration:
            return False
        i, _ = self._locate(t)
        return self.keys[i][2] and self.keys[i + 1][2]
