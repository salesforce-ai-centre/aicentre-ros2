"""Arm connections: the real myCobot 320 over serial, and a fake for tests and dry runs.

Both speak degrees, like pymycobot. `get_angles` returns None when a read fails.
"""
import math
import time


class FakeArm:
    """Stand-in arm: moves toward the last command with a first-order lag `tau` (s)."""

    def __init__(self, start_deg=None, tau=0.0, clock=time.monotonic):
        self.state = list(start_deg or [0.0] * 6)
        self.target = list(self.state)
        self.tau, self.clock, self.t = tau, clock, clock()
        self.sent, self.stopped, self.released = [], False, False

    def _advance(self):
        now = self.clock()
        dt, self.t = now - self.t, now
        k = 1.0 if self.tau <= 0 else 1.0 - math.exp(-dt / self.tau)
        if not self.stopped:
            self.state = [s + (g - s) * k for s, g in zip(self.state, self.target)]

    def get_angles(self):
        self._advance()
        return list(self.state)

    def send_angles(self, deg, speed):
        self._advance()
        self.stopped = False
        self.target = list(deg)
        self.sent.append((self.clock(), list(deg), speed))

    def stop(self):
        self._advance()
        self.stopped = True

    def release(self):
        self.released = True

    def lock(self):
        self.released = False

    def close(self):
        pass


class RealArm:
    """myCobot 320 through pymycobot (install it on the machine wired to the arm)."""

    def __init__(self, port='/dev/ttyAMA0', baud=115200):
        from pymycobot.mycobot320 import MyCobot320  # as the upstream slider_control does
        self.mc = MyCobot320(port, baud)
        time.sleep(0.05)
        self.mc.set_fresh_mode(1)  # newest command wins instead of queueing
        time.sleep(0.05)

    def get_angles(self):
        a = self.mc.get_angles()
        ok = isinstance(a, (list, tuple)) and len(a) == 6 and all(
            isinstance(v, (int, float)) for v in a)
        return [float(v) for v in a] if ok else None

    def send_angles(self, deg, speed):
        self.mc.send_angles([round(float(d), 2) for d in deg], int(speed))

    def stop(self):
        self.mc.stop()

    def release(self):
        self.mc.release_all_servos()

    def lock(self):
        self.mc.power_on()

    def close(self):
        pass
