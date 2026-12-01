"""Arm connections: the real myCobot 320 over serial, and a fake for tests and dry runs.

Both speak degrees, like pymycobot. `get_angles` returns None when a read fails.
"""
import math
import time


class FakeArm:
    """Stand-in arm: moves toward the last command with a first-order lag `tau` (s)."""

    def __init__(self, start_deg=None, tau=0.0, clock=time.monotonic, full_speed=None):
        self.state = list(start_deg or [0.0] * 6)
        self.target = list(self.state)
        self.tau, self.clock, self.t = tau, clock, clock()
        self.full_speed, self.speed = full_speed, 100  # deg/s at speed 100 (None: no limit)
        self.sent, self.stopped, self.released = [], False, False

    def _advance(self):
        now = self.clock()
        dt, self.t = now - self.t, now
        k = 1.0 if self.tau <= 0 else 1.0 - math.exp(-dt / self.tau)
        if self.stopped:
            return
        if self.full_speed:  # each joint moves toward its target at a speed-limited rate
            step = self.full_speed * self.speed / 100.0 * dt
            self.state = [s + max(-step, min(step, g - s))
                          for s, g in zip(self.state, self.target)]
        else:
            self.state = [s + (g - s) * k for s, g in zip(self.state, self.target)]

    def get_angles(self):
        self._advance()
        return list(self.state)

    def send_angles(self, deg, speed):
        self._advance()
        self.stopped = False
        self.target, self.speed = list(deg), speed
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


LINK_HELP = """Cannot talk to the arm. Usual causes, in order:
  1. Another program has the serial port open (a running real_bridge, bridge_probe, calibrate,
     slider_control, or the stock myCobot software). Check:  sudo fuser -v {port}
  2. The arm is off, or its controller isn't in the mode that answers serial commands
     (check the arm's screen / Elephant Robotics docs for 'Transponder' mode).
  3. Wrong port, or no permission (sudo usermod -aG dialout $USER, then log in again)."""


def require_link(arm, port='/dev/ttyAMA0'):
    """Read the arm's angles once, or exit with advice. Call before anything that moves it."""
    try:
        angles = arm.get_angles()
    except Exception as e:  # serial errors surface here
        raise SystemExit(f'{LINK_HELP.format(port=port)}\n\nError: {e}')
    if angles is None:
        raise SystemExit(f'{LINK_HELP.format(port=port)}\n\nThe arm did not answer.')
    return angles
