"""Measures how closely the arm follows a command stream, before trusting it with a demo.

Sweeps one joint in a small sine at several frequencies and reports, for each, how much of the
amplitude the arm achieved and how late it was. Run with --dry-run first.
"""
import argparse
import math
import time

import numpy as np

from mycobot_bridge.arm_io import FakeArm, RealArm, require_link
from mycobot_core import hardware


def analyze(t, cmd, act, freq):
    """(amplitude ratio actual/commanded, lag in seconds) of two sampled sines at `freq`."""
    t = np.asarray(t, float)
    basis = np.column_stack([np.sin(2 * np.pi * freq * t), np.cos(2 * np.pi * freq * t),
                             np.ones_like(t)])
    (sa, ca, _), *_ = np.linalg.lstsq(basis, np.asarray(cmd, float), rcond=None)
    (sb, cb, _), *_ = np.linalg.lstsq(basis, np.asarray(act, float), rcond=None)
    ratio = math.hypot(sb, cb) / max(math.hypot(sa, ca), 1e-12)
    lag = (math.atan2(ca, sa) - math.atan2(cb, sb)) % (2 * math.pi)
    if lag > math.pi:
        lag -= 2 * math.pi
    return ratio, lag / (2 * math.pi * freq)


def run(arm, joint, amp_deg, freqs, seconds, rate, speed, max_vel, sleep=time.sleep,
        clock=time.monotonic):
    start = arm.get_angles()
    if start is None:
        raise RuntimeError('cannot read the arm angles')
    amp = math.radians(amp_deg)
    results = []
    for f in freqs:
        if amp * 2 * math.pi * f > max_vel:
            results.append((f, None, None, 'skipped: faster than max velocity'))
            continue
        ts, cmds, acts = [], [], []
        t0 = clock()
        while (t := clock() - t0) < seconds:
            c = start[joint] + amp_deg * math.sin(2 * math.pi * f * t)
            goal = list(start)
            goal[joint] = c
            arm.send_angles(goal, speed)
            sleep(1.0 / rate)
            a = arm.get_angles()
            if a is not None:
                ts.append(t), cmds.append(c), acts.append(a[joint])
        ratio, lag = analyze(ts, cmds, acts, f)
        results.append((f, ratio, lag, f'{len(ts)} samples'))
    arm.send_angles(list(start), speed)
    return results


def measure_speed(arm, joint, amp_deg, speed, clock=time.monotonic, sleep=time.sleep,
                  timeout=15.0, poll=0.02):
    """deg/s the arm achieves at pymycobot `speed`, from the time between 10% and 90% of a move."""
    start = arm.get_angles()
    goal = list(start)
    goal[joint] = start[joint] + amp_deg
    arm.send_angles(goal, speed)
    t0, t10, t90 = clock(), None, None
    while clock() - t0 < timeout:
        a = arm.get_angles()
        if a is not None:
            frac = (a[joint] - start[joint]) / amp_deg
            if t10 is None and frac >= 0.1:
                t10 = clock()
            if t90 is None and frac >= 0.9:
                t90 = clock()
                break
        sleep(poll)
    arm.send_angles(list(start), speed)
    while clock() - t0 < timeout * 2:  # let it come home before the next test
        a = arm.get_angles()
        if a is not None and abs(a[joint] - start[joint]) < 0.5:
            break
        sleep(poll)
    if t10 is None or t90 is None or t90 <= t10:
        return None
    return 0.8 * amp_deg / (t90 - t10)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', default='/dev/ttyAMA0')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--joint', type=int, default=0, help='joint index 0-5 (default: base)')
    ap.add_argument('--amp-deg', type=float, default=8.0)
    ap.add_argument('--freqs', default='0.1,0.25,0.5,1.0')
    ap.add_argument('--seconds', type=float, default=6.0)
    ap.add_argument('--rate', type=float, default=10.0, help='command rate (Hz)')
    ap.add_argument('--speed', type=int, default=25)
    ap.add_argument('--max-vel', type=float, default=1.0, help='skip faster sweeps (rad/s)')
    ap.add_argument('--speeds', default='5,10,25,50,75,100',
                    help='--speed-map: pymycobot speed settings to measure')
    ap.add_argument('--save', action='store_true',
                    help='--speed-map: store the result in hardware.yaml for the bridge')
    ap.add_argument('--out', help='hardware.yaml path for --save')
    ap.add_argument('--speed-map', action='store_true',
                    help='measure deg/s at several speed settings instead of the sweep test')
    ap.add_argument('--dry-run', action='store_true', help='use a fake arm with --lag')
    ap.add_argument('--lag', type=float, default=0.2, help='fake arm time constant (s)')
    a = ap.parse_args(argv)
    arm = FakeArm(tau=a.lag) if a.dry_run else RealArm(a.port, a.baud)
    require_link(arm, a.port)
    if not a.dry_run:
        input(f'Joint {a.joint} will swing +/-{a.amp_deg} deg. Keep the arm clear, '
              'hand near power. Enter to start...')
    if a.speed_map:
        amp = min(max(a.amp_deg, 20.0), 45.0)
        print(f'Each test moves joint {a.joint} by {amp:.0f} degrees and back.')
        print(f'{"speed":>6} {"deg/s":>8}')
        table = {}
        for sp in (int(x) for x in a.speeds.split(',')):
            r = measure_speed(arm, a.joint, amp, sp)
            print(f'{sp:>6} {"-" if r is None else f"{r:.0f}":>8}')
            if r:
                table[sp] = round(r, 1)
        if a.save and len(table) >= 2:
            path = hardware.update('bridge', {'speed_map': table}, a.out)
            print(f'\nSaved to {path}. Run the bridge with speed_mode:=auto to use it.')
        elif len(table) >= 2:
            print('\nAdd --save to keep this for the bridge (speed_mode:=auto).')
        return
    freqs = [float(x) for x in a.freqs.split(',')]
    print(f'{"Hz":>6} {"amp ratio":>10} {"lag (s)":>9}  note')
    for f, ratio, lag, note in run(arm, a.joint, a.amp_deg, freqs, a.seconds, a.rate,
                                   a.speed, a.max_vel):
        r = '-' if ratio is None else f'{ratio:.2f}'
        lg = '-' if lag is None else f'{lag:.2f}'
        print(f'{f:>6.2f} {r:>10} {lg:>9}  {note}')
    print('\nAmplitude ratio near 1.0 means the arm kept up; the lag is how far behind it ran.')
