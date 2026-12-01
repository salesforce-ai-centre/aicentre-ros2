"""Guided calibration: hand-guide the tool tip to marked points, save them to hardware.yaml.

    calibrate xylophone --mallet 0.05      lowest key centre, then highest key centre
    calibrate whiteboard --pen 0.10        bottom-left, bottom-right, top-left corners
                                           (labelled as seen from the arm's side)
    calibrate tip --mallet 0.05            live readout of the tool tip, to check distances
                                           and heights with a ruler (saves nothing)
Servos are released so you can move the arm by hand, then locked again.
"""
import argparse
import os
import time

import numpy as np

from mycobot_bridge.arm_io import FakeArm, RealArm, require_link
from mycobot_core import hardware
from mycobot_core.kinematics import Arm

URDF = 'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf'


def tip_position(kin, angles_deg):
    """Tool-tip xyz in the base frame for joint angles in degrees."""
    return kin.fk(np.radians(angles_deg))[:3, 3]


def record(arm, kin, prompt, ask=None):
    (ask or input)(f'{prompt}  [Enter to record] ')
    for _ in range(5):
        deg = arm.get_angles()
        if deg is not None:
            p = tip_position(kin, deg)
            print(f'  recorded tip at x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} m')
            return [round(float(v), 4) for v in p]
    raise RuntimeError('could not read the arm angles')


def xylophone_warnings(first, last, keys=15, key_width=0.026, level_tol=0.015):
    """Reasons the two recorded key positions can't both be right (empty list if plausible)."""
    first, last = np.asarray(first, float), np.asarray(last, float)
    span = float(np.linalg.norm(last - first))
    pitch = span / (keys - 1)
    out = []
    if pitch < key_width:
        out.append(f'the end keys are {span * 100:.1f} cm apart, a spacing of '
                   f'{pitch * 1000:.0f} mm, but the keys are {key_width * 1000:.0f} mm wide, so they would overlap. '
                   f'At least {(keys - 1) * key_width * 100:.1f} cm is needed. Were the touched '
                   'points really the centres of the two end keys?')
    if abs(first[2] - last[2]) > level_tol:
        out.append(f'the two points differ in height by {abs(first[2] - last[2]) * 100:.1f} cm; '
                   'the key tops should be level')
    return out


def live_tip(arm, kin, seconds=None, rate=5.0, out=print, sleep=time.sleep):
    """Print the tool tip position until Ctrl-C (or `seconds`)."""
    end = None if seconds is None else time.monotonic() + seconds
    try:
        while end is None or time.monotonic() < end:
            deg = arm.get_angles()
            if deg is not None:
                p = tip_position(kin, deg)
                out(f'tip  x={p[0]:+.3f}  y={p[1]:+.3f}  z={p[2]:+.3f} m')
            sleep(1.0 / rate)
    except KeyboardInterrupt:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['xylophone', 'whiteboard', 'tip'])
    ap.add_argument('--mallet', type=float, default=0.05, help='mallet length past flange (m)')
    ap.add_argument('--pen', type=float, default=0.10, help='pen length past flange (m)')
    ap.add_argument('--keys', type=int, default=15)
    ap.add_argument('--key-width', type=float, default=0.026, help='for the sanity check (m)')
    ap.add_argument('--seconds', type=float, help='tip mode: stop after this long')
    ap.add_argument('--port', default='/dev/ttyAMA0')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--urdf')
    ap.add_argument('--out', help='hardware.yaml path (default ~/.mycobot/hardware.yaml)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)

    urdf = a.urdf
    if urdf is None:
        from ament_index_python.packages import get_package_share_directory
        urdf = os.path.join(get_package_share_directory('mycobot_description'), URDF)
    length = a.pen if a.what == 'whiteboard' else a.mallet
    kin = Arm(urdf, (0.0, 0.0, length))
    arm = FakeArm() if a.dry_run else RealArm(a.port, a.baud)
    require_link(arm, a.port)  # never go limp on an arm we can't read

    arm.release()
    print('Servos released: the arm will go limp. Support it while you position the tip.')
    try:
        if a.what == 'tip':
            print('Move the tool tip by hand; Ctrl-C to finish. Compare with a ruler.')
            live_tip(arm, kin, a.seconds)
            return
        if a.what == 'xylophone':
            first = record(arm, kin, 'Touch the mallet to the CENTRE of the LOWEST key')
            last = record(arm, kin, 'Touch the mallet to the CENTRE of the HIGHEST key')
            values = {'first': first, 'last': last, 'keys': a.keys, 'mallet_length': length}
            for w in xylophone_warnings(first, last, a.keys, a.key_width):
                print(f'WARNING: {w}')
        else:
            p0 = record(arm, kin, 'Touch the pen to the BOTTOM-LEFT corner')
            px = record(arm, kin, 'Touch the pen to the BOTTOM-RIGHT corner')
            py = record(arm, kin, 'Touch the pen to the TOP-LEFT corner')
            values = {'p0': p0, 'px': px, 'py': py, 'pen_length': length}
    finally:
        arm.lock()
    path = hardware.update(a.what, values, a.out)
    print(f'Saved {a.what} calibration to {path}')
