"""Guided calibration: hand-guide the tool tip to marked points, save them to hardware.yaml.

    calibrate xylophone --mallet 0.05      lowest key centre, then highest key centre
    calibrate xylophone --touch 1,8,15     also measure the middle key, so uneven spacing or a
                                           bent row is followed instead of assumed
    calibrate xylophone --touch all        measure every key; a line or curve is fitted through
                                           them so one badly placed touch doesn't skew a key
                                           (--fit raw|line|curve|auto, default auto)
    calibrate whiteboard --pen 0.10        bottom-left, bottom-right, top-left corners
                                           (labelled as seen from the arm's side)
    calibrate tool --for xylophone         measure where the mallet/pen tip is relative to the
                                           wrist (any holder, any offset): touch ONE fixed point
                                           from several wrist angles. Do this first.
    calibrate tip                          live readout of the tool tip, to check distances
                                           and heights with a ruler (saves nothing)
Servos are released so you can move the arm by hand, then locked again.
"""
import argparse
import os
import time

import numpy as np

from mycobot_bridge.arm_io import FakeArm, RealArm, require_link
from mycobot_core import hardware
from mycobot_core.geometry import fit_residual, fit_row, interpolate_row, solve_tool_offset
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


def record_pose(arm, kin, prompt, ask=None):
    """Wrist orientation and position (base frame) at one reading, for tool calibration."""
    (ask or input)(f'{prompt}  [Enter to record] ')
    for _ in range(5):
        deg = arm.get_angles()
        if deg is not None:
            T = kin.fk(np.radians(deg))
            print(f'  recorded wrist at x={T[0, 3]:.3f} y={T[1, 3]:.3f} z={T[2, 3]:.3f} m')
            return T[:3, :3].copy(), T[:3, 3].copy()
    raise RuntimeError('could not read the arm angles')


def xylophone_warnings(first, last, keys=15, key_width=0.026, level_tol=0.015):
    """Reasons the two recorded key positions can't both be right (empty list if plausible)."""
    first, last = np.asarray(first, float), np.asarray(last, float)
    span = float(np.linalg.norm(last - first))
    pitch = span / (keys - 1)
    out = []
    if pitch < key_width:
        out.append(
            f'the end keys are {span * 100:.1f} cm apart, a spacing of {pitch * 1000:.0f} mm, '
            f'which is less than the {key_width * 1000:.0f} mm key width given (--key-width). '
            'Either the keys are narrower than that, or the arm\'s scale is off; the planner '
            'uses the positions you measured either way. Check with a ruler.')
    if abs(first[2] - last[2]) > level_tol:
        out.append(f'the two points differ in height by {abs(first[2] - last[2]) * 100:.1f} cm; '
                   'the key tops should be level')
    return out


def resolve_tool(section, explicit=None, scalar=0.05, path=None):
    """The tool offset (x, y, z in the wrist frame, m) and where it came from."""
    if explicit:
        vals = [float(v) for v in explicit.split(',')]
        if len(vals) != 3:
            raise ValueError('--tool-offset needs x,y,z')
        return np.array(vals), 'given on the command line'
    cfg = hardware.load(path).get(section, {})
    if cfg.get('tool_offset'):
        return np.array(cfg['tool_offset'], float), 'hardware.yaml (measured)'
    return np.array([0.0, 0.0, scalar]), f'straight along the wrist axis, {scalar * 100:.0f} cm'


def tool_report(offset, point, rms, cond, rms_ok=0.003, cond_ok=200.0):
    """Lines describing a tool-centre-point result, and whether it can be trusted."""
    x, y, z = (offset * 100).tolist()
    lines = [f'  tool offset in the wrist frame: x={x:+.1f} y={y:+.1f} z={z:+.1f} cm',
             f'  touches agree to {rms * 1000:.1f} mm (rms); conditioning {cond:.0f}']
    ok = True
    if cond > cond_ok:
        ok = False
        lines.append('  PROBLEM: the wrist barely changed angle between touches, so the offset '
                     'cannot be separated from the touch point. Tilt and turn the wrist much '
                     'more (at least 30 degrees each way, around different axes).')
    if rms > rms_ok:
        ok = False
        lines.append(f'  PROBLEM: the touches disagree by {rms * 1000:.1f} mm; the tip was not '
                     f'on the same point each time (limit {rms_ok * 1000:.0f} mm).')
    return lines, ok


def parse_touch(spec, keys=15):
    """Key numbers to measure, from 'all' or a list like '1,8,15'."""
    nums = list(range(1, keys + 1)) if spec == 'all' else [int(x) for x in spec.split(',')]
    if len(set(nums)) < 2 or len(set(nums)) != len(nums) or min(nums) < 1 or max(nums) > keys:
        raise ValueError(f'--touch needs two or more different key numbers from 1 to {keys}')
    return nums


def row_report(touched):
    """Spacing and straightness of the measured keys, as lines of text."""
    nums = sorted(touched)
    pts = {n: np.asarray(touched[n], float) for n in nums}
    lines = [f'  keys {a}-{b}: {np.linalg.norm(pts[b] - pts[a]) / (b - a) * 1000:.1f} mm per key'
             for a, b in zip(nums, nums[1:])]
    a, b = pts[nums[0]], pts[nums[-1]]
    if len(nums) >= 3 and np.linalg.norm(b - a) > 1e-9:
        d = (b - a) / np.linalg.norm(b - a)
        off = [np.linalg.norm((pts[n] - a) - ((pts[n] - a) @ d) * d) for n in nums[1:-1]]
        lines.append(f'  middle keys sit up to {max(off) * 1000:.1f} mm off a straight line')
    return lines


def choose_fit(touched, requested='auto', tight=0.006):
    """Which row model to use: 'raw', 'line' or 'curve'. Returns (name, line_err, curve_err)."""
    n = len(touched)
    line = fit_residual(touched, 1) if n >= 3 else None
    curve = fit_residual(touched, 2) if n >= 4 else None
    if requested != 'auto':
        return requested, line, curve
    if n < 5:
        return 'raw', line, curve   # too few points to tell touch noise from the real shape
    if curve is not None and curve < 0.5 * line and line > tight:
        return 'curve', line, curve  # the row is genuinely bent
    return 'line', line, curve


def unreachable_keys(kin, positions, hover=0.025, tries=300, give_up_after=6):
    """1-based numbers of keys the arm can't reach with the mallet vertical (hover and strike).

    Uses the same effort as the planner (start from the neighbouring key, then many random
    restarts), so a key is only reported when the planner would also fail on it. A quick
    check gives false alarms: the solver can get stuck on points that are easily reachable.
    Stops after `give_up_after` failures (then the data is more likely wrong than the reach).
    """
    pos = np.asarray(positions, float)
    q = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
    mid = len(pos) // 2
    q, _ = kin.ik(pos[mid] + (0, 0, hover), q, tries=tries)
    bad = []
    for k in sorted(range(len(pos)), key=lambda k: abs(k - mid)):
        good = True
        for dz in (hover, 0.0):
            target = pos[k] + (0, 0, dz)
            q2, ok = kin._solve(target, q, 80)
            if not ok:
                q2, ok = kin.ik(target, q, tries=tries)
            good &= bool(ok)
            if ok:
                q = q2
            else:
                break
        if not good:
            bad.append(k + 1)
            if len(bad) >= give_up_after:
                break
    return sorted(bad)


def unreachable_report(positions, bad):
    """Plain-language lines for keys the planner would not reach."""
    lines = []
    for k in bad:
        x, y, z = positions[k - 1]
        lines.append(f'  key {k}: x={x:.3f} y={y:.3f} z={z:.3f}, {np.hypot(x, y) * 100:.1f} cm '
                     'from the base axis')
    return lines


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
    ap.add_argument('what', choices=['xylophone', 'whiteboard', 'tool', 'tip'])
    ap.add_argument('--for', dest='section', default='xylophone',
                    choices=['xylophone', 'whiteboard'],
                    help='tool/tip modes: which tool (default xylophone)')
    ap.add_argument('--tool-offset', help='x,y,z of the tip in the wrist frame (m); '
                    'overrides the measured value')
    ap.add_argument('--poses', type=int, default=6, help='tool mode: number of touches')
    ap.add_argument('--mallet', type=float, default=0.05, help='mallet length past flange (m)')
    ap.add_argument('--pen', type=float, default=0.10, help='pen length past flange (m)')
    ap.add_argument('--keys', type=int, default=15)
    ap.add_argument('--touch', default='1,15',
                    help="xylophone: key numbers to measure, e.g. 1,8,15 or all (1 = lowest)")
    ap.add_argument('--fit', default='auto', choices=['auto', 'raw', 'line', 'curve'],
                    help='xylophone: how to turn the measured keys into a row')
    ap.add_argument('--reach-tries', type=int, default=300,
                    help='xylophone: solver restarts per key in the reach check')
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
    section = 'whiteboard' if a.what == 'whiteboard' else a.section
    if a.what == 'tool':
        tool, source = np.zeros(3), 'none (measuring it)'
    else:
        tool, source = resolve_tool(section, a.tool_offset,
                                    a.pen if section == 'whiteboard' else a.mallet, a.out)
    kin = Arm(urdf, tuple(tool))
    print(f'Tool offset used: {np.round(tool, 4).tolist()} m ({source})')
    arm = FakeArm() if a.dry_run else RealArm(a.port, a.baud)
    require_link(arm, a.port)  # never go limp on an arm we can't read

    arm.release()
    print('Servos released: the arm will go limp. Support it while you position the tip.')
    try:
        if a.what == 'tool':
            bare = kin  # no tool offset: the flange pose is what we need
            print('Put the tool tip on ONE fixed point (mark it with a dot). Keep it there and '
                  'change the wrist angle a lot for each touch.')
            rots, poss = [], []
            for i in range(a.poses):
                rot, pos = record_pose(arm, bare, f'Touch {i + 1}/{a.poses}: tip on the dot, '
                                       'wrist tilted a new way')
                rots.append(rot)
                poss.append(pos)
            offset, point, rms, cond = solve_tool_offset(rots, poss)
            lines, good = tool_report(offset, point, rms, cond)
            print('\n'.join(lines))
            if not good:
                raise SystemExit('Not saved. Repeat the tool calibration.')
            values = {'tool_offset': offset.round(4).tolist()}
            path = hardware.update(section, values, a.out)
            print(f'Saved {section} tool offset to {path}. Now calibrate the keys/board.')
            return
        if a.what == 'tip':
            print('Move the tool tip by hand; Ctrl-C to finish. Compare with a ruler.')
            live_tip(arm, kin, a.seconds)
            return
        if a.what == 'xylophone':
            nums = parse_touch(a.touch, a.keys)
            touched = {}
            for n in nums:
                note = ' (key 1 is the lowest, longest key)' if n == nums[0] else ''
                touched[n] = record(arm, kin, f'Touch the mallet to the CENTRE of key {n}{note}')
            fit, line_err, curve_err = choose_fit(touched, a.fit)
            degree = {'line': 1, 'curve': 2}.get(fit)
            pos = (interpolate_row(touched, a.keys) if degree is None
                   else fit_row(touched, a.keys, degree))
            first, last = pos[0].round(4).tolist(), pos[-1].round(4).tolist()
            values = {'first': first, 'last': last, 'keys': a.keys,
                      'mallet_length': float(tool[2]), 'tool_offset': tool.round(4).tolist(),
                      'touched': touched, 'row_fit': fit}
            print(f'Key 1 at {first}, key {a.keys} at {last}')
            print('\n'.join(row_report(touched)))
            if line_err is not None:
                curve_txt = ('' if curve_err is None
                             else f'; gentle curve {curve_err * 1000:.1f} mm')
                print(f'  worst touch vs a best-fit straight line: {line_err * 1000:.1f} mm'
                      f'{curve_txt}')
            print(f'  using: {fit}' + {
                'raw': ' (positions exactly as touched)',
                'line': ' (a straight line fitted through all the touches)',
                'curve': ' (a gentle curve fitted through all the touches)'}[fit])
            for w in xylophone_warnings(first, last, a.keys, a.key_width):
                print(f'WARNING: {w}')
            bad = unreachable_keys(kin, pos, tries=a.reach_tries)
            if bad:
                print(f'WARNING: the planner could not reach keys {bad} with the mallet '
                      'vertical, even after many tries. Where they are:')
                print('\n'.join(unreachable_report(pos, bad)))
                print('  You touched them, but possibly with the mallet tilted. Move the '
                      'xylophone, or play fewer keys.')
            else:
                print('  All keys are reachable with the mallet vertical.')
        else:
            p0 = record(arm, kin, 'Touch the pen to the BOTTOM-LEFT corner')
            px = record(arm, kin, 'Touch the pen to the BOTTOM-RIGHT corner')
            py = record(arm, kin, 'Touch the pen to the TOP-LEFT corner')
            values = {'p0': p0, 'px': px, 'py': py, 'pen_length': float(tool[2]),
                      'tool_offset': tool.round(4).tolist()}
    finally:
        arm.lock()
    path = hardware.update(a.what, values, a.out)
    print(f'Saved {a.what} calibration to {path}')
