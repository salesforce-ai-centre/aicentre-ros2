import math
import os

import numpy as np
import pytest

from mycobot_bridge import bridge_probe, calibrate
from mycobot_bridge.arm_io import FakeArm, require_link
from mycobot_bridge.safety import LinkStats, SafetyFilter, SpeedMap, auto_speed
from mycobot_core import hardware

URDF = os.path.join(os.path.dirname(__file__), '..', '..', 'mycobot_ros2',
                    'mycobot_description', 'urdf', 'mycobot_320_pi_2022',
                    'mycobot_320_pi_2022.urdf')
LO, HI = [-2.0] * 6, [2.0] * 6


def test_target_is_clamped_to_limits():
    f = SafetyFilter(LO, HI, max_vel=100, margin=0.1)
    f.sync(np.zeros(6))
    assert np.allclose(f.step([5, -5, 0, 0, 0, 0], 1.0), [1.9, -1.9, 0, 0, 0, 0])


def test_soft_start_never_jumps_and_keeps_a_straight_path():
    f = SafetyFilter(LO, HI, max_vel=0.5)
    f.sync(np.zeros(6))
    target = np.array([1.0, 0.5, 0, 0, 0, 0])
    prev = np.zeros(6)
    for _ in range(40):
        cur = f.step(target, 0.1)
        assert np.max(np.abs(cur - prev)) <= 0.5 * 0.1 + 1e-9
        assert abs(cur[1] / max(cur[0], 1e-9) - 0.5) < 1e-6 or cur[0] == 0
        prev = cur
    assert f.at_target(target)


def test_estop_freezes_and_release_needs_resync():
    f = SafetyFilter(LO, HI, max_vel=1.0)
    f.sync(np.zeros(6))
    f.step([1, 0, 0, 0, 0, 0], 0.1)
    held = f.pos.copy()
    f.estop()
    assert np.allclose(f.step([-1, 0, 0, 0, 0, 0], 0.1), held)
    f.release()
    assert not f.synced
    with pytest.raises(RuntimeError):
        f.step([0] * 6, 0.1)


def test_fake_arm_lag_and_stop():
    now = [0.0]
    arm = FakeArm(tau=0.5, clock=lambda: now[0])
    arm.send_angles([10, 0, 0, 0, 0, 0], 25)
    now[0] = 0.5
    assert arm.get_angles()[0] == pytest.approx(10 * (1 - math.exp(-1)), rel=1e-6)
    arm.stop()
    held = arm.get_angles()[0]
    now[0] = 5.0
    assert arm.get_angles()[0] == pytest.approx(held)


def test_probe_analysis_recovers_ratio_and_lag():
    f, ratio, lag = 0.5, 0.6, 0.15
    t = np.arange(0, 10, 0.1)
    cmd = 3 * np.sin(2 * np.pi * f * t) + 1
    act = 3 * ratio * np.sin(2 * np.pi * f * (t - lag)) + 1
    r, ell = bridge_probe.analyze(t, cmd, act, f)
    assert r == pytest.approx(ratio, abs=1e-6) and ell == pytest.approx(lag, abs=1e-6)


def test_probe_skips_sweeps_faster_than_max_velocity():
    arm = FakeArm()
    out = bridge_probe.run(arm, 0, 10.0, [5.0], 0.3, 20, 25, 1.0, sleep=lambda s: None)
    assert out[0][1] is None and not arm.sent[:-1]


def test_hardware_round_trip(tmp_path):
    p = tmp_path / 'hw.yaml'
    assert hardware.load(p) == {}
    hardware.update('xylophone', {'keys': 15}, p)
    hardware.update('xylophone', {'mallet_length': 0.06}, p)
    hardware.update('whiteboard', {'pen_length': 0.1}, p)
    assert hardware.load(p) == {'xylophone': {'keys': 15, 'mallet_length': 0.06},
                                'whiteboard': {'pen_length': 0.1}}


def test_calibrate_xylophone_dry_run(tmp_path, monkeypatch):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    monkeypatch.setattr('builtins.input', lambda *_: '')
    out = tmp_path / 'hw.yaml'
    calibrate.main(['xylophone', '--dry-run', '--urdf', URDF, '--out', str(out),
                    '--mallet', '0.06', '--reach-tries', '2'])
    x = hardware.load(out)['xylophone']
    assert x['keys'] == 15 and x['mallet_length'] == 0.06 and len(x['first']) == 3


class _FlakyArm(FakeArm):
    """Raises on every command, like a dropped serial link."""

    def send_angles(self, deg, speed):
        raise OSError('serial port gone')


def test_bridge_stops_after_repeated_serial_faults():
    rclpy = pytest.importorskip('rclpy')
    from ament_index_python.packages import PackageNotFoundError
    from mycobot_bridge.real_bridge import RealBridge
    from sensor_msgs.msg import JointState
    rclpy.init()
    try:
        try:
            node = RealBridge()
        except PackageNotFoundError:
            pytest.skip('mycobot_description not installed')
        node.arm = _FlakyArm()
        node._on_command(JointState(position=[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]))
        for _ in range(5):
            node._tick()
        assert node.estopped and node.filter.stopped
        node.destroy_node()
    finally:
        rclpy.shutdown()


class _SilentArm(FakeArm):
    def get_angles(self):
        return None


class _BrokenPortArm(FakeArm):
    def get_angles(self):
        raise OSError('device reports readiness to read but returned no data')


def test_require_link_passes_through_a_working_arm():
    assert require_link(FakeArm(start_deg=[1, 2, 3, 4, 5, 6])) == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize('arm', [_SilentArm(), _BrokenPortArm()])
def test_require_link_exits_with_advice_when_the_arm_is_unreachable(arm):
    with pytest.raises(SystemExit) as e:
        require_link(arm, '/dev/ttyAMA0')
    assert 'fuser' in str(e.value)


def test_calibrate_never_releases_servos_if_the_link_is_bad(monkeypatch):
    arm = _SilentArm()
    monkeypatch.setattr(calibrate, 'RealArm', lambda *a: arm)
    with pytest.raises(SystemExit):
        calibrate.main(['xylophone', '--urdf', URDF])
    assert not arm.released


def test_xylophone_warnings_flag_an_impossible_span_and_unlevel_keys():
    assert calibrate.xylophone_warnings([0.233, 0.190, 0.001], [0.263, -0.133, -0.004])
    ok = calibrate.xylophone_warnings([0.24, 0.20, 0.045], [0.26, -0.20, 0.046])
    assert ok == []
    tilted = calibrate.xylophone_warnings([0.24, 0.20, 0.045], [0.26, -0.20, 0.10])
    assert any('height' in w for w in tilted)


def test_live_tip_prints_positions():
    lines = []
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    kin = calibrate.Arm(URDF, (0, 0, 0.05))
    calibrate.live_tip(FakeArm(), kin, seconds=0.01, out=lines.append, sleep=lambda s: None)
    assert lines and lines[0].startswith('tip  x=')


def test_parse_touch():
    assert calibrate.parse_touch('1,8,15') == [1, 8, 15]
    assert calibrate.parse_touch('all') == list(range(1, 16))
    for bad in ('3', '1,1', '0,5', '1,16'):
        with pytest.raises(ValueError):
            calibrate.parse_touch(bad)


def test_row_report_shows_spacing_and_straightness():
    touched = {1: [0.25, 0.2, 0.045], 8: [0.26, 0.0, 0.045], 15: [0.25, -0.2, 0.045]}
    text = '\n'.join(calibrate.row_report(touched))
    assert 'keys 1-8' in text and 'off a straight line' in text


def test_unreachable_keys_flags_a_row_out_of_reach():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    kin = calibrate.Arm(URDF, (0, 0, 0.05))
    far = [[0.6, 0.2 - 0.4 * k / 6, 0.045] for k in range(7)]
    assert len(calibrate.unreachable_keys(kin, far, tries=8, give_up_after=99)) == 7


def test_calibrate_xylophone_measuring_three_keys(tmp_path, monkeypatch):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    monkeypatch.setattr('builtins.input', lambda *_: '')
    out = tmp_path / 'hw.yaml'
    calibrate.main(['xylophone', '--dry-run', '--urdf', URDF, '--out', str(out),
                    '--touch', '1,8,15', '--reach-tries', '2'])
    x = hardware.load(out)['xylophone']
    assert sorted(x['touched']) == [1, 8, 15]


def test_choose_fit_picks_line_for_noise_and_curve_for_a_real_bend():
    base = {k + 1: np.array([0.25, 0.2 - 0.4 * k / 14, 0.045]) for k in range(15)}
    noisy = {k: p + (0, 0.011 if k == 8 else 0, 0) for k, p in base.items()}
    assert calibrate.choose_fit(noisy)[0] == 'line'
    bent = {k: p + (0.0002 * (k - 8) ** 2, 0, 0) for k, p in base.items()}
    assert calibrate.choose_fit(bent)[0] == 'curve'
    assert calibrate.choose_fit({1: base[1], 8: base[8], 15: base[15]})[0] == 'raw'
    assert calibrate.choose_fit(noisy, 'raw')[0] == 'raw'


def test_resolve_tool_prefers_the_command_line_then_the_measured_file(tmp_path):
    f = tmp_path / 'hw.yaml'
    t, src = calibrate.resolve_tool('xylophone', None, 0.05, f)
    assert t.tolist() == [0, 0, 0.05] and 'wrist axis' in src
    hardware.update('xylophone', {'tool_offset': [0.03, 0.0, 0.09]}, f)
    t, src = calibrate.resolve_tool('xylophone', None, 0.05, f)
    assert t.tolist() == [0.03, 0.0, 0.09] and 'measured' in src
    assert calibrate.resolve_tool('xylophone', '0.01,0.02,0.03', 0.05, f)[0].tolist() == [
        0.01, 0.02, 0.03]
    with pytest.raises(ValueError):
        calibrate.resolve_tool('xylophone', '1,2', 0.05, f)


def test_tool_report_rejects_a_wrist_that_barely_moved_or_noisy_touches():
    lines, ok = calibrate.tool_report(np.array([0.03, 0.0, 0.09]), np.zeros(3), 0.0008, 12)
    assert ok and 'x=+3.0' in lines[0]
    assert not calibrate.tool_report(np.zeros(3), np.zeros(3), 0.0008, 1e6)[1]
    assert not calibrate.tool_report(np.zeros(3), np.zeros(3), 0.02, 12)[1]


def test_calibrate_tool_refuses_to_save_when_the_wrist_never_moved(tmp_path, monkeypatch):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    monkeypatch.setattr('builtins.input', lambda *_: '')
    out = tmp_path / 'hw.yaml'
    with pytest.raises(SystemExit):
        calibrate.main(['tool', '--dry-run', '--urdf', URDF, '--out', str(out)])
    assert not out.exists()


def test_reach_check_does_not_cry_wolf_on_a_row_the_planner_can_play():
    """Regression: a quick check once reported key 14 of a reachable row as out of reach."""
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    first, last = np.array([0.261, 0.195, 0.045]), np.array([0.249, -0.133, 0.045])
    row = [first + (last - first) * k / 14 for k in range(15)]
    assert calibrate.unreachable_keys(calibrate.Arm(URDF, (0, 0, 0.05)), row) == []


def test_unreachable_report_names_each_key_and_its_distance():
    text = '\n'.join(calibrate.unreachable_report([[0.3, 0.4, 0.045]] * 3, [2, 3]))
    assert 'key 2' in text and 'key 3' in text and '50.0 cm' in text


def test_reach_check_stops_early_when_most_keys_fail():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    kin = calibrate.Arm(URDF, (0, 0, 0.05))
    far = [[0.6, 0.2 - 0.4 * k / 14, 0.045] for k in range(15)]
    assert len(calibrate.unreachable_keys(kin, far, tries=2)) == 6  # gave up, did not test all 15


def test_auto_speed_tracks_demand_within_the_cap():
    assert auto_speed(3.0, 0.1, 100.0, cap=100) == 39           # 30 deg/s of 100, plus margin
    assert auto_speed(3.0, 0.1, 100.0, cap=25) == 25            # never above the user's cap
    assert auto_speed(0.0, 0.1, 100.0, cap=100) == 5            # never stalls completely
    assert auto_speed(3.0, 0.1, 0.0, cap=40) == 40              # unmeasured: stay fixed


def test_link_stats_reports_rate_lateness_and_serial_time():
    st = LinkStats(0.1)
    for t in (0.0, 0.1, 0.2, 0.5, 0.6):       # one slow gap
        st.tick(t)
    st.send_ms += [20.0, 40.0]
    line = st.summary()
    assert 'late ticks 1/4' in line and 'send avg/max 30/40 ms' in line and 'read' in line
    assert st.summary() == ''                 # cleared after reporting


def test_fake_arm_speed_limit_and_speed_map_measurement():
    now = [0.0]

    def clock():
        return now[0]

    def sleep(dt):
        now[0] += dt
    arm = FakeArm(clock=clock, full_speed=120.0)
    for speed in (25, 50, 100):
        got = bridge_probe.measure_speed(arm, 0, 30.0, speed, clock=clock, sleep=sleep)
        assert got == pytest.approx(120.0 * speed / 100, rel=0.08)


def _bridge(args):
    rclpy = pytest.importorskip('rclpy')
    from ament_index_python.packages import PackageNotFoundError
    from mycobot_bridge.real_bridge import RealBridge
    rclpy.init(args=['--ros-args'] + args)
    try:
        return rclpy, RealBridge()
    except PackageNotFoundError:
        rclpy.shutdown()
        pytest.skip('mycobot_description not installed')


def test_bridge_auto_speed_and_read_decoupling():
    from sensor_msgs.msg import JointState
    rclpy, node = _bridge(['-p', 'speed_mode:=auto', '-p', 'full_speed_deg_s:=100.0',
                           '-p', 'speed:=100', '-p', 'read_hz:=2.0'])
    try:
        node.arm = FakeArm()
        calls = {'reads': 0}
        real_get = node.arm.get_angles

        def counting():
            calls['reads'] += 1
            return real_get()
        node.arm.get_angles = counting
        node._on_command(JointState(position=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        for _ in range(20):
            node._tick()
        assert calls['reads'] <= 6           # read at ~2 Hz of a 10 Hz loop, not every tick
        speeds = [sp for _, _, sp in node.arm.sent]
        assert speeds and all(5 <= sp <= 100 for sp in speeds) and 30 <= speeds[-1] <= 45
        node.destroy_node()
    finally:
        rclpy.shutdown()


# the table measured on the real arm (joint 1): not proportional, and saturating
MEASURED = {10: 27, 25: 36, 50: 59, 75: 67, 100: 67}


def test_speed_map_picks_the_lowest_setting_that_is_fast_enough():
    m = SpeedMap(MEASURED)
    assert m.speed_for(10, margin=1.0) == 10          # slower than the slowest measured: floor
    assert m.speed_for(36, margin=1.0) == 25
    assert 25 < m.speed_for(48, margin=1.0) < 50       # between two measurements
    assert m.speed_for(200, margin=1.0) == 75          # beyond the top: first setting at the top
    assert m.speed_for(60, margin=1.0, cap=40) == 40   # the user's cap wins
    assert m.rate_at(50) == pytest.approx(59)


def test_speed_map_beats_the_linear_guess_on_the_real_table():
    """A step needing ~28 deg/s: the old linear model chose 54 (twice as fast as needed)."""
    assert auto_speed(2.8, 0.1, 67.0, cap=100) > 50
    assert 10 < SpeedMap(MEASURED).speed_for(28.0) < 25   # about 19, not 54


def test_speed_map_rejects_too_little_data():
    with pytest.raises(ValueError):
        SpeedMap({50: 59})


def test_speed_map_is_saved_and_used_by_the_bridge(tmp_path, monkeypatch):
    hw = tmp_path / 'hw.yaml'
    hardware.update('bridge', {'speed_map': MEASURED}, hw)
    monkeypatch.setenv('MYCOBOT_HARDWARE', str(hw))
    from sensor_msgs.msg import JointState
    rclpy, node = _bridge(['-p', 'speed_mode:=auto', '-p', 'speed:=100'])
    try:
        assert node.speed_map is not None
        node.arm = FakeArm()
        node._on_command(JointState(position=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        for _ in range(6):
            node._tick()
        speeds = [sp for _, _, sp in node.arm.sent]
        # 0.5 rad/s is 28.6 deg/s: about setting 20 on this arm, far below the linear guess of 54
        assert speeds and 15 <= max(speeds) <= 25
        node.destroy_node()
    finally:
        rclpy.shutdown()


def test_link_stats_counts_steps_slower_than_the_arm_can_move():
    st = LinkStats(0.1)
    st.tick(0.0)
    st.tick(0.1)
    for slow in (True, True, False, False):
        st.note_step(slow)
    assert '50% of moving steps slower' in st.summary()
    st.tick(0.2)
    assert 'moving steps' not in st.summary()


def test_a_faster_cap_for_one_joint_lets_it_move_quicker_without_speeding_the_others():
    caps = [0.5] * 5 + [2.0]
    f = SafetyFilter([-3.0] * 6, [3.0] * 6, caps, margin=0.0)
    f.sync(np.zeros(6))
    step = f.step([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.1)          # only J6 moves
    assert step[5] == pytest.approx(0.2)                        # 2.0 rad/s * 0.1 s
    g = SafetyFilter([-3.0] * 6, [3.0] * 6, caps, margin=0.0)
    g.sync(np.zeros(6))
    both = g.step([1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.1)          # J1 is the limiting joint
    assert both[0] == pytest.approx(0.05) and both[5] == pytest.approx(0.05)
    h = SafetyFilter([-3.0] * 6, [3.0] * 6, 0.5, margin=0.0)    # a single cap still works
    h.sync(np.zeros(6))
    assert h.step([1.0] * 6, 0.1) == pytest.approx([0.05] * 6)
