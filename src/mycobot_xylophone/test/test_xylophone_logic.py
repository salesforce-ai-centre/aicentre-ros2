import os

import numpy as np
import pytest

from mycobot_xylophone import xylophone_logic as xl

URDF = os.path.join(os.path.dirname(__file__), '..', '..', 'mycobot_ros2',
                    'mycobot_description', 'urdf', 'mycobot_320_pi_2022',
                    'mycobot_320_pi_2022.urdf')


@pytest.fixture(scope='module')
def perf():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    return xl.Performer(URDF)


def test_bars():
    assert len(xl.BARS) == 15 and xl.parse_note('C6') == xl.LOWEST


def test_fit_to_range_folds_and_naturalises():
    notes, warns = xl.fit_to_range([(0, 60, 1), (1, 61, 1), (2, 200, 1)])
    assert all(xl.LOWEST <= n <= xl.HIGHEST and n % 12 in xl.NATURALS for _, n, _ in notes)
    assert warns


def test_every_bar_reachable(perf):
    assert set(perf.hover) == set(xl.BARS)


def test_strike_times_and_pose(perf):
    notes, _ = xl.fit_to_range(xl.builtin_song('twinkle'))
    perf.schedule(notes, 90)
    assert len(perf.events) == len(notes)
    t, n = perf.events[3]
    tip = perf.arm.fk(perf.q_at(t))[:3, 3]
    x, y = xl.bar_xy(n)
    assert abs(tip[0] - x) < 2e-3 and abs(tip[1] - y) < 2e-3 and tip[2] < xl.BAR_TOP_Z


def test_speed_check(perf):
    fast = [(i * 0.5, xl.BARS[(i * 7) % 15], 1) for i in range(8)]
    scale, _ = perf.schedule(fast, 240, auto_tempo=True)
    assert scale > 1
    _, warns = perf.schedule(fast, 240, auto_tempo=False)
    assert warns


def _write_midi(path):
    import mido
    mid = mido.MidiFile(ticks_per_beat=480)

    def part(msgs):
        tr = mido.MidiTrack()
        tr.extend(msgs)
        mid.tracks.append(tr)

    def notes(ch, pitches, gap=480):
        out = []
        for n in pitches:
            out += [mido.Message('note_on', channel=ch, note=n, velocity=80, time=0),
                    mido.Message('note_off', channel=ch, note=n, velocity=0, time=gap)]
        return out
    part([mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(100))])
    part(notes(0, [36, 43, 36, 43], 960))                      # bass
    part(notes(1, [67, 69, 71, 72, 74, 76, 78, 79]))           # melody in G major (F#)
    part(notes(9, [36, 38] * 8, 240))                          # drums: busiest, must be skipped
    mid.save(path)


def test_read_midi_picks_melody_and_tempo(tmp_path):
    f = str(tmp_path / 'song.mid')
    _write_midi(f)
    notes, info = xl.read_midi(f)
    assert [n for _, n, _ in notes] == [67, 69, 71, 72, 74, 76, 78, 79]
    assert info['bpm'] == pytest.approx(100) and 'channel 1' in info['part']
    assert notes[0][0] == 0 and notes[1][0] == pytest.approx(1.0)
    only_bass, _ = xl.read_midi(f, track=1)
    assert [n for _, n, _ in only_bass][0] == 36


def test_auto_key_removes_sharps(tmp_path):
    f = str(tmp_path / 'song.mid')
    _write_midi(f)
    notes, _ = xl.read_midi(f)
    _, plain = xl.fit_to_range(notes)
    fitted, warns = xl.fit_to_range(notes, auto_key=True)
    assert any('lowered' in w for w in plain)
    assert not any('lowered' in w for w in warns) and any('auto-key' in w for w in warns)
    assert all(n % 12 in xl.NATURALS for _, n, _ in fitted)


def test_default_instrument_matches_the_original_layout():
    inst = xl.Instrument()
    for n in xl.BARS:
        x, y = xl.bar_xy(n)
        assert inst.pos(n) == pytest.approx([x, y, xl.BAR_TOP_Z])
    assert inst.pitch == pytest.approx(xl.PITCH) and inst.yaw == pytest.approx(0.0)


def test_calibrated_instrument_rotated_row_is_reachable_and_struck_accurately():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    hw = {'xylophone': {'first': [0.20, 0.08, 0.04], 'last': [0.28, -0.08, 0.04],
                        'keys': 15, 'mallet_length': 0.06}}
    inst = xl.Instrument.from_hardware(hw)
    assert inst.overtravel == 0.0 and inst.mallet == 0.06 and abs(inst.yaw) > 0.1
    perf = xl.Performer(URDF, inst)
    notes, _ = xl.fit_to_range(xl.builtin_song('twinkle'))
    perf.schedule(notes, 60)
    t, n = perf.events[5]
    assert perf.arm.fk(perf.q_at(t))[:3, 3] == pytest.approx(inst.pos(n), abs=2e-3)


def test_instrument_rejects_wrong_key_count_and_missing_calibration():
    with pytest.raises(ValueError):
        xl.Instrument.from_hardware({'xylophone': {'first': [0, 0, 0], 'last': [0, 1, 0],
                                                   'keys': 25}})
    with pytest.raises(RuntimeError):
        xl.Instrument.from_hardware({})


def test_mallet_head_tolerance():
    assert xl.strike_tolerance(0.025, 0.026) == pytest.approx(0.0005)
    assert xl.head_warning(0.025, 0.026) and 'neighbouring key' in xl.head_warning()
    assert xl.head_warning(0.012, 0.026) is None
    assert xl.head_warning(0.030, 0.026)  # wider than the key: tolerance clamps at zero


def test_air_offset_keeps_the_mallet_above_the_keys(perf):
    inst = xl.Instrument()
    high = xl.Performer(URDF, inst.raised(0.03))
    notes, _ = xl.fit_to_range(xl.builtin_song('twinkle'))
    high.schedule(notes, 60)
    t, n = high.events[2]
    tip = high.arm.fk(high.q_at(t))[:3, 3]
    assert tip[2] == pytest.approx(inst.pos(n)[2] + 0.03 - inst.overtravel, abs=2e-3)


def test_slow_speed_limit_does_not_stretch_the_song_absurdly(perf):
    """The opening and closing moves must adapt to the limit, not force a huge slowdown."""
    notes, _ = xl.fit_to_range(xl.builtin_song('twinkle'))
    scale, warns = perf.schedule(notes, 40, max_joint_vel=0.5)
    assert scale < 2 and not any('exceed' in w for w in warns)
    # every travel segment, including the first and last, respects the cap
    keys = perf.keys
    for (t0, q0, *_), (t1, q1, travel, _) in zip(keys, keys[1:]):
        if travel:
            assert np.max(np.abs(q1 - q0)) / (t1 - t0) <= 0.5 + 1e-9


def test_scale_song_visits_every_key():
    notes, warns = xl.fit_to_range(xl.builtin_song('scale'))
    assert set(n for _, n, _ in notes) == set(xl.BARS) and not warns


def test_calibration_with_measured_middle_key_follows_it():
    first, mid, last = [0.26, 0.19, 0.045], [0.265, 0.03, 0.045], [0.25, -0.13, 0.045]
    inst = xl.Instrument.from_hardware({'xylophone': {
        'first': first, 'last': last, 'keys': 15,
        'touched': {1: first, 8: mid, 15: last}}})
    assert inst.pos(xl.BARS[7]) == pytest.approx(mid)
    straight = xl.Instrument(first, last).pos(xl.BARS[7])
    assert abs(straight[0] - mid[0]) > 0.005  # a two-point straight line would have missed it
    assert inst.raised(0.02).pos(xl.BARS[7])[2] == pytest.approx(0.065)


def test_calibrated_row_fit_smooths_a_misplaced_touch():
    true = xl.Instrument([0.25, 0.2, 0.045], [0.26, -0.2, 0.045])
    touched = {k + 1: true.points[k].copy() for k in range(15)}
    touched[8][1] += 0.011
    cfg = {'first': touched[1].tolist(), 'last': touched[15].tolist(), 'keys': 15,
           'touched': touched}
    raw = xl.Instrument.from_hardware({'xylophone': dict(cfg, row_fit='raw')})
    line = xl.Instrument.from_hardware({'xylophone': dict(cfg, row_fit='line')})
    bar = xl.BARS[7]
    assert np.linalg.norm(raw.pos(bar) - true.pos(bar)) > 0.010
    assert np.linalg.norm(line.pos(bar) - true.pos(bar)) < 0.004


def test_a_holder_that_offsets_the_mallet_sideways_still_plans_accurately(perf):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    hw = {'xylophone': {'first': [0.24, 0.2, 0.045], 'last': [0.25, -0.2, 0.045], 'keys': 15,
                        'tool_offset': [0.03, 0.0, 0.09]}}
    inst = xl.Instrument.from_hardware(hw)
    assert inst.tool.tolist() == [0.03, 0.0, 0.09] and inst.mallet == pytest.approx(0.09)
    offset = xl.Performer(URDF, inst)
    notes, _ = xl.fit_to_range(xl.builtin_song('scale'))
    offset.schedule(notes, 30, max_joint_vel=0.5)
    t, n = offset.events[4]
    assert offset.arm.fk(offset.q_at(t))[:3, 3] == pytest.approx(inst.pos(n), abs=2e-3)
    # the old scalar setting still means "straight along the wrist axis"
    old = xl.Instrument.from_hardware({'xylophone': dict(hw['xylophone'], tool_offset=None,
                                                         mallet_length=0.05)})
    assert old.tool.tolist() == [0, 0, 0.05]


def test_slower_strike_dips_are_honoured_and_never_overlap(perf):
    notes, _ = xl.fit_to_range(xl.builtin_song('scale'))
    perf.schedule(notes, 20, t_down=0.4, t_up=0.5)
    keys = perf.keys
    strikes = [(i, k) for i, k in enumerate(keys) if k[0] in {t for t, _ in perf.events}]
    i, (t, *_) = strikes[3]
    assert t - keys[i - 1][0] == pytest.approx(0.4) and keys[i + 1][0] - t == pytest.approx(0.5)
    assert all(b[0] > a[0] for a, b in zip(keys, keys[1:]))   # time always moves forward
    with_fast, _ = perf.schedule(notes, 120, t_down=0.4, t_up=0.5)
    assert with_fast > 1                                      # a fast tempo gets stretched


@pytest.mark.parametrize('hover', [0.010, 0.015, 0.025])
def test_hover_height_sets_the_drop_distance(hover):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    p = xl.Performer(URDF, hover=hover)
    n = xl.BARS[6]
    drop = p.arm.fk(p.hover[n])[2, 3] - p.arm.fk(p.strike[n])[2, 3]
    assert drop == pytest.approx(hover + p.inst.overtravel, abs=1.5e-3)


@pytest.mark.parametrize('name', ['sweep_up', 'sweep_down', 'sweep_both'])
def test_sweeps_cover_every_key(name):
    notes = xl.builtin_song(name)
    assert set(n for _, n, _ in notes) == set(xl.BARS)
    pitches = [n for _, n, _ in notes]
    if name == 'sweep_up':
        assert pitches == xl.BARS
    if name == 'sweep_down':
        assert pitches == xl.BARS[::-1]
    if name == 'sweep_both':
        assert pitches[0] == pitches[-1] == xl.BARS[0] and max(pitches) == xl.BARS[-1]


def test_bow_keeps_j6_and_clears_keys(perf):
    perf.schedule(xl.builtin_song('sweep_both'), 90, glide=True)
    qs = [k[1] for k in perf.keys]
    assert all(q[5] == perf.home[5] for q in qs[-6:])
    assert np.allclose(perf.keys[-1][1], perf.stand)
    for t in np.linspace(perf.times[-8], perf.times[-1], 300):
        tip = perf.arm.fk(perf.q_at(t))[:3, 3]
        assert tip[2] > 0.15, (t, tip)  # well clear of the keys all the way through


def test_glide_drags_across_keys_without_lifting(perf):
    notes = xl.builtin_song('sweep_up')
    perf.schedule(notes, 90, glide=True)
    ts = [t for t, _ in perf.events]
    z = [perf.arm.fk(perf.q_at(t))[2, 3] for t in np.linspace(ts[0], ts[-1], 300)]
    assert max(z) - min(z) < 0.006            # stays on the keys, no dips between them
    # moving at a steady pace through the middle keys (no stop at each one)
    mid = (ts[6] + ts[7]) / 2
    q = [perf.q_at(mid + d) for d in (-0.01, 0.0, 0.01)]
    assert np.linalg.norm(q[2] - q[1]) == pytest.approx(np.linalg.norm(q[1] - q[0]), rel=0.2)
    assert [n for _, n in perf.events] == xl.BARS


def _tip_heights(perf, t0, t1, steps=60):
    return [perf.arm.fk(perf.q_at(t))[2, 3] for t in np.linspace(t0, t1, steps)]


def test_settle_holds_still_at_hover_before_and_after_every_strike(perf):
    notes, _ = xl.fit_to_range(xl.builtin_song('scale'))
    perf.schedule(notes, 30, max_joint_vel=0.5, settle=0.2)
    t, n = perf.events[5]
    hover_z = perf.arm.fk(perf.hover[n])[2, 3]
    for dt in (-0.05 - perf.t_down - 0.15, perf.t_up + 0.05 + 0.1):   # inside the settle windows
        assert perf.arm.fk(perf.q_at(t + dt))[2, 3] == pytest.approx(hover_z, abs=1e-3)
    bare = perf.schedule(notes, 30, max_joint_vel=0.5)[0]
    assert perf.schedule(notes, 30, max_joint_vel=0.5, settle=0.2)[0] >= bare


def test_arc_lifts_long_moves_but_leaves_short_ones_level(perf):
    far = [(0.0, xl.BARS[0], 1.0), (8.0, xl.BARS[14], 1.0), (16.0, xl.BARS[13], 1.0)]
    perf.schedule(far, 60, max_joint_vel=0.5, t_down=0.2, t_up=0.25, travel_lift=0.02)
    (t_a, _), (t_b, n_b) = perf.events[0], perf.events[1]
    hover_z = perf.arm.fk(perf.hover[n_b])[2, 3]
    peak = max(_tip_heights(perf, t_a + perf.t_up, t_b - perf.t_down))
    assert peak > hover_z + 0.012 and peak < hover_z + 0.03       # clearly lifted, not wild
    near = perf.events[1], perf.events[2]
    flat = _tip_heights(perf, near[0][0] + perf.t_up, near[1][0] - perf.t_down)
    assert max(flat) - min(flat) < 0.002                           # neighbouring keys: level


def test_peak_speed_not_just_average_stays_within_the_limit(perf):
    """Travel between keys must respect the cap at its fastest moment, not just on average."""
    notes, _ = xl.fit_to_range(xl.builtin_song('twinkle'))
    perf.schedule(notes, 60, max_joint_vel=0.5)
    dt = 0.02
    ts = np.arange(0, perf.duration, dt)
    qs = np.array([perf.q_at(t) for t in ts])
    in_strike = [any(e[0] - perf.t_down - dt <= t <= e[0] + perf.t_up for e in perf.events)
                 for t in ts[:-1]]          # dips are exempt: they have to be quick
    speeds = [np.max(np.abs(b - a)) / dt for a, b, skip in zip(qs, qs[1:], in_strike)
              if not skip]
    assert max(speeds) <= 0.5 * 1.02


SIDEWAYS = (0.09, 0.0, 0.03)  # a mallet sticking out 9 cm sideways from the J6 axis


@pytest.fixture(scope='module')
def hammer():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    half = 7 * xl.PITCH  # a row 16 cm out: the hammer posture reaches most keys that close in
    inst = xl.Instrument([0.16, half, 0.045], [0.16, -half, 0.045], tool=SIDEWAYS)
    return xl.Performer(URDF, inst, hover=0.015, style='hammer')


def test_hammer_turns_only_j6_between_hover_and_strike(hammer):
    assert len(hammer.playable) >= 11
    for n in hammer.playable:
        qh, qs = hammer.hover[n], hammer.strike[n]
        assert np.allclose(np.delete(qh, 5), np.delete(qs, 5))        # J1-J5 do not move
        assert abs(qh[5] - qs[5]) == pytest.approx(np.radians(hammer.swing_deg[n]))


def test_hammer_strike_lands_on_the_key_with_the_mallet_hanging_straight_down(hammer):
    n = hammer.playable[len(hammer.playable) // 2]
    T = hammer.arm.fk(hammer.strike[n])
    assert T[:3, 3] == pytest.approx(hammer.inst.pos(n) - (0, 0, hammer.inst.overtravel),
                                     abs=2e-3)
    flange = hammer.arm_flange.fk(hammer.strike[n])
    assert abs(flange[2, 2]) < 0.05                       # J6 axis horizontal
    along_row = hammer.axis @ flange[:3, 2]
    assert abs(along_row) > 0.99                          # ... and along the row
    pivot_to_tip = T[:3, 3] - (flange[:3, 3] + SIDEWAYS[2] * flange[:3, 2])
    assert pivot_to_tip / np.linalg.norm(pivot_to_tip) == pytest.approx([0, 0, -1], abs=0.05)


def test_hammer_hover_lifts_the_tip_by_the_hover_height_along_an_arc(hammer):
    n = hammer.playable[len(hammer.playable) // 2]
    lift = hammer.arm.fk(hammer.hover[n])[2, 3] - hammer.arm.fk(hammer.strike[n])[2, 3]
    assert lift == pytest.approx(0.015, abs=1.5e-3)
    slide = np.linalg.norm(hammer.arm.fk(hammer.hover[n])[:2, 3]
                           - hammer.arm.fk(hammer.strike[n])[:2, 3])
    assert 0.03 < slide < 0.07                            # the arc, not a straight lift


def test_swing_direction_chooses_outward_or_inward_cocking():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    out = xl.Performer(URDF, xl.Instrument(tool=SIDEWAYS), style='hammer', swing_dir=1)
    inn = xl.Performer(URDF, xl.Instrument(tool=SIDEWAYS), style='hammer', swing_dir=-1)
    n = xl.BARS[7]
    r_out = np.linalg.norm(out.arm.fk(out.hover[n])[:2, 3])
    r_in = np.linalg.norm(inn.arm.fk(inn.hover[n])[:2, 3])
    assert r_out > r_in


def test_hammer_needs_a_mallet_that_sticks_out_sideways():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    with pytest.raises(ValueError):
        xl.Performer(URDF, xl.Instrument(tool=(0.0, 0.0, 0.09)), style='hammer')


def test_songs_are_fitted_to_the_playable_keys_only():
    bars = xl.BARS[1:-1]
    notes, warns = xl.fit_to_range(xl.builtin_song('scale'), bars=bars)
    assert set(n for _, n, _ in notes) <= set(bars)
    assert set(n for _, n, _ in notes) == set(bars) or warns


def test_a_hole_in_the_middle_of_the_keys_moves_the_note_to_its_neighbour():
    bars = [n for n in xl.BARS if n != xl.BARS[7]]
    notes, warns = xl.fit_to_range([(0, xl.BARS[7], 1.0)], bars=bars)
    assert notes[0][1] in (xl.BARS[6], xl.BARS[8]) and any('nearest playable' in w for w in warns)


def test_a_strike_faster_than_the_arm_can_turn_is_flagged(hammer):
    n = hammer.playable[3]
    notes = [(0.0, n, 1.0), (4.0, hammer.playable[4], 1.0)]
    _, quick = hammer.schedule(notes, 30, max_joint_vel=0.5, t_down=0.1, t_up=0.2)
    assert any('strike_down' in w for w in quick)
    _, slow = hammer.schedule(notes, 30, max_joint_vel=0.5, t_down=0.6, t_up=0.6)
    assert not any('strike_down' in w for w in slow)


def test_hammer_reach_depends_on_how_far_out_the_row_is():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    half = 7 * xl.PITCH
    near = xl.Performer(URDF, xl.Instrument([0.16, half, 0.045], [0.16, -half, 0.045],
                                            tool=SIDEWAYS), style='hammer')
    far = xl.Performer(URDF, xl.Instrument(tool=SIDEWAYS), style='hammer')   # 24 cm out
    assert len(near.playable) > len(far.playable) >= 5
    # whatever is playable is an unbroken run containing the middle key
    idx = [xl.BARS.index(n) for n in far.playable]
    assert idx == list(range(idx[0], idx[-1] + 1)) and idx[0] <= 7 <= idx[-1]


def test_sim_instrument_places_the_row_and_the_tool():
    inst = xl.sim_instrument(0.16, [0.09, 0.0, 0.03])
    assert inst.tool.tolist() == [0.09, 0.0, 0.03]
    assert inst.pos(xl.BARS[7])[0] == pytest.approx(0.16) and inst.yaw == pytest.approx(0.0)
    plain = xl.sim_instrument()
    assert plain.pos(xl.BARS[7])[0] == pytest.approx(xl.ROW_X) and plain.tool[2] == 0.05


def test_constant_speed_strikes_arrive_at_full_speed_and_need_less_time(hammer):
    n = hammer.playable[4]
    notes = [(0.0, n, 1.0), (4.0, hammer.playable[5], 1.0)]
    down = 0.4                                   # 34 deg in 0.4 s = 84 deg/s: within the arm
    hammer.schedule(notes, 30, max_joint_vel=0.5, t_down=down, t_up=0.45, linear_dips=True)
    t = hammer.events[0][0]
    qh, qs = hammer.hover[n], hammer.strike[n]
    quarter = hammer.q_at(t - down * 0.75)       # a quarter of the way down
    assert (quarter[5] - qh[5]) / (qs[5] - qh[5]) == pytest.approx(0.25, abs=0.02)
    _, fits = hammer.schedule(notes, 30, max_joint_vel=0.5, t_down=down, t_up=0.45,
                              linear_dips=True)
    assert not any('strike_down' in w for w in fits)
    _, easing = hammer.schedule(notes, 30, max_joint_vel=0.5, t_down=down, t_up=0.45)
    eased = hammer.q_at(t - down * 0.75)
    assert (eased[5] - qh[5]) / (qs[5] - qh[5]) < 0.2     # smoothstep is slower at the start
    assert any('strike_down' in w for w in easing)        # and needs 1.5x the speed overall


def test_hammer_does_not_add_arcs_meant_for_a_vertical_mallet(hammer):
    far = [(0.0, hammer.playable[0], 1.0), (8.0, hammer.playable[-1], 1.0)]
    hammer.schedule(far, 30, max_joint_vel=0.5, travel_lift=0.02)
    assert hammer.via == {}
