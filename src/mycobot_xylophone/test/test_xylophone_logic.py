import os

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
