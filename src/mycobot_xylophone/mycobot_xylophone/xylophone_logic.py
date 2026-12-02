"""ROS-free xylophone logic: instrument layout, songs and arm motion scheduling."""
import bisect
import math
import re

import numpy as np

from mycobot_core import hardware
from mycobot_core.geometry import fit_row, interpolate_row
from mycobot_core.kinematics import Arm

LOWEST, HIGHEST = 84, 108           # MIDI range of the bars (C6..C8)
NATURALS = {0, 2, 4, 5, 7, 9, 11}   # diatonic instrument: no sharps/flats
PITCH = 0.0292                      # key centre-to-centre (m): (43.5 cm row - 2.6 cm key) / 14
KEY_WIDTH = 0.026                   # width of one key (m)
MALLET_HEAD = 0.025                 # width of the mallet head (m)
ROW_X = 0.24                        # x of the bar row in the `base` frame (m)
BAR_TOP_Z = 0.045                   # height of the bar tops (m)
HOVER_CLEAR = 0.025                 # mallet height above the bar while travelling (m)
OVERTRAVEL = 0.002                  # how far past the bar top the strike goes (m)
TOOL_OFFSET = (0.0, 0.0, 0.05)      # mallet length beyond the flange (m)
T_DOWN, T_UP = 0.08, 0.10           # strike dip durations (s)

BARS = [n for n in range(LOWEST, HIGHEST + 1) if n % 12 in NATURALS]
_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def note_name(midi):
    return f'{_NAMES[midi % 12]}{midi // 12 - 1}'


def parse_note(name):
    m = re.fullmatch(r'([A-Ga-g])([#b]?)(-?\d+)', name)
    if not m:
        raise ValueError(f'bad note name {name!r}')
    pc = _PC[m.group(1).upper()] + {'#': 1, 'b': -1, '': 0}[m.group(2)]
    return 12 * (int(m.group(3)) + 1) + pc


def bar_xy(midi):
    i = BARS.index(midi)
    return (ROW_X, ((len(BARS) - 1) / 2 - i) * PITCH)  # low notes on the left (+y)


def strike_tolerance(head=MALLET_HEAD, key=KEY_WIDTH):
    """How far (m) the mallet can be off-centre before its head overhangs the key."""
    return (key - head) / 2


def head_warning(head=MALLET_HEAD, key=KEY_WIDTH, calibration_error=0.003):
    """A warning string when the head is too wide for the keys, else None."""
    tol = strike_tolerance(head, key)
    if tol >= calibration_error:
        return None
    return (f'mallet head {head * 1000:.0f} mm on {key * 1000:.0f} mm keys leaves only '
            f'+/-{max(tol, 0) * 1000:.1f} mm before it touches a neighbouring key; hand '
            f'calibration is rarely better than +/-{calibration_error * 1000:.0f} mm. A head of '
            f'{(key - 2 * calibration_error) * 1000:.0f} mm or less is safer')


def bar_length(midi):
    """Bars taper like a real glockenspiel (m)."""
    return 0.075 - 0.045 * BARS.index(midi) / (len(BARS) - 1)


class Instrument:
    """Where the keys are, as a list of mallet-tip positions (base frame, m), lowest key first.

    By default the keys are evenly spaced on a line from `first` to `last` (the lowest and
    highest key centres). `points` gives every key position instead, e.g. interpolated from
    several measured keys. The defaults describe the simulated xylophone.
    """

    def __init__(self, first=None, last=None, mallet=TOOL_OFFSET[2], overtravel=OVERTRAVEL,
                 points=None, tool=None):
        if points is None:
            half = (len(BARS) - 1) / 2 * PITCH
            first = np.array((ROW_X, half, BAR_TOP_Z) if first is None else first, float)
            last = np.array((ROW_X, -half, BAR_TOP_Z) if last is None else last, float)
            frac = np.arange(len(BARS))[:, None] / (len(BARS) - 1)
            points = first + (last - first) * frac
        self.points = np.asarray(points, float)
        if self.points.shape != (len(BARS), 3):
            raise ValueError(f'need {len(BARS)} key positions')
        # where the striking point is, in the flange frame (m): straight along the flange axis
        # unless a holder offsets it sideways
        self.tool = np.array((0.0, 0.0, mallet) if tool is None else tool, float)
        self.overtravel = float(overtravel)

    @property
    def mallet(self):
        return float(self.tool[2])

    @property
    def first(self):
        return self.points[0]

    @property
    def last(self):
        return self.points[-1]

    @property
    def pitch(self):
        return float(np.linalg.norm(self.last - self.first)) / (len(BARS) - 1)

    @property
    def yaw(self):
        """Rotation about z that lays a bar's long axis across the row."""
        d = self.last - self.first
        return math.atan2(d[1], d[0]) + math.pi / 2

    def pos(self, midi):
        return self.points[BARS.index(midi)]

    def raised(self, dz):
        """The same instrument `dz` metres higher (for air tests)."""
        return Instrument(overtravel=self.overtravel, points=self.points + (0.0, 0.0, dz),
                          tool=self.tool)

    @classmethod
    def from_hardware(cls, hw=None):
        cfg = (hardware.load() if hw is None else hw).get('xylophone')
        if not cfg:
            raise RuntimeError('no xylophone calibration; run `ros2 run mycobot_bridge '
                               'calibrate xylophone` first')
        if cfg.get('keys', len(BARS)) != len(BARS):
            raise ValueError(f"calibrated for {cfg['keys']} keys but the songs map onto "
                             f'{len(BARS)} (two diatonic octaves, C to C)')
        tool = cfg.get('tool_offset') or (0.0, 0.0, cfg.get('mallet_length', TOOL_OFFSET[2]))
        depth = cfg.get('strike_depth', 0.0)  # touch the key surface until you decide otherwise
        measured = cfg.get('touched')
        if measured and len(measured) >= 2:
            degree = {'line': 1, 'curve': 2}.get(cfg.get('row_fit', 'raw'))
            points = (interpolate_row(measured, len(BARS)) if degree is None
                      else fit_row(measured, len(BARS), degree))
            return cls(overtravel=depth, points=points, tool=tool)
        return cls(cfg['first'], cfg['last'], overtravel=depth, tool=tool)


# ----------------------------------------------------------------- songs
def _melody(tokens):
    notes, beat = [], 0.0
    for tok in tokens.split():
        name, _, dur = tok.partition(':')
        dur = float(dur) if dur else 1.0
        if name != 'R':
            notes.append((beat, parse_note(name), dur))
        beat += dur
    return notes


_SONGS = {
    # every key once, up then down: the alignment check for calibration
    'scale': 'C5 D5 E5 F5 G5 A5 B5 C6 D6 E6 F6 G6 A6 B6 C7 '
             'B6 A6 G6 F6 E6 D6 C6 B5 A5 G5 F5 E5 D5 C5',
    'twinkle': 'C5 C5 G5 G5 A5 A5 G5:2 F5 F5 E5 E5 D5 D5 C5:2 '
               'G5 G5 F5 F5 E5 E5 D5:2 G5 G5 F5 F5 E5 E5 D5:2 '
               'C5 C5 G5 G5 A5 A5 G5:2 F5 F5 E5 E5 D5 D5 C5:2',
    'ode_to_joy': 'E5 E5 F5 G5 G5 F5 E5 D5 C5 C5 D5 E5 E5:1.5 D5:0.5 D5:2 '
                  'E5 E5 F5 G5 G5 F5 E5 D5 C5 C5 D5 E5 D5:1.5 C5:0.5 C5:2',
    'mary_lamb': 'E5 D5 C5 D5 E5 E5 E5:2 D5 D5 D5:2 E5 G5 G5:2 '
                 'E5 D5 C5 D5 E5 E5 E5 E5 D5 D5 E5 D5 C5:4',
}


def builtin_song(name):
    return _melody(_SONGS[name])


def song_names():
    return list(_SONGS)


def read_midi(path, track=None):
    """Melody from a MIDI file -> (notes, info).

    Drums (channel 10) are skipped. Each (track, channel) is a candidate part; unless
    `track` picks a MIDI track, the melody is guessed as the highest-pitched among the busy
    parts. Chords collapse to their top note. `info` has the file's tempo ('bpm'), the
    chosen part's name and the number of parts found.
    """
    import mido
    mid = mido.MidiFile(path)
    bpm, parts = None, {}
    for ti, tr in enumerate(mid.tracks):
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == 'set_tempo' and bpm is None:
                bpm = mido.tempo2bpm(msg.tempo)
            elif msg.type == 'note_on' and msg.velocity > 0 and msg.channel != 9:
                parts.setdefault((ti, msg.channel), []).append((t, msg.note))
    if track is not None and track >= 0:
        parts = {k: v for k, v in parts.items() if k[0] == track}
    if not parts:
        raise ValueError(f'no melodic notes found in {path}')
    busiest = max(len({t for t, _ in h}) for h in parts.values())
    busy = {k: h for k, h in parts.items() if len({t for t, _ in h}) >= 0.5 * busiest}
    key = max(busy, key=lambda k: np.mean([n for _, n in busy[k]]))
    tol = mid.ticks_per_beat / 16  # hits this close together count as one chord
    hits = []
    for t, n in sorted(parts[key]):
        if hits and t - hits[-1][0] < tol:
            hits[-1][1] = max(hits[-1][1], n)
        else:
            hits.append([t, n])
    t0 = hits[0][0]
    notes = [((t - t0) / mid.ticks_per_beat, n, 1.0) for t, n in hits]
    info = {'bpm': bpm or 120.0, 'part': f'track {key[0]} channel {key[1]}',
            'parts': len(parts)}
    return notes, info


def load_midi(path, track=None):
    return read_midi(path, track)[0]


def _fit(notes):
    """Octave-shift as a block, fold strays, lower sharps. Returns (notes, folded, sharps)."""
    best = min(range(-5, 6), key=lambda k: (
        sum(not LOWEST <= n + 12 * k <= HIGHEST for _, n, _ in notes), abs(k)))
    out, folded, sharps = [], 0, 0
    for b, n, d in notes:
        n += 12 * best
        while n < LOWEST:
            n, folded = n + 12, folded + 1
        while n > HIGHEST:
            n, folded = n - 12, folded + 1
        if n % 12 not in NATURALS:
            n, sharps = n - 1, sharps + 1
        out.append((b, n, d))
    return out, folded, sharps


def fit_to_range(notes, transpose=0, auto_key=False):
    """Shift/fold notes onto the bars. Returns (notes, warnings).

    With `auto_key`, the semitone shift (-6..+5) needing the fewest sharps/flats is used;
    otherwise `transpose` semitones are applied as given.
    """
    warns = []
    notes = [(b, n + transpose, d) for b, n, d in notes]
    if not notes:
        return notes, warns
    if auto_key:
        shift = min(range(-6, 6), key=lambda s: (
            lambda r: (3 * r[2] + r[1], abs(s)))(_fit([(b, n + s, d) for b, n, d in notes])))
        if shift:
            notes = [(b, n + shift, d) for b, n, d in notes]
            warns.append(f'auto-key: transposed {shift:+d} semitones to avoid sharps')
    out, folded, sharps = _fit(notes)
    if folded:
        warns.append(f'{folded} notes octave-folded into range')
    if sharps:
        warns.append(f'{sharps} sharp/flat notes lowered to naturals')
    return out, warns


# ------------------------------------------------------------- performer
def _smooth(x):
    return x * x * (3 - 2 * x)


class Performer:
    """Builds a timed joint trajectory (keyframes) that strikes a note list."""

    def __init__(self, urdf_path, instrument=None, hover=HOVER_CLEAR):
        self.inst = instrument or Instrument()
        self.hover_clear = float(hover)  # how far above the key tops the mallet travels (m)
        self.arm = Arm(urdf_path, tuple(self.inst.tool))
        seed = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
        self.hover, self.strike = {}, {}
        mid = len(BARS) // 2
        order = [mid] + [j for k in range(1, len(BARS)) for j in (mid - k, mid + k)
                         if 0 <= j < len(BARS)]
        for i in order:
            n = BARS[i]
            nb = [m for m in self.hover if abs(BARS.index(m) - i) == 1]
            s = self.hover[nb[0]] if nb else seed
            x, y, z = self.inst.pos(n)
            qh, ok1 = self.arm.ik((x, y, z + self.hover_clear), s, tries=300)
            qs, ok2 = self.arm.ik((x, y, z - self.inst.overtravel), qh, tries=300)
            if not (ok1 and ok2):
                raise RuntimeError(f'bar {note_name(n)} unreachable')
            self.hover[n], self.strike[n] = qh, qs
        self.home = self.hover[BARS[mid]]
        self.keys, self.events, self.times = [], [], []

    def _build(self, notes, spb, count_in, scale, max_vel):
        """Keyframes (t, q) and strike events; returns violations of joint speed."""
        keys = [(0.0, self.home, False)]  # third item: is a travel segment ending here
        # The opening and closing moves don't scale with the tempo, so give them as long as
        # the speed limit needs (otherwise slowing the song could never make them legal).
        first = self.hover[notes[0][1]] if notes else self.home
        lead = max(count_in, self.t_down + 1.1 * np.max(np.abs(first - self.home)) / max_vel)
        events = []
        for beat, n, _ in notes:
            t = lead + beat * spb * scale
            keys += [(t - self.t_down, self.hover[n], True), (t, self.strike[n], False),
                     (t + self.t_up, self.hover[n], False)]
            events.append((t, n))
        back = max(0.6, 1.1 * np.max(np.abs(self.home - keys[-1][1])) / max_vel)
        keys.append((keys[-1][0] + back, self.home, True))
        bad = []
        for (t0, q0, _), (t1, q1, travel) in zip(keys, keys[1:]):
            if not travel:
                continue
            dt = t1 - t0
            need = np.max(np.abs(q1 - q0)) / dt if dt > 1e-3 else np.inf
            bad.append((t1, need))
        return keys, events, bad

    def schedule(self, notes, bpm, max_joint_vel=4.0, auto_tempo=True, count_in=1.5,
                 t_down=T_DOWN, t_up=T_UP):
        """Plan the performance. Returns (tempo_scale, warnings).

        `t_down` and `t_up` are how long (s) the mallet takes to drop onto a key and lift off it.
        The real arm cannot follow dips shorter than a couple of command periods.
        """
        self.t_down, self.t_up = t_down, t_up
        spb, scale, warns = 60.0 / bpm, 1.0, []
        while True:
            keys, events, bad = self._build(notes, spb, count_in, scale, max_joint_vel)
            worst = max([need for _, need in bad if need > max_joint_vel], default=0)
            if not worst:
                break
            if not auto_tempo or scale > 20:
                late = sum(need > max_joint_vel for _, need in bad)
                warns.append(f'{late} moves exceed {max_joint_vel} rad/s')
                break
            scale *= 1.1
        if scale > 1.0:
            warns.append(f'tempo slowed x{scale:.2f} to respect joint speed limit')
        self.keys, self.events = keys, events
        self.times = [k[0] for k in keys]
        return scale, warns

    @property
    def duration(self):
        return self.times[-1] if self.times else 0.0

    def q_at(self, t):
        if t <= self.times[0]:
            return self.keys[0][1]
        if t >= self.times[-1]:
            return self.keys[-1][1]
        i = bisect.bisect_right(self.times, t) - 1
        (t0, q0, _), (t1, q1, _) = self.keys[i], self.keys[i + 1]
        return q0 + (q1 - q0) * _smooth((t - t0) / (t1 - t0))
