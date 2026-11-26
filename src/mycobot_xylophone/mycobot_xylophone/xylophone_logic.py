"""ROS-free xylophone logic: instrument layout, songs and arm motion scheduling."""
import bisect
import re

import numpy as np

from mycobot_core.kinematics import Arm

LOWEST, HIGHEST = 84, 108           # MIDI range of the bars (C6..C8)
NATURALS = {0, 2, 4, 5, 7, 9, 11}   # diatonic instrument: no sharps/flats
PITCH = 0.020                       # bar spacing along base Y (m)
ROW_X = 0.22                        # x of the bar row in the `base` frame (m)
BAR_TOP_Z = 0.02                    # height of the bar tops (m)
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


def bar_length(midi):
    """Bars taper like a real glockenspiel (m)."""
    return 0.075 - 0.045 * BARS.index(midi) / (len(BARS) - 1)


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


def load_midi(path, track=None):
    """Monophonic (top note of each chord) note list from a MIDI file."""
    import mido
    mid = mido.MidiFile(path)
    tracks = [mid.tracks[track]] if track is not None else mid.tracks
    hits = {}
    for tr in tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                hits[t] = max(hits.get(t, 0), msg.note)
    return [(t / mid.ticks_per_beat, n, 1.0) for t, n in sorted(hits.items())]


def fit_to_range(notes, transpose=0):
    """Shift/fold notes onto the bars. Returns (notes, warnings)."""
    warns = []
    notes = [(b, n + transpose, d) for b, n, d in notes]
    if not notes:
        return notes, warns
    best = min(range(-5, 6), key=lambda k: (
        sum(not LOWEST <= n + 12 * k <= HIGHEST for _, n, _ in notes), abs(k)))
    notes = [(b, n + 12 * best, d) for b, n, d in notes]
    out, folded, sharps = [], 0, 0
    for b, n, d in notes:
        while n < LOWEST:
            n, folded = n + 12, folded + 1
        while n > HIGHEST:
            n, folded = n - 12, folded + 1
        if n % 12 not in NATURALS:
            n, sharps = n - 1, sharps + 1
        out.append((b, n, d))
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

    def __init__(self, urdf_path):
        self.arm = Arm(urdf_path, TOOL_OFFSET)
        seed = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
        self.hover, self.strike = {}, {}
        mid = len(BARS) // 2
        order = [mid] + [j for k in range(1, len(BARS)) for j in (mid - k, mid + k)
                         if 0 <= j < len(BARS)]
        for i in order:
            n = BARS[i]
            nb = [m for m in self.hover if abs(BARS.index(m) - i) == 1]
            s = self.hover[nb[0]] if nb else seed
            x, y = bar_xy(n)
            qh, ok1 = self.arm.ik((x, y, BAR_TOP_Z + HOVER_CLEAR), s)
            qs, ok2 = self.arm.ik((x, y, BAR_TOP_Z - OVERTRAVEL), qh)
            if not (ok1 and ok2):
                raise RuntimeError(f'bar {note_name(n)} unreachable')
            self.hover[n], self.strike[n] = qh, qs
        self.home = self.hover[BARS[mid]]
        self.keys, self.events, self.times = [], [], []

    def _build(self, notes, spb, count_in, scale):
        """Keyframes (t, q) and strike events; returns violations of joint speed."""
        keys = [(0.0, self.home, False)]  # third item: is a travel segment ending here
        events = []
        for beat, n, _ in notes:
            t = count_in + beat * spb * scale
            keys += [(t - T_DOWN, self.hover[n], True), (t, self.strike[n], False),
                     (t + T_UP, self.hover[n], False)]
            events.append((t, n))
        keys.append((keys[-1][0] + 0.6, self.home, True))
        bad = []
        for (t0, q0, _), (t1, q1, travel) in zip(keys, keys[1:]):
            if not travel:
                continue
            dt = t1 - t0
            need = np.max(np.abs(q1 - q0)) / dt if dt > 1e-3 else np.inf
            bad.append((t1, need))
        return keys, events, bad

    def schedule(self, notes, bpm, max_joint_vel=4.0, auto_tempo=True, count_in=1.5):
        """Plan the performance. Returns (tempo_scale, warnings)."""
        spb, scale, warns = 60.0 / bpm, 1.0, []
        while True:
            keys, events, bad = self._build(notes, spb, count_in, scale)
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
