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
PEAK = 1.5                          # a smoothstep move peaks at 1.5x its average speed
BOW_SWEEP = 0.6                     # how far the base (j1) swings across in the bow (rad)
BOW_DEPTH = 0.9                     # how far the shoulder and elbow (j2, j3) fold down (rad)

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


def sim_instrument(row_x=None, tool=None):
    """The simulated xylophone, optionally `row_x` metres out from the base and with a tool offset
    `tool` (x, y, z in the wrist frame; a mallet sticking out sideways for the hammer style)."""
    kw = {} if tool is None else {'tool': tool}
    if row_x is None or row_x <= 0:
        return Instrument(**kw)
    half = (len(BARS) - 1) / 2 * PITCH
    return Instrument((row_x, half, BAR_TOP_Z), (row_x, -half, BAR_TOP_Z), **kw)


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


def _sweep(names):
    return ' '.join(f'{note_name(n)}:0.5' for n in names)


# glissando-style runs of the mallet across every key (BARS is low -> high)
_SONGS.update({
    'sweep_up': _sweep(BARS),
    'sweep_down': _sweep(BARS[::-1]),
    'sweep_both': _sweep(BARS + BARS[-2::-1]),
})
GLIDES = ('sweep_up', 'sweep_down', 'sweep_both')  # dragged across the keys, not struck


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


def _fit(notes, bars=None):
    """Octave-shift as a block, fold strays, lower sharps. Returns (notes, folded, sharps, moved).

    `bars` are the keys that can be played (default: all); a note landing on a missing key is
    moved to the nearest playable one (`moved` counts those).
    """
    bars = BARS if bars is None else bars
    lo, hi = min(bars), max(bars)
    best = min(range(-5, 6), key=lambda k: (
        sum(not lo <= n + 12 * k <= hi for _, n, _ in notes), abs(k)))
    out, folded, sharps, moved = [], 0, 0, 0
    for b, n, d in notes:
        n += 12 * best
        while n < lo:
            n, folded = n + 12, folded + 1
        while n > hi:
            n, folded = n - 12, folded + 1
        if n % 12 not in NATURALS:
            n, sharps = n - 1, sharps + 1
        if n not in bars:
            n, moved = min(bars, key=lambda m: (abs(m - n), m)), moved + 1
        out.append((b, n, d))
    return out, folded, sharps, moved


def fit_to_range(notes, transpose=0, auto_key=False, bars=None):
    """Shift/fold notes onto the bars. Returns (notes, warnings).

    With `auto_key`, the semitone shift (-6..+5) needing the fewest sharps/flats is used;
    otherwise `transpose` semitones are applied as given. `bars` limits the keys used.
    """
    warns = []
    notes = [(b, n + transpose, d) for b, n, d in notes]
    if not notes:
        return notes, warns
    if auto_key:
        shift = min(range(-6, 6), key=lambda s: (
            lambda r: (3 * r[2] + r[1] + r[3], abs(s)))(
                _fit([(b, n + s, d) for b, n, d in notes], bars)))
        if shift:
            notes = [(b, n + shift, d) for b, n, d in notes]
            warns.append(f'auto-key: transposed {shift:+d} semitones to avoid sharps')
    out, folded, sharps, moved = _fit(notes, bars)
    if folded:
        warns.append(f'{folded} notes octave-folded into range')
    if sharps:
        warns.append(f'{sharps} sharp/flat notes lowered to naturals')
    if moved:
        warns.append(f'{moved} notes moved to the nearest playable key')
    return out, warns


# ------------------------------------------------------------- performer
def _smooth(x):
    return x * x * (3 - 2 * x)


class Performer:
    """Builds a timed joint trajectory (keyframes) that strikes a note list."""

    def __init__(self, urdf_path, instrument=None, hover=HOVER_CLEAR, bow=True,
                 style='drop', swing_dir=1):
        self.inst = instrument or Instrument()
        self.style = style  # 'drop': lower the whole arm; 'hammer': swing the mallet from J6
        self.swing_dir = 1 if swing_dir >= 0 else -1  # hammer: cock it outward (+) or inward
        self.hover_clear = float(hover)  # how far above the key tops the mallet travels (m)
        self.arm = Arm(urdf_path, tuple(self.inst.tool))
        seed = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
        self.hover, self.strike = {}, {}
        mid = len(BARS) // 2
        order = [mid] + [j for k in range(1, len(BARS)) for j in (mid - k, mid + k)
                         if 0 <= j < len(BARS)]
        self.swing_deg, self.axis = {}, None
        if style == 'hammer':
            self.hover, self.strike = self._best_hammer_run(urdf_path, mid)
            order = []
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
        self.playable = [n for n in BARS if n in self.hover]
        if BARS[mid] not in self.hover:
            raise RuntimeError('the middle key is out of reach')
        self.home = self.hover[BARS[mid]]
        # Finale: stand the arm straight up, then sweep down and across like an arm taking a
        # bow (base swings round while shoulder and elbow fold), and back up. j5 and j6 stay
        # at 0 / their playing value, so the mallet never swings in towards the arm.
        self.bow = bow
        self.stand = np.zeros(6)
        self.stand[5] = self.home[5]
        self.bow_path = []
        for f in (0.45, 1.0):  # halfway through the sweep, then the bottom of the bow
            q = self.stand.copy()
            q[0], q[1], q[2] = BOW_SWEEP * f, -BOW_DEPTH * f, -BOW_DEPTH * f * f
            self.bow_path.append(q)
        self.keys, self.events, self.times, self.via = [], [], [], {}
        self._via, self._arcs = {}, {}
        self.settle = self.travel_lift = 0.0
        self.linear_dips = False
        self.t_down, self.t_up = T_DOWN, T_UP

    def _set_axis(self, urdf_path, axis):
        """Use `axis` (horizontal, along the row) as the J6 direction; builds the two solvers."""
        self.axis = axis
        # arm_flange solves for the wrist's position; arm_axis polishes for the mallet tip
        self.arm_flange = Arm(urdf_path, (0.0, 0.0, 0.0), tool_dir=axis)
        self.arm_axis = Arm(urdf_path, tuple(self.inst.tool), tool_dir=axis)

    def _hammer_run(self, mid):
        """Poses for the middle key and the unbroken run of keys either side of it that the
        arm can reach, each solved from its neighbour so the arm stays on one posture."""
        seed = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
        first = self._hammer_pose(BARS[mid], seed, neighbour=False)
        if first is None:
            return {}, {}
        hover, strike = {BARS[mid]: first[0]}, {BARS[mid]: first[1]}
        for step in (1, -1):
            i = mid + step
            while 0 <= i < len(BARS):
                poses = self._hammer_pose(BARS[i], hover[BARS[i - step]], neighbour=True)
                if poses is None:
                    break
                hover[BARS[i]], strike[BARS[i]] = poses
                i += step
        return hover, strike

    def _best_hammer_run(self, urdf_path, mid):
        """Try the J6 axis pointing each way along the row; keep whichever reaches more keys."""
        tx, ty, _ = self.inst.tool
        if np.hypot(tx, ty) < 0.03:
            raise ValueError('hammer style needs the mallet to stick out at least 3 cm sideways '
                             'from the J6 axis (calibrate the tool offset first)')
        row = self.inst.last - self.inst.first
        row[2] = 0.0
        row /= np.linalg.norm(row)
        best = None
        for sign in (1, -1):
            self._set_axis(urdf_path, sign * row)
            self.swing_deg = {}
            hover, strike = self._hammer_run(mid)
            if best is None or len(hover) > len(best[0]):
                best = (hover, strike, sign * row, dict(self.swing_deg))
        if not best[0]:
            raise RuntimeError('the middle key cannot be reached with J6 turned sideways')
        hover, strike, axis, self.swing_deg = best
        self._set_axis(urdf_path, axis)
        return hover, strike

    def _flange_solution(self, flange, seed_q, neighbour):
        """Joints putting the wrist at `flange` with its axis along the row, on a sensible branch.

        Next to a solved key the solution must stay close to that key's pose, otherwise a
        neighbouring key could land on a different arm posture (e.g. reaching back over the
        shoulder). For the first key, the least extreme of several solutions is taken.
        """
        if neighbour:
            q, ok = self.arm_flange._solve(flange, np.array(seed_q, float), 150)
            if not ok:
                q, ok = self.arm_flange.ik(flange, seed_q, tries=60)
                ok = ok and np.max(np.abs(q[:5] - seed_q[:5])) < 1.2
            return q if ok else None
        rng = np.random.default_rng(7)
        found = []
        for _ in range(60):
            q, ok = self.arm_flange._solve(
                flange, rng.uniform(self.arm.lower, self.arm.upper) * 0.7, 150)
            if ok:
                found.append(q)
        return min(found, key=lambda q: np.max(np.abs(q[:5]))) if found else None

    def _hammer_pose(self, n, seed_q, neighbour=True):
        """(hover, strike) poses for key `n`, or None if the arm cannot get there.

        At the strike the J6 axis is horizontal along the row and the mallet hangs straight
        down from it. Hovering is the same arm pose with J6 turned back, so the tip swings up
        along an arc by `hover_clear`.
        """
        tx, ty, tz = self.inst.tool
        r = float(np.hypot(tx, ty))
        x, y, z = self.inst.pos(n)
        tip = np.array([x, y, z - self.inst.overtravel])
        pivot = tip + (0.0, 0.0, r)                    # on the J6 axis, straight above the tip
        q = self._flange_solution(pivot - tz * self.axis, seed_q, neighbour)
        if q is None:
            return None
        base = q.copy()
        base[5] = 0.0
        down = self.arm_flange.fk(base)[:3, :3].T @ np.array([0.0, 0.0, -1.0])
        th = np.arctan2(down[1], down[0]) - np.arctan2(ty, tx)
        lo, hi = self.arm.lower[5], self.arm.upper[5]
        cands = [th + 2 * np.pi * k for k in (-1, 0, 1) if lo <= th + 2 * np.pi * k <= hi]
        if not cands:
            return None
        q[5] = min(cands, key=lambda a: abs(a - seed_q[5]))
        q, ok = self.arm_axis._solve(tip, q, 60)       # polish so the tip is on the key
        if not ok or not lo <= q[5] <= hi:
            return None
        th, qs = q[5], q
        delta = float(np.arccos(max(-1.0, 1.0 - self.hover_clear / r)))
        best = None
        for sign in (1, -1):
            if not lo <= th + sign * delta <= hi:
                continue
            qh = qs.copy()
            qh[5] = th + sign * delta
            outward = np.linalg.norm(self.arm.fk(qh)[:2, 3]) - np.linalg.norm(tip[:2])
            if best is None or self.swing_dir * outward > self.swing_dir * best[1]:
                best = (qh, outward)
        if best is None:
            return None
        self.swing_deg[n] = float(np.degrees(delta))
        return best[0], qs

    def _build(self, notes, spb, count_in, scale, max_vel, glide=False):
        """Keyframes (t, q) and strike events; returns violations of joint speed."""
        start = self.stand if self.bow else self.home  # a looped song restarts from the bow
        keys = [(0.0, start, False, False)]  # 3rd: travel segment ends here, 4th: it is a glide
        # The opening and closing moves don't scale with the tempo, so give them as long as
        # the speed limit needs (otherwise slowing the song could never make them legal).
        first = self.hover[notes[0][1]] if notes else self.home
        lead = max(count_in, self.t_down + self.settle
                   + 1.1 * PEAK * np.max(np.abs(first - start)) / max_vel)
        events, prev_n = [], None
        self._via = {}  # key index -> intermediate poses of the move ending there
        for i, (beat, n, _) in enumerate(notes):
            t = lead + beat * spb * scale
            if glide:
                # drop onto the first key, drag across the rest without lifting, then lift off
                if i == 0:
                    keys.append((t - self.t_down, self.hover[n], True, False))
                keys.append((t, self.strike[n], i > 0, i > 0))
                if i == len(notes) - 1:
                    keys.append((t + self.t_up, self.hover[n], False, False))
            else:
                keys.append((t - self.t_down - self.settle, self.hover[n], True, False))
                arc = self._arc(prev_n, n) if prev_n is not None else []
                if arc:
                    self._via[len(keys) - 1] = arc
                if self.settle:  # hold still over the key before dropping
                    keys.append((t - self.t_down, self.hover[n], False, False))
                lin = self.linear_dips  # constant speed: arrives at full speed, no easing out
                keys.append((t, self.strike[n], False, lin))
                keys.append((t + self.t_up, self.hover[n], False, lin))
                if self.settle:  # and again after lifting, before moving sideways
                    keys.append((t + self.t_up + self.settle, self.hover[n], False, False))
                prev_n = n
            events.append((t, n))
        def move(q, pause=0.0, floor=0.6):
            t, last = keys[-1][0], keys[-1][1]
            dt = max(floor, 1.1 * PEAK * np.max(np.abs(q - last)) / max_vel)
            keys.append((t + dt, q, True, False))
            if pause:
                keys.append((t + dt + pause, q, False, False))

        if self.bow:
            move(self.stand, 0.4)
            for q in self.bow_path:
                move(q, 0.0, floor=0.7)
            keys.append((keys[-1][0] + 0.6, keys[-1][1], False, False))  # hold at the bottom
            for q in self.bow_path[-2::-1] + [self.stand]:
                move(q, 0.0, floor=0.7)
            keys.append((keys[-1][0] + 0.8, keys[-1][1], False, False))
        else:
            move(self.home)
        bad = []
        for i, ((t0, q0, *_), (t1, q1, travel, glide)) in enumerate(zip(keys, keys[1:])):
            if not travel:
                continue
            dt = t1 - t0
            pts = [q0, *self._via.get(i + 1, []), q1]
            steps = np.max([np.max(np.abs(b - a)) for a, b in zip(pts, pts[1:])])
            # fastest moment: a smoothstep ease peaks at PEAK x the average, a glide is constant
            need = ((1.0 if glide else PEAK) * steps * (len(pts) - 1) / dt
                    if dt > 1e-3 else np.inf)
            bad.append((t1, need))
        return keys, events, bad

    def _arc(self, a, b):
        """Pose(s) that lift the middle of a long move between keys `a` and `b` higher.

        Over short distances the mallet just travels at hover height. Over long ones it rises
        up to `travel_lift` metres more, so a late lift or a shortcut still clears the keys.
        """
        if self.style == 'hammer':  # the arc poses are for a vertical mallet, not this posture
            return []
        key = (a, b, self.travel_lift, self.hover_clear)
        if key not in self._arcs:
            pa, pb = self.inst.pos(a), self.inst.pos(b)
            dist = float(np.linalg.norm(pb - pa))
            self._arcs[key] = []
            if self.travel_lift > 0 and dist > 0.06:
                extra = min(self.travel_lift, 0.15 * dist)
                mid = (pa + pb) / 2 + (0.0, 0.0, self.hover_clear + extra)
                seed = (self.hover[a] + self.hover[b]) / 2
                q, ok = self.arm._solve(mid, seed, 80)
                if not ok:
                    q, ok = self.arm.ik(mid, seed, tries=30)
                if ok:
                    self._arcs[key] = [q]
        return self._arcs[key]

    def schedule(self, notes, bpm, max_joint_vel=4.0, auto_tempo=True, count_in=1.5,
                 t_down=T_DOWN, t_up=T_UP, glide=False, settle=0.0, travel_lift=0.0,
                 linear_dips=False):
        """Plan the performance. Returns (tempo_scale, warnings).

        `t_down` and `t_up` are how long (s) the mallet takes to drop onto a key and lift off it.
        The real arm cannot follow dips shorter than a couple of command periods.
        With `glide` the mallet touches down on the first note and is dragged across the
        rest at constant speed between keys, sounding each as it passes.
        """
        self.t_down, self.t_up = t_down, t_up
        self.settle, self.travel_lift = float(settle), float(travel_lift)
        self.linear_dips = bool(linear_dips)
        spb, scale, warns = 60.0 / bpm, 1.0, []
        while True:
            keys, events, bad = self._build(notes, spb, count_in, scale, max_joint_vel, glide)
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
        played = {e[1] for e in events}
        if played and not glide:
            dip = np.degrees(max(np.max(np.abs(self.hover[n] - self.strike[n])) for n in played))
            peak = 1.0 if self.linear_dips else PEAK     # constant speed vs an easing move
            need = dip * peak / self.t_down
            if need > 90:
                warns.append(f'each strike turns a joint {dip:.0f} deg in {self.t_down:.2f} s, '
                             f'about {need:.0f} deg/s; the arm tops out near 97, so use '
                             f'strike_down of {dip * peak / 90:.2f} s or more')
        self.keys, self.events, self.via = keys, events, dict(self._via)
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
        (t0, q0, *_), (t1, q1, _, glide) = self.keys[i], self.keys[i + 1]
        x = (t - t0) / (t1 - t0)
        u = x if glide else _smooth(x)
        pts = [q0, *self.via.get(i + 1, []), q1]  # poses on the way, e.g. the top of an arc
        pos = u * (len(pts) - 1)
        j = min(int(pos), len(pts) - 2)
        return pts[j] + (pts[j + 1] - pts[j]) * (pos - j)
