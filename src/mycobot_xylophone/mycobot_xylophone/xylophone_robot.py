"""Xylophone-playing myCobot 320 Pi simulation (RViz).

Plays a built-in song or a MIDI file on a row of bars. Each mallet contact is
published on `xylophone/strike` (MIDI note) for the audio node to sound.
"""
import colorsys
import math
import os
import time

import rclpy
from ament_index_python import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, Int32
from visualization_msgs.msg import Marker, MarkerArray

from mycobot_xylophone import xylophone_logic as xl

URDF = 'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf'
RATE = 50.0
FLASH = 0.25  # seconds a bar stays lit after a hit


def _rgba(rgb, a=1.0):
    return ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


class XylophoneRobot(Node):
    def __init__(self):
        super().__init__('xylophone_robot')
        song = self.declare_parameter('song', 'twinkle').value
        bpm = self.declare_parameter('bpm', 0.0).value  # 0 = the song's own tempo
        transpose = self.declare_parameter('transpose', 0).value
        auto_key = self.declare_parameter('auto_key', True).value
        track = self.declare_parameter('track', -1).value  # MIDI track, -1 = guess
        self.loop = self.declare_parameter('loop', True).value
        vmax = self.declare_parameter('max_joint_vel', 4.0).value
        count_in = self.declare_parameter('count_in', 1.5).value

        file_bpm = None
        if song.endswith(('.mid', '.midi')):
            notes, info = xl.read_midi(song, None if track < 0 else track)
            file_bpm = info['bpm']
            self.get_logger().info(f"MIDI: {info['part']} of {info['parts']} parts, "
                                   f'file tempo {file_bpm:.0f} bpm')
        else:
            notes = xl.builtin_song(song)
        if bpm <= 0:
            bpm = file_bpm or 90.0
        urdf = os.path.join(get_package_share_directory('mycobot_description'), URDF)
        overtravel = self.declare_parameter('overtravel', -1.0).value  # m, -1 = default
        row_x = self.declare_parameter('row_x', -1.0).value  # sim: metres out from the base
        tool_text = self.declare_parameter('tool', '').value  # sim: 'x,y,z' of the mallet tip
        if self.declare_parameter('calibrated', False).value:
            inst = xl.Instrument.from_hardware()
        else:
            inst = xl.sim_instrument(row_x, [float(v) for v in tool_text.split(',')]
                                     if tool_text else None)
        if overtravel >= 0:
            inst.overtravel = overtravel
        self.head = self.declare_parameter('mallet_head', xl.MALLET_HEAD).value
        warning = xl.head_warning(self.head)
        if warning:
            self.get_logger().warn(warning)
        self.inst = inst
        air = self.declare_parameter('air_offset', 0.0).value  # m: keep the mallet this high
        if air:
            self.get_logger().warn(f'AIR TEST: playing {air * 1000:.0f} mm above the keys')
            inst = inst.raised(air)
        hover = max(self.declare_parameter('hover', xl.HOVER_CLEAR).value, 0.005)  # m above keys
        self.lead = self.declare_parameter('lead', 0.0).value  # s: send commands this much early
        style = self.declare_parameter('strike_style', 'drop').value  # drop | hammer
        swing = self.declare_parameter('swing_dir', 1).value  # hammer: cock outward (+1) / in
        self.perf = xl.Performer(urdf, inst, hover=hover, style=style, swing_dir=swing,
                                 bow=self.declare_parameter('bow', True).value)
        playable = self.perf.playable
        warns = []
        if len(playable) < len(xl.BARS):
            missing = [xl.note_name(n) for n in xl.BARS if n not in playable]
            warns.append(f'{style} style cannot reach {", ".join(missing)}; playing '
                         f'{len(playable)} of {len(xl.BARS)} keys')
        if song in xl.GLIDES:  # sweeps are written over every key; keep the playable ones
            notes = [x for x in notes if x[1] in playable]
        else:
            # an explicit transpose means the user is choosing the key themselves
            notes, fit_warns = xl.fit_to_range(notes, transpose, auto_key and not transpose,
                                               bars=playable)
            warns += fit_warns
        if style == 'hammer' and self.perf.swing_deg:
            warns.append('hammer swing: J6 turns {:.0f} deg to lift the mallet {:.0f} mm'.format(
                max(self.perf.swing_deg.values()), hover * 1000))
        down = self.declare_parameter('strike_down', xl.T_DOWN).value  # s to drop onto a key
        up = self.declare_parameter('strike_up', xl.T_UP).value        # s to lift off it
        settle = self.declare_parameter('settle', 0.0).value  # s to hold at hover around a strike
        arc = self.declare_parameter('travel_lift', 0.0).value  # m of extra lift on long moves
        _, more = self.perf.schedule(notes, bpm, vmax, count_in=count_in, t_down=down, t_up=up,
                                     glide=song in xl.GLIDES, settle=settle, travel_lift=arc,
                                     linear_dips=self.declare_parameter(
                                         'strike_profile', 'smooth').value == 'linear')
        for w in warns + more:
            self.get_logger().warn(w)
        self.song = os.path.basename(song)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'xylophone_markers', 10)
        self.strike_pub = self.create_publisher(Int32, 'xylophone/strike', 10)
        self.last_hit = {}
        self._restart()
        self.create_timer(1.0 / RATE, self._tick)
        self.get_logger().info(f'Playing {self.song} ({len(notes)} notes)')

    def _restart(self):
        self.start, self.next_ev = time.monotonic() + 1.0, 0

    def _tick(self):
        t = time.monotonic() - self.start + self.lead
        if t > self.perf.duration + 1.0:
            if self.loop:
                self._restart()
            t = 0.0 if self.loop else self.perf.duration
        q = self.perf.q_at(t)
        while self.next_ev < len(self.perf.events) and self.perf.events[self.next_ev][0] <= t:
            note = self.perf.events[self.next_ev][1]
            self.strike_pub.publish(Int32(data=note))
            self.last_hit[note] = time.monotonic()
            self.next_ev += 1
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.perf.arm.names
        msg.position = [float(v) for v in q]
        self.joint_pub.publish(msg)
        self._publish_markers(self.perf.arm.fk(q))

    def _marker(self, mid, ns, mtype, xyz, scale, rgb, a=1.0, yaw=0.0):
        m = Marker()
        m.header.frame_id, m.ns, m.id, m.type = 'base', ns, mid, mtype
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz)
        m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        m.scale.x, m.scale.y, m.scale.z = map(float, scale)
        m.color = _rgba(rgb, a)
        return m

    def _publish_markers(self, T):
        tip = T[:3, 3]
        arr, now = MarkerArray(), time.monotonic()
        inst = self.inst
        ux, uy = math.cos(inst.yaw), math.sin(inst.yaw)  # along a bar's long axis
        for i, n in enumerate(xl.BARS):
            x, y, z = inst.pos(n)
            lit = max(0.0, 1.0 - (now - self.last_hit.get(n, -9)) / FLASH)
            hue = 0.75 * i / (len(xl.BARS) - 1)
            rgb = colorsys.hsv_to_rgb(hue, 0.75 - 0.5 * lit, 0.7 + 0.3 * lit)
            L = xl.bar_length(n)
            arr.markers.append(self._marker(
                i, 'bars', Marker.CUBE, (x, y, z - 0.003),
                (L, xl.KEY_WIDTH, 0.006), rgb,
                0.3 if n not in self.perf.playable else 1.0, yaw=inst.yaw))
            t = self._marker(i, 'labels', Marker.TEXT_VIEW_FACING,
                             (x - ux * (L / 2 + 0.012), y - uy * (L / 2 + 0.012), z),
                             (0, 0, 0.008), (1, 1, 1))
            t.text = xl.note_name(n)
            arr.markers.append(t)
        # the mallet: wrist -> along the J6 axis to the holder -> out to the tip
        tool = self.perf.inst.tool
        wrist = tip - T[:3, :3] @ tool
        holder = wrist + T[:3, :3] @ (0.0, 0.0, tool[2])
        shaft = self._marker(0, 'mallet', Marker.LINE_STRIP, (0, 0, 0), (0.008, 0, 0),
                             (0.9, 0.5, 0.1))
        shaft.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                        for p in (wrist, holder, tip)]
        arr.markers.append(shaft)
        arr.markers.append(self._marker(0, 'tip', Marker.SPHERE, tip, (self.head,) * 3,
                                        (0.1, 0.9, 0.3), 0.8))
        above = (inst.first + inst.last) / 2 + (0, 0, 0.12)
        t = self._marker(0, 'status', Marker.TEXT_VIEW_FACING, above, (0, 0, 0.02), (1, 1, 1))
        t.text = f'Playing: {self.song}'
        arr.markers.append(t)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = XylophoneRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
