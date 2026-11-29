"""Glockenspiel synthesiser: plays a tone for each MIDI note on `xylophone/strike`."""
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32

SR = 44100


def bell(midi, length=1.2):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(SR * length)) / SR
    w = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d)
            for r, a, d in ((1.0, 1.0, 4.0), (2.76, 0.35, 7.0), (5.4, 0.15, 12.0)))
    w[:100] *= np.linspace(0, 1, 100)  # click-free attack
    return (w / 2).astype(np.float32)


class XylophoneAudio(Node):
    def __init__(self):
        super().__init__('xylophone_audio')
        self.volume = self.declare_parameter('volume', 0.5).value
        self.voices, self.lock, self.stream = [], threading.Lock(), None
        if self.declare_parameter('enabled', True).value:
            try:
                import sounddevice as sd
                self.stream = sd.OutputStream(samplerate=SR, channels=1,
                                              callback=self._callback)
                self.stream.start()
            except Exception as e:  # no audio device / package
                self.get_logger().warn(f'audio disabled: {e}')
        self.create_subscription(Int32, 'xylophone/strike', self._on_strike, 10)

    def _on_strike(self, msg):
        with self.lock:
            self.voices.append([bell(msg.data), 0])

    def _callback(self, out, frames, time, status):
        out[:] = 0
        with self.lock:
            for v in self.voices:
                chunk = v[0][v[1]:v[1] + frames]
                out[:len(chunk), 0] += chunk * self.volume
                v[1] += frames
            self.voices = [v for v in self.voices if v[1] < len(v[0])]
        np.clip(out, -1, 1, out=out)


def main(args=None):
    rclpy.init(args=args)
    node = XylophoneAudio()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if node.stream:
        node.stream.close()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
