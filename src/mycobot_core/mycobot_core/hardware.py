"""Per-arm hardware calibration (tool lengths, board and instrument positions).

Stored as YAML at $MYCOBOT_HARDWARE or ~/.mycobot/hardware.yaml. It describes one physical
arm and its surroundings, so it lives on that machine and is not committed to git.
"""
import os
from pathlib import Path

import yaml


def default_path():
    return Path(os.environ.get('MYCOBOT_HARDWARE', '~/.mycobot/hardware.yaml')).expanduser()


def load(path=None):
    """The whole calibration dict ({} when nothing has been calibrated yet)."""
    p = Path(path) if path else default_path()
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}


def update(section, values, path=None):
    """Merge `values` into `section` and write the file. Returns the path."""
    p = Path(path) if path else default_path()
    data = load(p)
    data.setdefault(section, {}).update(values)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p
