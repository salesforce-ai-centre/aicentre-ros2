import importlib.util
import os

import pytest

HERE = os.path.dirname(__file__)
LAUNCH = os.path.join(HERE, '..', 'launch', 'xylophone.launch.py')
URDF = os.path.join(HERE, '..', '..', 'mycobot_ros2', 'mycobot_description', 'urdf',
                    'mycobot_320_pi_2022', 'mycobot_320_pi_2022.urdf')


def _load():
    pytest.importorskip('launch_ros')
    spec = importlib.util.spec_from_file_location('xylophone_launch', LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_without_xacro_the_model_is_read_straight_from_the_file(monkeypatch):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    mod = _load()
    monkeypatch.setattr(mod.shutil, 'which', lambda name: None)   # a robot with no xacro
    text = mod._robot_description(URDF)
    assert isinstance(text, str) and '<robot' in text and 'name="base"' in text


def test_with_xacro_the_model_goes_through_it(monkeypatch):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    mod = _load()
    monkeypatch.setattr(mod.shutil, 'which', lambda name: '/usr/bin/xacro')
    assert not isinstance(mod._robot_description(URDF), str)


def test_the_launch_file_builds_with_and_without_the_real_arm_flag():
    mod = _load()
    assert mod.generate_launch_description() is not None
