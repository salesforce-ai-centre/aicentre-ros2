# myCobot 320 Pi demos

ROS 2 demos for the Elephant Robotics myCobot 320 Pi. Each demo runs in simulation (RViz) first.

| Package | Demo |
|---|---|
| `mycobot_core` | Shared kinematics (FK/IK built from the URDF) |
| `mycobot_chess` | Arm plays chess with pick and place |
| `mycobot_xylophone` | Arm plays songs on a glockenspiel (sound on the Mac) |
| `mycobot_whiteboard` | Arm writes text and draws diagrams, patterns and SVGs, on a flat or upright board |
| `mycobot_motions` | Fun motions (wave, ...) |

The URDF and arm packages come from Elephant Robotics (`mycobot_ros2`), which is not
committed here. `mycobot.repos` pins the commit that these demos were built against.

## Mac (simulation, RViz)
Uses [pixi](https://pixi.sh) with RoboStack Humble.

```
pixi install
pixi run vcs import src < mycobot.repos     # first time only
pixi run colcon build
pixi run ros2 launch mycobot_whiteboard whiteboard.launch.py board:=flat text:="HELLO"
pixi run ros2 launch mycobot_xylophone xylophone.launch.py song:=twinkle
pixi run ros2 launch mycobot_chess chess.launch.py
```

Note: on newer setuptools the upstream `mycobot_320/mycobot_320/setup.cfg` needs underscores
(`script_dir`, `install_scripts`) instead of dashes. This was patched locally on the Mac, and
the patch is not part of this repo.

## Pi (the robot)
ROS 2 is already installed on the Pi.

```
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws
git clone <this repo> .
vcs import src < mycobot.repos
pip install numpy Hershey-Fonts svgpathtools      # plus `chess` for the chess demo
rosdep install --from-paths src --ignore-src -y
colcon build --packages-select mycobot_core mycobot_whiteboard mycobot_xylophone
```

Update with `git pull && colcon build`. Build only the demos you want.

## Tests
```
pixi run python -m pytest src/mycobot_xylophone/test src/mycobot_whiteboard/test
```
(Run after `colcon build` so the packages resolve from `install/`.)
