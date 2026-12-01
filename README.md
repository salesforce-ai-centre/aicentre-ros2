# myCobot 320 Pi demos

ROS 2 demos for the Elephant Robotics myCobot 320 Pi. Each demo runs in simulation (RViz) first.

| Package | Demo |
|---|---|
| `mycobot_core` | Shared kinematics (FK/IK built from the URDF) |
| `mycobot_chess` | Arm plays chess with pick and place |
| `mycobot_xylophone` | Arm plays songs on a glockenspiel (sound on the Mac) |
| `mycobot_whiteboard` | Arm writes text and draws diagrams, patterns and SVGs, on a flat or upright board |
| `mycobot_motions` | Fun motions (wave, ...) |
| `mycobot_bridge` | Safe link from the demos to the real arm: bridge, speed probe, calibration |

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
The Pi runs ROS 2 **Galactic** (Ubuntu 20.04, Python 3.8) with `pymycobot` 4.0.1. Both are fine:
the code uses Python 3.8 syntax only, and the 320 Pi URDF is identical on the upstream `galactic`
and `humble` branches. Keep `pymycobot` at 4.0.1 unless something fails (the upstream node only
needs 3.6.0 or newer).

```
source /opt/ros/galactic/setup.bash
git clone <this repo> ~/ros2_ws && cd ~/ros2_ws
vcs import src < mycobot.galactic.repos        # or: git clone -b galactic <upstream url> src/mycobot_ros2
sudo apt install python3-numpy python3-yaml
pip3 install --user mido Hershey-Fonts svgpathtools         # plus `chess` for the chess demo
colcon build --packages-up-to mycobot_bridge mycobot_xylophone mycobot_whiteboard
source install/setup.bash
```
Use `ros2 run`, not the launch files, for the demos on the Pi: the launch files also start RViz.
Update with `git pull && colcon build --packages-up-to ...`.

## Running on the real arm
The demos publish `joint_states`. On the arm, remap that to `arm/command` so only
`real_bridge` moves the motors, and `joint_states` carries the arm's real pose.

```
pip install pymycobot                               # on the Pi
ros2 launch mycobot_bridge bridge.launch.py         # dry_run:=true by default: fake arm, nothing moves
```
1. **Dry run:** start a demo with the remap and watch the bridge log, e.g.
   `ros2 run mycobot_xylophone xylophone_robot --ros-args -r joint_states:=arm/command -p loop:=false`
2. **Measure the link:** `ros2 run mycobot_bridge bridge_probe` (add `--dry-run` to rehearse).
   It reports how much of a sine sweep the arm follows and how late it is.
3. **Calibrate:** `ros2 run mycobot_bridge calibrate xylophone --mallet 0.05` (or `whiteboard --pen 0.10`).
   The arm goes limp, you touch the tool tip to the marked points, and the result is saved to
   `~/.mycobot/hardware.yaml`. Label whiteboard corners (bottom-left, bottom-right, top-left) as
   seen from the pen's side. Then run the demo with `calibrated:=true` / `board:=calibrated`.
4. **Go live:** `ros2 launch mycobot_bridge bridge.launch.py dry_run:=false`, hand on the power
   switch. The bridge caps joint speed (`max_joint_vel`, default 0.5 rad/s), clamps to the
   joint limits, approaches the first pose slowly instead of jumping, holds still if commands
   stop for 0.5 s, and stops on `ros2 topic pub --once /arm/estop std_msgs/Bool "{data: true}"`.
   Plan the demo no faster than the bridge allows (e.g. `max_joint_vel:=0.5`, a low `bpm`),
   or the arm falls behind the plan.

## Tests
```
pixi run python -m pytest src/mycobot_xylophone/test src/mycobot_whiteboard/test
```
(Run after `colcon build` so the packages resolve from `install/`.)
