import os
import shutil

from ament_index_python import get_package_share_directory
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PythonExpression


def _robot_description(model):
    """The arm model for robot_state_publisher. Uses xacro when it is installed; otherwise reads
    the file as it is (its one xacro line is an unused property), so a robot without xacro
    still works."""
    if shutil.which('xacro'):
        return ParameterValue(Command(['xacro ', model]), value_type=str)
    with open(model) as f:
        return f.read()


def _viewer_on():
    """RViz, the model publisher and the audio are for the Mac; a real arm run has none."""
    return PythonExpression(["'", LaunchConfiguration('real_arm'), "' != 'true'"])


def generate_launch_description():
    model = os.path.join(get_package_share_directory('mycobot_description'),
                         'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf')
    share = get_package_share_directory('mycobot_whiteboard')
    rviz = os.path.join(share, 'config/whiteboard.rviz')
    args = [DeclareLaunchArgument('real_arm', default_value='false',
                                  description='true on the robot: send commands to arm/command '
                                              'and start no RViz or model publisher'),
            DeclareLaunchArgument('board', default_value='flat',
                                  description='flat | upright | calibrated'),
            DeclareLaunchArgument('text', default_value=''),
            DeclareLaunchArgument('diagram', default_value='',
                                  description='Mermaid-style text (; = newline) or .mmd file'),
            DeclareLaunchArgument('pattern', default_value='',
                                  description='spirograph | spiral | lissajous | star | maze'),
            DeclareLaunchArgument('svg', default_value=''),
            DeclareLaunchArgument('loop', default_value='false')]
    str_args = {k: ParameterValue(LaunchConfiguration(k), value_type=str)
                for k in ('board', 'text', 'diagram', 'pattern', 'svg')}
    return LaunchDescription(args + [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             condition=IfCondition(_viewer_on()),
             parameters=[{'robot_description': _robot_description(model)}]),
        Node(package='mycobot_whiteboard', executable='whiteboard_robot', output='screen',
             remappings=[('joint_states', PythonExpression(
                 ["'arm/command' if '", LaunchConfiguration('real_arm'),
                  "' == 'true' else 'joint_states'"]))],
             parameters=[{**str_args, 'loop': ParameterValue(LaunchConfiguration('loop'),
                                                             value_type=bool)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz],
             condition=IfCondition(_viewer_on())),
    ])
