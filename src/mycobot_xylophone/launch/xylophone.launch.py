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
    rviz = os.path.join(get_package_share_directory('mycobot_xylophone'), 'config/xylophone.rviz')
    args = [DeclareLaunchArgument('real_arm', default_value='false',
                                  description='true on the robot: send commands to arm/command '
                                              'and start no RViz or model publisher'),
            DeclareLaunchArgument('song', default_value='twinkle',
                                  description='twinkle | ode_to_joy | mary_lamb | sweep_up | sweep_down | sweep_both | path/to.mid'),
            DeclareLaunchArgument('bpm', default_value='0.0',
                                  description="0 = the song's own tempo (90 for built-ins)"),
            DeclareLaunchArgument('transpose', default_value='0',
                                  description='semitones; non-zero turns auto_key off'),
            DeclareLaunchArgument('auto_key', default_value='true'),
            DeclareLaunchArgument('calibrated', default_value='false',
                                  description='use key positions from hardware.yaml'),
            DeclareLaunchArgument('max_joint_vel', default_value='4.0',
                                  description='rad/s limit when planning (lower for the arm)'),
            DeclareLaunchArgument('track', default_value='-1',
                                  description='MIDI track index, -1 = guess the melody'),
            DeclareLaunchArgument('bow', default_value='true',
                                  description='stand up straight and bow after the song'),
            DeclareLaunchArgument('strike_style', default_value='drop',
                                  description='drop: lower the arm | hammer: swing from J6'),
            DeclareLaunchArgument('tool', default_value='',
                                  description='mallet tip x,y,z in the wrist frame, e.g. '
                                              '0.09,0,0.03 (hammer needs it to stick out sideways)'),
            DeclareLaunchArgument('row_x', default_value='-1.0',
                                  description='metres from the base to the key row (-1: default)'),
            DeclareLaunchArgument('swing_dir', default_value='1',
                                  description='hammer: cock the mallet outward (1) or inward (-1)'),
            DeclareLaunchArgument('hover', default_value='0.025'),
            DeclareLaunchArgument('strike_down', default_value='0.08'),
            DeclareLaunchArgument('strike_up', default_value='0.10'),
            DeclareLaunchArgument('settle', default_value='0.0'),
            DeclareLaunchArgument('strike_profile', default_value='smooth',
                                  description='smooth | linear (constant speed, quickest)'),
            DeclareLaunchArgument('audio', default_value='true')]
    return LaunchDescription(args + [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             condition=IfCondition(_viewer_on()),
             parameters=[{'robot_description': _robot_description(model)}]),
        Node(package='mycobot_xylophone', executable='xylophone_robot', output='screen',
             remappings=[('joint_states', PythonExpression(
                 ["'arm/command' if '", LaunchConfiguration('real_arm'),
                  "' == 'true' else 'joint_states'"]))],
             parameters=[{'song': LaunchConfiguration('song'),
                          'bpm': ParameterValue(LaunchConfiguration('bpm'), value_type=float),
                          'transpose': ParameterValue(LaunchConfiguration('transpose'),
                                                      value_type=int),
                          'auto_key': ParameterValue(LaunchConfiguration('auto_key'),
                                                     value_type=bool),
                          'calibrated': ParameterValue(LaunchConfiguration('calibrated'),
                                                       value_type=bool),
                          'max_joint_vel': ParameterValue(LaunchConfiguration('max_joint_vel'),
                                                          value_type=float),
                          'bow': ParameterValue(LaunchConfiguration('bow'), value_type=bool),
                          'strike_style': ParameterValue(LaunchConfiguration('strike_style'),
                                                         value_type=str),
                          'tool': ParameterValue(LaunchConfiguration('tool'), value_type=str),
                          'row_x': ParameterValue(LaunchConfiguration('row_x'), value_type=float),
                          'swing_dir': ParameterValue(LaunchConfiguration('swing_dir'),
                                                      value_type=int),
                          'hover': ParameterValue(LaunchConfiguration('hover'), value_type=float),
                          'strike_down': ParameterValue(LaunchConfiguration('strike_down'),
                                                        value_type=float),
                          'strike_up': ParameterValue(LaunchConfiguration('strike_up'),
                                                      value_type=float),
                          'strike_profile': ParameterValue(LaunchConfiguration('strike_profile'),
                                                           value_type=str),
                          'settle': ParameterValue(LaunchConfiguration('settle'),
                                                   value_type=float),
                          'track': ParameterValue(LaunchConfiguration('track'),
                                                  value_type=int)}]),
        Node(package='mycobot_xylophone', executable='xylophone_audio', output='screen',
             condition=IfCondition(_viewer_on()),
             parameters=[{'enabled': ParameterValue(LaunchConfiguration('audio'),
                                                    value_type=bool)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz],
             condition=IfCondition(_viewer_on())),
    ])
