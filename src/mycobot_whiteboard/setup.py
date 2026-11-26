from glob import glob

from setuptools import find_packages, setup

package_name = 'mycobot_whiteboard'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.rviz')),
        ('share/' + package_name + '/diagrams', glob('diagrams/*.mmd')),
    ],
    install_requires=['setuptools'] + ['numpy', 'Hershey-Fonts', 'svgpathtools'],
    extras_require={},
    zip_safe=True,
    maintainer='christopher.webb',
    maintainer_email='christopher.webb@salesforce.com',
    description='Whiteboard demo: arm writes text and draws diagrams, patterns and SVGs',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'whiteboard_robot = mycobot_whiteboard.whiteboard_robot:main',
        ],
    },
)
