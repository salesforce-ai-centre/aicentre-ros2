from glob import glob

from setuptools import find_packages, setup

package_name = 'mycobot_chess'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.rviz')),
    ],
    install_requires=['setuptools'] + ['numpy', 'chess'],
    extras_require={},
    zip_safe=True,
    maintainer='christopher.webb',
    maintainer_email='christopher.webb@salesforce.com',
    description='Chess-playing demo: arm plays chess with pick and place',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'chess_robot = mycobot_chess.chess_robot:main',
        ],
    },
)
