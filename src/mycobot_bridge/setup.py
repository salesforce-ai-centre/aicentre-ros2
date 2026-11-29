from glob import glob

from setuptools import find_packages, setup

package_name = 'mycobot_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools', 'numpy', 'pyyaml'],
    extras_require={'arm': ['pymycobot>=4.0.5']},
    zip_safe=True,
    maintainer='christopher.webb',
    maintainer_email='christopher.webb@salesforce.com',
    description='Safe bridge from planned joint angles to the real myCobot 320 Pi',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'real_bridge = mycobot_bridge.real_bridge:main',
            'bridge_probe = mycobot_bridge.bridge_probe:main',
            'calibrate = mycobot_bridge.calibrate:main',
        ],
    },
)
