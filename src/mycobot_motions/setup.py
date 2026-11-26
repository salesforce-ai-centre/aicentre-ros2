from glob import glob

from setuptools import find_packages, setup

package_name = 'mycobot_motions'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'] + ['numpy'],
    extras_require={},
    zip_safe=True,
    maintainer='christopher.webb',
    maintainer_email='christopher.webb@salesforce.com',
    description='Fun motions for the arm (wave and friends)',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'wave_arm = mycobot_motions.wave_arm:main',
        ],
    },
)
