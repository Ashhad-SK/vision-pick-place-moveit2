from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'vision_pick_place'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.srdf')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools', 'PyYAML', 'numpy', 'matplotlib'],
    zip_safe=True,
    maintainer='Ashhad SK',
    maintainer_email='ashhadsk599@gmail.com',
    description='Vision-guided 6-DOF pick-and-place arm with OpenCV and MoveIt 2.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'vision_detector_node = vision_pick_place.perception_node:main',
            'pick_place_node = vision_pick_place.pick_place_node:main',
            'pick_place_cli = vision_pick_place.cli:main',
        ],
    },
)
