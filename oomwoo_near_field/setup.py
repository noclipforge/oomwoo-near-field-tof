import glob
from setuptools import setup

package_name = 'oomwoo_near_field'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob.glob('config/*.yaml') + glob.glob('config/*.json')),
        ('share/' + package_name + '/launch', glob.glob('launch/*.py')),
        ('share/' + package_name + '/worlds', glob.glob('worlds/*.sdf') + glob.glob('worlds/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='OOMWOO contributors',
    maintainer_email='maintainer@example.com',
    description='Near-field below-LiDAR obstacle detector (Phase 1)',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'near_field_node = oomwoo_near_field.node:main',
        ],
    },
)
