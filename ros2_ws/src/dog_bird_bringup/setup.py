from glob import glob
import os
from setuptools import find_packages, setup

package_name = "dog_bird_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.rviz") + glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Dog & Bird",
    maintainer_email="dev@dogbird.local",
    description="Stage 1 bringup, oracle stand-ins, and ground-truth quarantine guard.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "oracle_dog_pose = dog_bird_bringup.oracle_dog_pose:main",
            "oracle_map = dog_bird_bringup.oracle_map:main",
            "gt_quarantine_guard = dog_bird_bringup.gt_quarantine_guard:main",
            "frozen_map_recorder = dog_bird_bringup.frozen_map_recorder:main",
        ],
    },
)
