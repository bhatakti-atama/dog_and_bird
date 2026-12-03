from setuptools import find_packages, setup

package_name = "dog_bird_planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Dog & Bird",
    maintainer_email="dev@dogbird.local",
    description="Dog commander and Bird companion flight controller.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "dog_commander = dog_bird_planner.dog_commander:main",
            "bird_flight = dog_bird_planner.bird_flight:main",
            "mission_manager = dog_bird_planner.mission_manager:main",
        ],
    },
)
