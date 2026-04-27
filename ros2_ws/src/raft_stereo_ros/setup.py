from setuptools import find_packages, setup

package_name = "raft_stereo_ros"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="Hari",
    maintainer_email="hari@omniinstrument.com",
    description="RAFT-Stereo metric depth publisher for the CV project pipeline",
    license="MIT",
    tests_require=["pytest"],
    include_package_data=True,
    package_data={
        package_name: [
            "third_party/raft_stereo/core/*.py",
            "third_party/raft_stereo/core/utils/*.py",
            "third_party/raft_stereo/LICENSE*",
            "third_party/raft_stereo/ATTRIBUTION.md",
            "third_party/igev_plusplus/core/*.py",
            "third_party/igev_plusplus/core/utils/*.py",
            "third_party/igev_plusplus/LICENSE*",
            "third_party/igev_plusplus/ATTRIBUTION.md",
        ],
    },
    entry_points={
        "console_scripts": [
            "raft_stereo_node = raft_stereo_ros.raft_stereo_node:main",
            "stereo_sgbm_node = raft_stereo_ros.stereo_sgbm_node:main",
            "igevpp_node = raft_stereo_ros.igevpp_node:main",
        ],
    },
)
