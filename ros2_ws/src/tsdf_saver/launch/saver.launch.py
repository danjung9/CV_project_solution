"""
=====================================================================
 * MIT License
 * 
 * Copyright (c) 2025 Omni Instrument Inc.
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 * ===================================================================== 
"""

import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    RegisterEventHandler,
    TimerAction,
    Shutdown
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration, PythonExpression

from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    home = os.path.expanduser("~")
    default_config_path = os.path.join(home, "ros2_ws", "src", "tsdf_saver", "config", "custom.yaml")
    default_bag_path = os.path.join(home, "dataset", "VIO_stripped")
    default_raft_checkpoint_path = os.path.join(home, "models", "raftstereo-eth3d.pth")
    default_igevpp_checkpoint_path = os.path.join(home, "models", "igev_plusplus", "sceneflow.pth")
    qos_yaml = os.path.join(home, "dataset", "qos_override.yaml")


    bag_path = LaunchConfiguration("bag")
    save_threshold = LaunchConfiguration("save_time_threshold")
    config_file_path = LaunchConfiguration("dbtsdf_config")
    raft_checkpoint_path = LaunchConfiguration("raft_checkpoint_path")
    raft_mixed_precision = LaunchConfiguration("raft_mixed_precision")
    raft_valid_iters = LaunchConfiguration("raft_valid_iters")
    raft_max_depth_m = LaunchConfiguration("raft_max_depth_m")
    raft_publish_debug_disparity = LaunchConfiguration("raft_publish_debug_disparity")
    bag_play_rate = LaunchConfiguration("bag_play_rate")
    depth_method = LaunchConfiguration("depth_method")
    sgbm_min_disparity = LaunchConfiguration("sgbm_min_disparity")
    sgbm_num_disparities = LaunchConfiguration("sgbm_num_disparities")
    sgbm_block_size = LaunchConfiguration("sgbm_block_size")
    sgbm_uniqueness_ratio = LaunchConfiguration("sgbm_uniqueness_ratio")
    sgbm_speckle_window_size = LaunchConfiguration("sgbm_speckle_window_size")
    sgbm_speckle_range = LaunchConfiguration("sgbm_speckle_range")
    igevpp_checkpoint_path = LaunchConfiguration("igevpp_checkpoint_path")
    igevpp_mixed_precision = LaunchConfiguration("igevpp_mixed_precision")
    igevpp_precision_dtype = LaunchConfiguration("igevpp_precision_dtype")
    igevpp_valid_iters = LaunchConfiguration("igevpp_valid_iters")
    igevpp_max_depth_m = LaunchConfiguration("igevpp_max_depth_m")
    igevpp_max_disp = LaunchConfiguration("igevpp_max_disp")
    igevpp_publish_debug_disparity = LaunchConfiguration("igevpp_publish_debug_disparity")

    # ==============================================================
    #  Stereo Depth
    # ==============================================================

    raft_node = Node(
        package="raft_stereo_ros",
        executable="raft_stereo_node",
        name="raft_stereo_node",
        output="screen",
        condition=IfCondition(PythonExpression(["'", depth_method, "' == 'raft'"])),
        parameters=[{
            "use_sim_time": True,
            "checkpoint_path": raft_checkpoint_path,
            "mixed_precision": ParameterValue(raft_mixed_precision, value_type=bool),
            "valid_iters": ParameterValue(raft_valid_iters, value_type=int),
            "max_depth_m": ParameterValue(raft_max_depth_m, value_type=float),
            "publish_debug_disparity": ParameterValue(raft_publish_debug_disparity, value_type=bool),
        }],
    )

    sgbm_node = Node(
        package="raft_stereo_ros",
        executable="stereo_sgbm_node",
        name="stereo_sgbm_node",
        output="screen",
        condition=IfCondition(PythonExpression(["'", depth_method, "' == 'sgbm'"])),
        parameters=[{
            "use_sim_time": True,
            "max_depth_m": ParameterValue(raft_max_depth_m, value_type=float),
            "publish_debug_disparity": ParameterValue(raft_publish_debug_disparity, value_type=bool),
            "min_disparity": ParameterValue(sgbm_min_disparity, value_type=int),
            "num_disparities": ParameterValue(sgbm_num_disparities, value_type=int),
            "block_size": ParameterValue(sgbm_block_size, value_type=int),
            "uniqueness_ratio": ParameterValue(sgbm_uniqueness_ratio, value_type=int),
            "speckle_window_size": ParameterValue(sgbm_speckle_window_size, value_type=int),
            "speckle_range": ParameterValue(sgbm_speckle_range, value_type=int),
        }],
    )

    igevpp_node = Node(
        package="raft_stereo_ros",
        executable="igevpp_node",
        name="igevpp_node",
        output="screen",
        condition=IfCondition(PythonExpression(["'", depth_method, "' == 'igevpp'"])),
        parameters=[{
            "use_sim_time": True,
            "checkpoint_path": igevpp_checkpoint_path,
            "mixed_precision": ParameterValue(igevpp_mixed_precision, value_type=bool),
            "precision_dtype": igevpp_precision_dtype,
            "valid_iters": ParameterValue(igevpp_valid_iters, value_type=int),
            "max_depth_m": ParameterValue(igevpp_max_depth_m, value_type=float),
            "max_disp": ParameterValue(igevpp_max_disp, value_type=int),
            "publish_debug_disparity": ParameterValue(igevpp_publish_debug_disparity, value_type=bool),
        }],
    )

    # ==============================================================
    #  PointCloud Node (XYZ)
    # ==============================================================

    pointcloud_component = ComposableNode(
        package="depth_image_proc",
        plugin="depth_image_proc::PointCloudXyzNode",
        name="depth_image_pointcloud",
        parameters=[
            {"use_sim_time": True},
            {"queue_size": 20}
        ],
        remappings=[
            ("/zed/zedxm/depth/camera_info", "/zed/zedxm/depth/depth_registered/camera_info"),
            ("camera_info", "/zed/zedxm/depth/depth_registered/camera_info"),
            ("image_rect", "/zed/zedxm/depth/depth_registered"),
            ("points", "/stereo/points")
        ],
        extra_arguments=[{'use_intra_process_comms': True}]
    )

    # ==============================================================
    #  TSDF Saver Component
    # ==============================================================

    tsdf_saver_component = ComposableNode(
        package="tsdf_saver",
        plugin="tsdf_saver::ExactTimeSaver",
        name="tsdf_saver",
        parameters=[
            {"use_sim_time": True},
            {"save_time_threshold": save_threshold}
        ],
        remappings=[
            ("cloud_in", "/stereo/points")
        ],
        extra_arguments=[{'use_intra_process_comms': True}]
    )

    # ==============================================================
    #  DB-TSDF Node (Normal ROS2 Node)
    # ==============================================================

    db_tsdf_node = Node(
        package='db_tsdf',
        executable='db_tsdf_node',
        name='db_tsdf_node',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            config_file_path
        ],
        remappings=[
            ("cloud", "/tsdf/local_cloud")
        ]
    )

    # ==============================================================
    #  Container
    # ==============================================================

    container = ComposableNodeContainer(
        name="stereo_tsdf_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        arguments=['--use_multi_threaded_executor', '--ros-args', '--log-level', 'info'],
        output="screen",
        parameters=[{"use_sim_time": True}],
        composable_node_descriptions=[
            pointcloud_component,
            tsdf_saver_component,
        ]
    )

    # ==============================================================
    #  Bag Playback Process
    # ==============================================================

    bag_proc = ExecuteProcess(
        cmd=[
            "ros2", "bag", "play",
            bag_path,
            "--clock",
            "--rate", bag_play_rate,
            "--qos-profile-overrides-path", qos_yaml,
            "--exclude-regex", "/zed/zedxm/depth/depth_registered|/zed/zedxm/depth/depth_registered/camera_info",
            "--remap", "/zed/zedxm/depth/depth_registered:=/bag/zed/zedxm/depth/depth_registered_gt",
            "--remap", "/zed/zedxm/depth/depth_registered/camera_info:=/bag/zed/zedxm/depth/depth_registered/camera_info_gt"
        ],
        output="screen"
    )

    delayed_bag_proc = TimerAction(
        period=3.0,
        actions=[bag_proc]
    )

    # ==============================================================
    #  Shutdown logic: 20 seconds after bag finishes
    # ==============================================================

    delayed_shutdown = RegisterEventHandler(
        OnProcessExit(
            target_action=bag_proc,
            on_exit=[
                TimerAction(
                    period=20.0,
                    actions=[
                        Shutdown(reason="Bag finished; shutting down after 20 seconds")
                    ]
                )
            ]
        )
    )

    # ==============================================================
    #  Launch Description
    # ==============================================================

    return LaunchDescription([

        DeclareLaunchArgument(
            "bag",
            default_value=default_bag_path,
            description="Path to rosbag directory"
        ),

        DeclareLaunchArgument(
            "save_time_threshold",
            default_value="1765058989.0",
            description="When pointcloud time exceeds this value, TSDF saver triggers"
        ),

        DeclareLaunchArgument(
            "dbtsdf_config",
            default_value=default_config_path,
            description="Path to DB-TSDF config directory"
        ),

        DeclareLaunchArgument(
            "raft_checkpoint_path",
            default_value=default_raft_checkpoint_path,
            description="Path to RAFT-Stereo checkpoint"
        ),

        DeclareLaunchArgument(
            "raft_mixed_precision",
            default_value="true",
            description="Use mixed precision during RAFT-Stereo inference"
        ),

        DeclareLaunchArgument(
            "raft_valid_iters",
            default_value="32",
            description="Number of RAFT-Stereo update iterations"
        ),

        DeclareLaunchArgument(
            "raft_max_depth_m",
            default_value="10.0",
            description="Maximum valid published depth in meters"
        ),

        DeclareLaunchArgument(
            "raft_publish_debug_disparity",
            default_value="false",
            description="Publish debug disparity image"
        ),

        DeclareLaunchArgument(
            "bag_play_rate",
            default_value="0.5",
            description="Playback rate for the input bag"
        ),

        DeclareLaunchArgument(
            "depth_method",
            default_value="raft",
            description="Depth method to launch: raft, sgbm, or igevpp"
        ),

        DeclareLaunchArgument(
            "sgbm_min_disparity",
            default_value="0",
            description="Minimum SGBM disparity"
        ),

        DeclareLaunchArgument(
            "sgbm_num_disparities",
            default_value="128",
            description="SGBM disparity search range; rounded up to a multiple of 16 by the node"
        ),

        DeclareLaunchArgument(
            "sgbm_block_size",
            default_value="5",
            description="SGBM matching block size; rounded up to an odd value by the node"
        ),

        DeclareLaunchArgument(
            "sgbm_uniqueness_ratio",
            default_value="8",
            description="SGBM uniqueness ratio"
        ),

        DeclareLaunchArgument(
            "sgbm_speckle_window_size",
            default_value="80",
            description="SGBM speckle filter window size"
        ),

        DeclareLaunchArgument(
            "sgbm_speckle_range",
            default_value="2",
            description="SGBM speckle filter disparity range"
        ),

        DeclareLaunchArgument(
            "igevpp_checkpoint_path",
            default_value=default_igevpp_checkpoint_path,
            description="Path to IGEV++ checkpoint"
        ),

        DeclareLaunchArgument(
            "igevpp_mixed_precision",
            default_value="true",
            description="Use mixed precision during IGEV++ inference"
        ),

        DeclareLaunchArgument(
            "igevpp_precision_dtype",
            default_value="float16",
            description="IGEV++ autocast dtype: float16, bfloat16, or float32"
        ),

        DeclareLaunchArgument(
            "igevpp_valid_iters",
            default_value="16",
            description="Number of IGEV++ update iterations"
        ),

        DeclareLaunchArgument(
            "igevpp_max_depth_m",
            default_value="10.0",
            description="Maximum valid IGEV++ published depth in meters"
        ),

        DeclareLaunchArgument(
            "igevpp_max_disp",
            default_value="768",
            description="IGEV++ maximum disparity range"
        ),

        DeclareLaunchArgument(
            "igevpp_publish_debug_disparity",
            default_value="false",
            description="Publish IGEV++ debug disparity image"
        ),

        raft_node,
        sgbm_node,
        igevpp_node,
        container,
        db_tsdf_node,
        delayed_bag_proc,
        delayed_shutdown
    ])
