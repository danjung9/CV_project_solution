from __future__ import annotations

import copy
import math
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from raft_stereo_ros.depth_utils import disparity_to_depth, image_to_rgb_array
from raft_stereo_ros.raft_stereo_node import (
    DEBUG_DISPARITY_TOPIC,
    DEPTH_CAMERA_INFO_TOPIC,
    DEPTH_INFO_TOPIC,
    DEPTH_TOPIC,
    LEFT_FRAME,
    LEFT_IMAGE_TOPIC,
    LEFT_INFO_TOPIC,
    RIGHT_FRAME,
    RIGHT_IMAGE_TOPIC,
    RIGHT_INFO_TOPIC,
)


class StereoSgbmNode(Node):
    def __init__(self) -> None:
        super().__init__("stereo_sgbm_node")

        self.declare_parameter("max_depth_m", 10.0)
        self.declare_parameter("publish_debug_disparity", False)
        self.declare_parameter("min_disparity", 0)
        self.declare_parameter("num_disparities", 128)
        self.declare_parameter("block_size", 5)
        self.declare_parameter("uniqueness_ratio", 8)
        self.declare_parameter("speckle_window_size", 80)
        self.declare_parameter("speckle_range", 2)

        self.max_depth_m = self.get_parameter("max_depth_m").get_parameter_value().double_value
        self.publish_debug_disparity = (
            self.get_parameter("publish_debug_disparity").get_parameter_value().bool_value
        )
        min_disparity = self.get_parameter("min_disparity").get_parameter_value().integer_value
        num_disparities = self.get_parameter("num_disparities").get_parameter_value().integer_value
        block_size = self.get_parameter("block_size").get_parameter_value().integer_value
        uniqueness_ratio = self.get_parameter("uniqueness_ratio").get_parameter_value().integer_value
        speckle_window_size = self.get_parameter("speckle_window_size").get_parameter_value().integer_value
        speckle_range = self.get_parameter("speckle_range").get_parameter_value().integer_value

        if num_disparities <= 0:
            num_disparities = 128
        num_disparities = int(math.ceil(num_disparities / 16.0) * 16)
        if block_size % 2 == 0:
            block_size += 1
        block_size = max(block_size, 3)

        self.matcher = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size * block_size,
            P2=32 * 3 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=uniqueness_ratio,
            speckleWindowSize=speckle_window_size,
            speckleRange=speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        self.bridge = CvBridge()
        self.baseline_m: Optional[float] = None
        self.first_clock: Optional[Time] = None
        self.warned_waiting_for_baseline = False
        self.shutdown_requested = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.baseline_timer = self.create_timer(0.5, self._try_cache_baseline)

        self.depth_pub = self.create_publisher(Image, DEPTH_TOPIC, qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, DEPTH_INFO_TOPIC, qos_profile_sensor_data)
        self.depth_camera_info_pub = self.create_publisher(
            CameraInfo, DEPTH_CAMERA_INFO_TOPIC, qos_profile_sensor_data
        )
        self.disparity_pub = None
        if self.publish_debug_disparity:
            self.disparity_pub = self.create_publisher(Image, DEBUG_DISPARITY_TOPIC, qos_profile_sensor_data)

        info_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.left_image_sub = Subscriber(self, Image, LEFT_IMAGE_TOPIC, qos_profile=qos_profile_sensor_data)
        self.right_image_sub = Subscriber(self, Image, RIGHT_IMAGE_TOPIC, qos_profile=qos_profile_sensor_data)
        self.left_info_sub = Subscriber(self, CameraInfo, LEFT_INFO_TOPIC, qos_profile=info_qos)
        self.right_info_sub = Subscriber(self, CameraInfo, RIGHT_INFO_TOPIC, qos_profile=info_qos)

        self.sync = ApproximateTimeSynchronizer(
            [
                self.left_image_sub,
                self.right_image_sub,
                self.left_info_sub,
                self.right_info_sub,
            ],
            queue_size=10,
            slop=0.03,
        )
        self.sync.registerCallback(self._handle_stereo)

    def _try_cache_baseline(self) -> None:
        if self.baseline_m is not None or self.shutdown_requested:
            return

        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return
        if self.first_clock is None:
            self.first_clock = now

        try:
            transform = self.tf_buffer.lookup_transform(LEFT_FRAME, RIGHT_FRAME, Time())
        except TransformException as exc:
            elapsed = (now - self.first_clock).nanoseconds / 1e9
            if elapsed > 10.0:
                self.get_logger().error(
                    f"Timed out waiting for TF {LEFT_FRAME} <- {RIGHT_FRAME}: {exc}"
                )
                self.shutdown_requested = True
                rclpy.shutdown()
            return

        t = transform.transform.translation
        tx = float(t.x)
        ty = float(t.y)
        tz = float(t.z)
        norm = math.sqrt(tx * tx + ty * ty + tz * tz)
        if not math.isfinite(norm) or norm <= 0.0:
            self.get_logger().error(f"Invalid stereo baseline from TF: {norm}")
            self.shutdown_requested = True
            rclpy.shutdown()
            return

        self.baseline_m = abs(tx) if abs(tx) > 0.0 and abs(abs(tx) - norm) <= 0.05 * norm else norm
        self.get_logger().info(f"Cached stereo baseline: {self.baseline_m:.6f} m")

    def _handle_stereo(
        self,
        left_image: Image,
        right_image: Image,
        left_info: CameraInfo,
        right_info: CameraInfo,
    ) -> None:
        if self.baseline_m is None:
            if not self.warned_waiting_for_baseline:
                self.get_logger().warning("Dropping stereo frames until stereo baseline TF is available")
                self.warned_waiting_for_baseline = True
            return

        projection = self._extract_projection(left_info, right_info)
        if projection is None:
            return
        fx, cx_left, cx_right = projection

        try:
            left_rgb = image_to_rgb_array(
                self.bridge.imgmsg_to_cv2(left_image, desired_encoding="passthrough"),
                left_image.encoding,
            )
            right_rgb = image_to_rgb_array(
                self.bridge.imgmsg_to_cv2(right_image, desired_encoding="passthrough"),
                right_image.encoding,
            )
        except ValueError as exc:
            self.get_logger().warning(str(exc))
            return

        left_gray = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
        right_gray = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)
        disparity = self.matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        disparity[disparity <= 0.0] = 0.0

        depth_m = disparity_to_depth(
            disparity=disparity,
            fx=fx,
            cx_left=cx_left,
            cx_right=cx_right,
            baseline_m=float(self.baseline_m),
            max_depth_m=self.max_depth_m,
        )

        depth_info = copy.deepcopy(left_info)
        depth_info.header = copy.deepcopy(left_image.header)
        self.info_pub.publish(depth_info)
        self.depth_camera_info_pub.publish(depth_info)

        depth_msg = self.bridge.cv2_to_imgmsg(depth_m.astype(np.float32), encoding="32FC1")
        depth_msg.header = copy.deepcopy(left_image.header)
        self.depth_pub.publish(depth_msg)

        if self.disparity_pub is not None:
            disparity_msg = self.bridge.cv2_to_imgmsg(disparity.astype(np.float32), encoding="32FC1")
            disparity_msg.header = copy.deepcopy(left_image.header)
            self.disparity_pub.publish(disparity_msg)

    def _extract_projection(self, left_info: CameraInfo, right_info: CameraInfo):
        if len(left_info.p) != 12 or len(right_info.p) != 12:
            self.get_logger().warning("Skipping frame because CameraInfo.P is invalid")
            return None

        fx = float(left_info.p[0])
        cx_left = float(left_info.p[2])
        cx_right = float(right_info.p[2])
        values = (fx, cx_left, cx_right)
        if not all(math.isfinite(v) for v in values) or fx <= 0.0:
            self.get_logger().warning(f"Skipping frame with invalid projection values: {values}")
            return None
        return values


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StereoSgbmNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
