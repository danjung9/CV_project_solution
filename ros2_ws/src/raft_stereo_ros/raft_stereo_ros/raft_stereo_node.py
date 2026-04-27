from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

import raft_stereo_ros
from raft_stereo_ros.depth_utils import (
    disparity_to_depth,
    image_to_rgb_array,
    normalize_positive_left_disparity,
)


def _add_vendored_raft_to_path() -> None:
    package_dir = Path(raft_stereo_ros.__file__).resolve().parent
    raft_root = package_dir / "third_party" / "raft_stereo"
    if not raft_root.exists():
        raise RuntimeError(f"Vendored RAFT-Stereo directory is missing: {raft_root}")
    sys.path.insert(0, str(raft_root))


_add_vendored_raft_to_path()


LEFT_IMAGE_TOPIC = "/zed/zedxm/left/color/rect/image"
RIGHT_IMAGE_TOPIC = "/zed/zedxm/right/color/rect/image"
LEFT_INFO_TOPIC = "/zed/zedxm/left/color/rect/image/camera_info"
RIGHT_INFO_TOPIC = "/zed/zedxm/right/color/rect/image/camera_info"
DEPTH_TOPIC = "/zed/zedxm/depth/depth_registered"
DEPTH_INFO_TOPIC = "/zed/zedxm/depth/depth_registered/camera_info"
DEPTH_CAMERA_INFO_TOPIC = "/zed/zedxm/depth/camera_info"
DEBUG_DISPARITY_TOPIC = "/zed/zedxm/disparity/debug"
LEFT_FRAME = "zed_left_camera_frame_optical"
RIGHT_FRAME = "zed_right_camera_frame_optical"


class RaftStereoNode(Node):
    def __init__(self) -> None:
        super().__init__("raft_stereo_node")

        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("mixed_precision", True)
        self.declare_parameter("valid_iters", 32)
        self.declare_parameter("max_depth_m", 10.0)
        self.declare_parameter("publish_debug_disparity", False)

        self.checkpoint_path = self.get_parameter("checkpoint_path").get_parameter_value().string_value
        self.mixed_precision = self.get_parameter("mixed_precision").get_parameter_value().bool_value
        self.valid_iters = self.get_parameter("valid_iters").get_parameter_value().integer_value
        self.max_depth_m = self.get_parameter("max_depth_m").get_parameter_value().double_value
        self.publish_debug_disparity = (
            self.get_parameter("publish_debug_disparity").get_parameter_value().bool_value
        )

        self.bridge = CvBridge()
        self.baseline_m: Optional[float] = None
        self.first_clock: Optional[Time] = None
        self.warned_waiting_for_baseline = False
        self.checked_disparity_sign = False
        self.shutdown_requested = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.baseline_timer = self.create_timer(0.5, self._try_cache_baseline)

        self.model, self.torch, self.InputPadder = self._load_model()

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

    def _load_model(self):
        if not self.checkpoint_path:
            raise RuntimeError("Parameter 'checkpoint_path' is required")
        if not os.path.exists(self.checkpoint_path):
            raise RuntimeError(f"RAFT-Stereo checkpoint is missing: {self.checkpoint_path}")

        try:
            import torch
            from core.raft_stereo import RAFTStereo
            from core.utils.utils import InputPadder
        except ImportError as exc:
            raise RuntimeError(
                "RAFT-Stereo dependencies are missing. Use scripts/start_cuda.sh "
                "so the GPU Python dependencies are installed."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("RAFT-Stereo requires CUDA, but torch.cuda.is_available() is false")

        args = SimpleNamespace(
            mixed_precision=self.mixed_precision,
            valid_iters=self.valid_iters,
            corr_implementation="alt",
            hidden_dims=[128, 128, 128],
            corr_levels=4,
            corr_radius=4,
            n_downsample=2,
            n_gru_layers=3,
            context_norm="batch",
            shared_backbone=False,
            slow_fast_gru=False,
        )

        model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
        state = torch.load(self.checkpoint_path, map_location="cuda")
        model.load_state_dict(state)
        model = model.module
        model.to("cuda")
        model.eval()

        self.get_logger().info(f"Loaded RAFT-Stereo checkpoint: {self.checkpoint_path}")
        return model, torch, InputPadder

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

        if abs(tx) > 0.0 and abs(abs(tx) - norm) <= 0.05 * norm:
            self.baseline_m = abs(tx)
        else:
            self.baseline_m = norm
            self.get_logger().warning(
                f"Using stereo baseline norm {norm:.6f} m instead of translation.x {tx:.6f} m"
            )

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
            left_rgb = self._image_to_rgb(left_image)
            right_rgb = self._image_to_rgb(right_image)
        except ValueError as exc:
            self.get_logger().warning(str(exc))
            return

        if left_rgb.shape != right_rgb.shape:
            self.get_logger().warning(
                f"Skipping stereo pair with mismatched image shapes: {left_rgb.shape} vs {right_rgb.shape}"
            )
            return

        try:
            disparity = self._infer_disparity(left_rgb, right_rgb)
        except RuntimeError as exc:
            self.get_logger().error(f"RAFT-Stereo inference failed: {exc}")
            return

        if disparity.shape != left_rgb.shape[:2]:
            self.get_logger().error(
                f"Disparity shape {disparity.shape} does not match input shape {left_rgb.shape[:2]}"
            )
            return

        self._check_disparity_sign_once(disparity)
        depth_m = self._disparity_to_depth(disparity, fx, cx_left, cx_right)

        depth_msg = self.bridge.cv2_to_imgmsg(depth_m.astype(np.float32), encoding="32FC1")
        depth_msg.header = copy.deepcopy(left_image.header)
        self.depth_pub.publish(depth_msg)

        depth_info = copy.deepcopy(left_info)
        depth_info.header = copy.deepcopy(left_image.header)
        self.info_pub.publish(depth_info)
        self.depth_camera_info_pub.publish(depth_info)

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

    def _image_to_rgb(self, msg: Image) -> np.ndarray:
        encoding = msg.encoding.lower()
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        return image_to_rgb_array(image, encoding)

    def _infer_disparity(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
        torch = self.torch

        image1 = torch.from_numpy(left_rgb).permute(2, 0, 1).float()[None].to("cuda")
        image2 = torch.from_numpy(right_rgb).permute(2, 0, 1).float()[None].to("cuda")
        original_hw = left_rgb.shape[:2]

        padder = self.InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        with torch.no_grad():
            _, flow_up = self.model(image1, image2, iters=self.valid_iters, test_mode=True)

        flow_up = padder.unpad(flow_up)
        flow_up = flow_up[..., : original_hw[0], : original_hw[1]]
        flow = flow_up[0, 0].detach().float().cpu().numpy()
        return normalize_positive_left_disparity(flow)

    def _check_disparity_sign_once(self, disparity: np.ndarray) -> None:
        if self.checked_disparity_sign:
            return
        self.checked_disparity_sign = True

        valid = np.isfinite(disparity) & (disparity != 0.0)
        if not np.any(valid):
            self.get_logger().warning("First RAFT-Stereo disparity has no finite nonzero pixels")
            return

        median = float(np.median(disparity[valid]))
        if median <= 0.0:
            self.get_logger().warning(
                f"First RAFT-Stereo positive-left disparity median is not positive: {median:.6f}"
            )

    def _disparity_to_depth(
        self,
        disparity: np.ndarray,
        fx: float,
        cx_left: float,
        cx_right: float,
    ) -> np.ndarray:
        return disparity_to_depth(
            disparity=disparity,
            fx=fx,
            cx_left=cx_left,
            cx_right=cx_right,
            baseline_m=float(self.baseline_m),
            max_depth_m=self.max_depth_m,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RaftStereoNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
