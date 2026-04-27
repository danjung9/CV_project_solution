import numpy as np
import pytest

from raft_stereo_ros.depth_utils import (
    disparity_to_depth,
    image_to_rgb_array,
    normalize_positive_left_disparity,
    sanitize_positive_disparity,
)


def test_disparity_to_depth_uses_rectified_principal_point_offset():
    disparity = np.array([[5.0, 10.0]], dtype=np.float32)
    depth = disparity_to_depth(
        disparity=disparity,
        fx=100.0,
        cx_left=50.0,
        cx_right=52.0,
        baseline_m=0.2,
        max_depth_m=10.0,
    )

    np.testing.assert_allclose(depth, np.array([[20.0 / 7.0, 20.0 / 12.0]], dtype=np.float32))


def test_disparity_to_depth_masks_invalid_and_far_values():
    disparity = np.array([[0.0, -1.0, np.nan, 1.0]], dtype=np.float32)
    depth = disparity_to_depth(
        disparity=disparity,
        fx=100.0,
        cx_left=0.0,
        cx_right=0.0,
        baseline_m=0.2,
        max_depth_m=10.0,
    )

    np.testing.assert_array_equal(depth, np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32))


def test_normalize_positive_left_disparity_matches_raft_demo_sign():
    flow = np.array([[-2.0, -4.0]], dtype=np.float32)
    disparity = normalize_positive_left_disparity(flow)

    np.testing.assert_array_equal(disparity, np.array([[2.0, 4.0]], dtype=np.float32))


def test_sanitize_positive_disparity_masks_invalid_igevpp_values():
    disparity = np.array([[2.0, 0.0, -1.0, np.nan, np.inf]], dtype=np.float32)
    sanitized = sanitize_positive_disparity(disparity)

    np.testing.assert_array_equal(sanitized, np.array([[2.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))


def test_image_to_rgb_array_converts_bgr_and_drops_alpha():
    bgr = np.array([[[1, 2, 3]]], dtype=np.uint8)
    bgra = np.array([[[1, 2, 3, 255]]], dtype=np.uint8)

    np.testing.assert_array_equal(image_to_rgb_array(bgr, "bgr8"), np.array([[[3, 2, 1]]], dtype=np.uint8))
    np.testing.assert_array_equal(image_to_rgb_array(bgra, "bgra8"), np.array([[[3, 2, 1]]], dtype=np.uint8))


def test_image_to_rgb_array_rejects_unsupported_encoding():
    with pytest.raises(ValueError):
        image_to_rgb_array(np.zeros((1, 1), dtype=np.uint8), "mono8")
