from __future__ import annotations

import numpy as np


def image_to_rgb_array(image: np.ndarray, encoding: str) -> np.ndarray:
    normalized_encoding = encoding.lower()
    if normalized_encoding not in {"rgb8", "bgr8", "rgba8", "bgra8"}:
        raise ValueError(f"Unsupported image encoding for RAFT-Stereo: {encoding}")
    if image.dtype != np.uint8:
        raise ValueError(f"Unsupported image dtype for RAFT-Stereo: {image.dtype}")

    if normalized_encoding == "rgb8":
        rgb = image
    elif normalized_encoding == "bgr8":
        rgb = image[..., ::-1]
    elif normalized_encoding == "rgba8":
        rgb = image[..., :3]
    else:
        rgb = image[..., :3][..., ::-1]

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected a 3-channel color image, got shape {rgb.shape}")
    return np.ascontiguousarray(rgb)


def normalize_positive_left_disparity(flow: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(-flow, dtype=np.float32)


def sanitize_positive_disparity(disparity: np.ndarray) -> np.ndarray:
    sanitized = np.ascontiguousarray(disparity, dtype=np.float32)
    invalid = ~np.isfinite(sanitized) | (sanitized <= 0.0)
    sanitized[invalid] = 0.0
    return sanitized


def disparity_to_depth(
    disparity: np.ndarray,
    fx: float,
    cx_left: float,
    cx_right: float,
    baseline_m: float,
    max_depth_m: float,
) -> np.ndarray:
    denominator = disparity + (cx_right - cx_left)
    depth = np.zeros(disparity.shape, dtype=np.float32)
    valid = np.isfinite(denominator) & (denominator > 0.0)
    depth[valid] = (fx * baseline_m) / denominator[valid]
    invalid_depth = ~np.isfinite(depth) | (depth <= 0.0) | (depth > max_depth_m)
    depth[invalid_depth] = 0.0
    return depth
