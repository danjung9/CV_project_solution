#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run one IGEV++ stereo-pair feasibility check.")
    parser.add_argument("--left", required=True, help="Left rectified RGB/BGR image path")
    parser.add_argument("--right", required=True, help="Right rectified RGB/BGR image path")
    parser.add_argument(
        "--checkpoint",
        default=str(Path.home() / "models" / "igev_plusplus" / "sceneflow.pth"),
    )
    parser.add_argument("--max-disp", type=int, default=768)
    parser.add_argument("--valid-iters", type=int, default=16)
    parser.add_argument("--precision-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    return parser.parse_args()


def add_vendored_igevpp_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    igevpp_root = (
        repo_root
        / "ros2_ws"
        / "src"
        / "raft_stereo_ros"
        / "raft_stereo_ros"
        / "third_party"
        / "igev_plusplus"
    )
    if not igevpp_root.exists():
        raise RuntimeError(f"Vendored IGEV++ directory is missing: {igevpp_root}")
    sys.path.insert(0, str(igevpp_root))


def load_image(path: str):
    import cv2
    import torch

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
    return tensor[None].to("cuda"), image.shape[:2]


def build_model_args(args: argparse.Namespace, max_disp: int) -> SimpleNamespace:
    model_args = SimpleNamespace(
        mixed_precision=True,
        precision_dtype=args.precision_dtype,
        valid_iters=args.valid_iters,
        hidden_dims=[128, 128, 128],
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=max_disp,
        s_disp_range=48,
        m_disp_range=96,
        l_disp_range=192,
        s_disp_interval=1,
        m_disp_interval=2,
        l_disp_interval=4,
    )
    return model_args


def run_once(args: argparse.Namespace, max_disp: int):
    import torch
    from core.igev_stereo import IGEVStereo
    from core.utils.utils import InputPadder

    model_args = build_model_args(args, max_disp)
    model = torch.nn.DataParallel(IGEVStereo(model_args), device_ids=[0])
    model.load_state_dict(torch.load(args.checkpoint, map_location="cuda"))
    model = model.module
    model.to("cuda")
    model.eval()

    image1, original_hw = load_image(args.left)
    image2, right_hw = load_image(args.right)
    if original_hw != right_hw:
        raise RuntimeError(f"Image sizes differ: {original_hw} vs {right_hw}")

    padder = InputPadder(image1.shape, divis_by=32)
    image1, image2 = padder.pad(image1, image2)
    with torch.no_grad():
        disp = model(image1, image2, iters=args.valid_iters, test_mode=True)
    disp = padder.unpad(disp)[..., : original_hw[0], : original_hw[1]]
    disparity = disp[0, 0].detach().float().cpu().numpy()

    finite = np.isfinite(disparity)
    positive = finite & (disparity > 0.0)
    print(f"shape={disparity.shape}")
    print(f"finite_ratio={float(finite.mean()):.6f}")
    print(f"positive_ratio={float(positive.mean()):.6f}")
    if np.any(positive):
        print(f"positive_median={float(np.median(disparity[positive])):.6f}")
    if disparity.shape != original_hw:
        raise RuntimeError(f"Output shape {disparity.shape} does not match input shape {original_hw}")
    if not np.any(positive):
        raise RuntimeError("IGEV++ produced no positive finite disparities")


def main() -> int:
    args = parse_args()
    add_vendored_igevpp_to_path()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if not Path(args.checkpoint).exists():
        raise RuntimeError(f"IGEV++ checkpoint is missing: {args.checkpoint}")

    try:
        run_once(args, args.max_disp)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or args.max_disp == 384:
            raise
        print("Full-resolution IGEV++ OOM; retrying once with --max-disp 384")
        torch.cuda.empty_cache()
        run_once(args, 384)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
