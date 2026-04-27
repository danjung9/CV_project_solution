#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


SEARCH_SPACE = {
    "max_depth_m": [5.0, 6.0, 7.0, 8.0, 10.0],
    "num_disparities": [96, 128, 160, 192],
    "block_size": [3, 5, 7, 9],
    "uniqueness_ratio": [5, 8, 12, 15],
    "speckle_window_size": [50, 80, 120, 160],
    "speckle_range": [1, 2, 3],
}

CSV_FIELDS = [
    "trial",
    "generation",
    "status",
    "mae",
    "rmse",
    "max_error",
    "max_depth_m",
    "num_disparities",
    "block_size",
    "uniqueness_ratio",
    "speckle_window_size",
    "speckle_range",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Tune SGBM parameters with a minimal categorical CEM search.")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--samples-per-generation", type=int, default=4)
    parser.add_argument("--elites", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bag-play-rate", type=float, default=0.5)
    parser.add_argument("--save-time-threshold", default=None)
    parser.add_argument("--output-dir", default=str(Path.home() / "output"))
    parser.add_argument("--workspace", default=str(Path.home() / "ros2_ws"))
    parser.add_argument("--metrics-script", default=str(Path.home() / "compute_metrics.py"))
    parser.add_argument("--metrics-python", default="/opt/venv/bin/python")
    return parser.parse_args()


def normalize_config(config: dict[str, float | int]) -> dict[str, float | int]:
    normalized = dict(config)
    normalized["num_disparities"] = int(math.ceil(int(normalized["num_disparities"]) / 16.0) * 16)
    block_size = int(normalized["block_size"])
    if block_size % 2 == 0:
        block_size += 1
    normalized["block_size"] = max(block_size, 3)
    return normalized


def sample_from_probs(
    probabilities: dict[str, list[float]],
    rng: random.Random,
) -> dict[str, float | int]:
    config: dict[str, float | int] = {}
    for name, values in SEARCH_SPACE.items():
        config[name] = rng.choices(values, weights=probabilities[name], k=1)[0]
    return normalize_config(config)


def update_probabilities(
    probabilities: dict[str, list[float]],
    elites: list[dict[str, object]],
    smoothing: float = 0.7,
) -> dict[str, list[float]]:
    updated: dict[str, list[float]] = {}
    for name, values in SEARCH_SPACE.items():
        counts = [0.0 for _ in values]
        for elite in elites:
            config = elite["config"]
            assert isinstance(config, dict)
            elite_value = config[name]
            counts[values.index(elite_value)] += 1.0

        total = sum(counts) or 1.0
        elite_probs = [count / total for count in counts]
        old_probs = probabilities[name]
        mixed = [
            smoothing * elite_prob + (1.0 - smoothing) * old_prob
            for elite_prob, old_prob in zip(elite_probs, old_probs)
        ]
        mixed_total = sum(mixed) or 1.0
        updated[name] = [prob / mixed_total for prob in mixed]
    return updated


def run_command(
    cmd: list[str],
    cwd: Path,
    *,
    source_ros_workspace: bool = False,
) -> subprocess.CompletedProcess[str]:
    print("Running:", " ".join(cmd), flush=True)
    if source_ros_workspace:
        shell_cmd = (
            "source /opt/ros/jazzy/setup.bash && "
            "source install/local_setup.bash && "
            f"{shlex.join(cmd)}"
        )
        cmd = ["bash", "-lc", shell_cmd]

    return subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        stdout=sys.stdout,
        stderr=sys.stderr,
        check=False,
    )


def parse_metrics(metrics_path: Path) -> tuple[float, float, float]:
    text = metrics_path.read_text()
    mae_match = re.search(r"Mean Abs Error\s*:\s*([0-9.]+)", text)
    rmse_match = re.search(r"RMSE\s*:\s*([0-9.]+)", text)
    max_match = re.search(r"Max Error\s*:\s*([0-9.]+)", text)
    if not mae_match or not rmse_match or not max_match:
        raise RuntimeError(f"Could not parse metrics from {metrics_path}")
    return float(mae_match.group(1)), float(rmse_match.group(1)), float(max_match.group(1))


def append_result(csv_path: Path, row: dict[str, object]) -> None:
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def run_trial(
    args: argparse.Namespace,
    trial_id: int,
    generation: int,
    config: dict[str, float | int],
    output_dir: Path,
) -> dict[str, object]:
    mesh_path = output_dir / "mesh.stl"
    metrics_path = output_dir / "metrics.txt"
    for path in (mesh_path, metrics_path):
        if path.exists():
            path.unlink()

    launch_cmd = [
        "ros2",
        "launch",
        "tsdf_saver",
        "saver.launch.py",
        "depth_method:=sgbm",
        f"bag_play_rate:={args.bag_play_rate}",
        f"raft_max_depth_m:={config['max_depth_m']}",
        f"sgbm_num_disparities:={config['num_disparities']}",
        f"sgbm_block_size:={config['block_size']}",
        f"sgbm_uniqueness_ratio:={config['uniqueness_ratio']}",
        f"sgbm_speckle_window_size:={config['speckle_window_size']}",
        f"sgbm_speckle_range:={config['speckle_range']}",
        "raft_publish_debug_disparity:=false",
    ]
    if args.save_time_threshold is not None:
        launch_cmd.append(f"save_time_threshold:={args.save_time_threshold}")

    launch_result = run_command(launch_cmd, Path(args.workspace), source_ros_workspace=True)
    if launch_result.returncode != 0:
        return {
            "trial": trial_id,
            "generation": generation,
            "status": f"launch_failed:{launch_result.returncode}",
            "config": config,
        }

    if not mesh_path.exists():
        return {
            "trial": trial_id,
            "generation": generation,
            "status": "missing_mesh",
            "config": config,
        }

    metrics_cmd = [args.metrics_python, args.metrics_script]
    metrics_result = run_command(metrics_cmd, Path.home())
    if metrics_result.returncode != 0:
        return {
            "trial": trial_id,
            "generation": generation,
            "status": f"metrics_failed:{metrics_result.returncode}",
            "config": config,
        }

    mae, rmse, max_error = parse_metrics(metrics_path)
    return {
        "trial": trial_id,
        "generation": generation,
        "status": "ok",
        "mae": mae,
        "rmse": rmse,
        "max_error": max_error,
        "config": config,
    }


def result_to_row(result: dict[str, object]) -> dict[str, object]:
    config = result["config"]
    assert isinstance(config, dict)
    row = {
        "trial": result["trial"],
        "generation": result["generation"],
        "status": result["status"],
        "mae": result.get("mae", ""),
        "rmse": result.get("rmse", ""),
        "max_error": result.get("max_error", ""),
    }
    row.update(config)
    return row


def main() -> int:
    args = parse_args()
    if args.generations <= 0 or args.samples_per_generation <= 0 or args.elites <= 0:
        raise SystemExit("generations, samples-per-generation, and elites must be positive")
    if args.elites > args.samples_per_generation:
        raise SystemExit("elites cannot exceed samples-per-generation")

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = output_dir / "sgbm_cem_results.csv"
    best_json = output_dir / "sgbm_cem_best.json"
    best_metrics_path = output_dir / "metrics_SGBM_CEM_best.txt"

    probabilities = {
        name: [1.0 / len(values) for _ in values]
        for name, values in SEARCH_SPACE.items()
    }
    all_ok_results: list[dict[str, object]] = []
    best_result: dict[str, object] | None = None
    trial_id = 0

    for generation in range(args.generations):
        generation_results: list[dict[str, object]] = []
        print(f"\n=== Generation {generation + 1}/{args.generations} ===", flush=True)
        for _ in range(args.samples_per_generation):
            trial_id += 1
            config = sample_from_probs(probabilities, rng)
            print(f"\n--- Trial {trial_id}: {config} ---", flush=True)
            result = run_trial(args, trial_id, generation, config, output_dir)
            append_result(results_csv, result_to_row(result))

            if result["status"] == "ok":
                generation_results.append(result)
                all_ok_results.append(result)
                if best_result is None or float(result["mae"]) < float(best_result["mae"]):
                    best_result = result
                    metrics_path = output_dir / "metrics.txt"
                    if metrics_path.exists():
                        shutil.copyfile(metrics_path, best_metrics_path)
                    best_json.write_text(json.dumps(best_result, indent=2, sort_keys=True) + "\n")
                    print(f"New best MAE: {result['mae']}", flush=True)
            else:
                print(f"Trial failed: {result['status']}", flush=True)

        if generation_results:
            generation_results.sort(key=lambda item: float(item["mae"]))
            elites = generation_results[: args.elites]
            probabilities = update_probabilities(probabilities, elites)
        else:
            print("No successful trials in this generation; keeping previous sampling distribution.", flush=True)

    if best_result is None:
        print("No successful trials completed.", file=sys.stderr)
        return 1

    print("\nBest result:")
    print(json.dumps(best_result, indent=2, sort_keys=True))
    print(f"\nWrote all results to {results_csv}")
    print(f"Wrote best result to {best_json}")
    print(f"Wrote best metrics to {best_metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
