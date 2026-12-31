"""Standalone CLI demo for OpenCV detection, 3D projection, and pick-and-place planning."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import cv2

from .detector import detect_all, generate_synthetic_scene, has_aruco
from .models import WorkcellConfig, WorkcellError
from .planner import PickPlacePlanner


def find_default_workcell() -> Path:
    """Resolve workcell.yaml from installed ROS 2 share dir or source tree."""
    fallback = Path(__file__).resolve().parent.parent / 'config' / 'workcell.yaml'
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    except ImportError:
        return fallback
    try:
        share = get_package_share_directory('vision_pick_place')
        candidate = Path(share) / 'config' / 'workcell.yaml'
        if candidate.is_file():
            return candidate
    except PackageNotFoundError:
        pass
    return fallback


def run_demo(config: WorkcellConfig, out_dir: str = '') -> int:
    blocks = [
        ('red', 0.32, -0.12),
        ('green', 0.45, 0.04),
        ('blue', 0.58, -0.06),
    ]
    aruco_markers = [(7, 0.44, 0.16)] if has_aruco() else []
    img = generate_synthetic_scene(config, blocks=blocks, aruco_markers=aruco_markers)
    detections = detect_all(img, config)

    truth = {label: (x, y) for label, x, y in blocks}
    for marker_id, x, y in aruco_markers:
        truth[f'aruco_{marker_id}'] = (x, y)

    planner = PickPlacePlanner(config)
    results = []
    plans = []
    for obj in detections:
        plan = planner.plan(obj)
        plans.append(plan)
        entry = {
            'detection': obj.to_dict(),
            'drop_bin': plan.drop_bin,
            'waypoint_count': len(plan.waypoints),
            'waypoint_names': [wp.name for wp in plan.waypoints],
        }
        if obj.label in truth:
            tx, ty = truth[obj.label]
            err_mm = math.hypot(obj.pose_base.x - tx, obj.pose_base.y - ty) * 1000.0
            entry['localization_error_mm'] = round(err_mm, 2)
        results.append(entry)

    if out_dir:
        from .plotter import save_detection_overlay, save_trajectory_plot

        base = Path(out_dir) / 'docs'
        save_detection_overlay(img, detections, truth, base / 'perception_detection.png')
        save_trajectory_plot(config, detections, plans, base / 'pick_place_trajectory.png')

    print(json.dumps({
        'mode': 'synthetic_demo',
        'aruco_available': has_aruco(),
        'detected_count': len(results),
        'results': results,
    }, indent=2))
    return 0 if len(detections) >= len(blocks) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Detect tabletop objects with OpenCV and generate MoveIt 2 pick-and-place plans.'
    )
    parser.add_argument('--workcell', default='', help='Path to workcell.yaml.')
    parser.add_argument('--demo', action='store_true', help='Run synthetic tabletop demo.')
    parser.add_argument('--out-dir', default='', help='Optional directory to save demo visualization PNGs under docs/.')
    parser.add_argument('--image', default='', help='Run detection + planning on an image file.')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workcell_path = Path(args.workcell) if args.workcell else find_default_workcell()
    config = WorkcellConfig.from_yaml(workcell_path)

    if args.demo or not args.image:
        return run_demo(config, out_dir=args.out_dir)

    bgr = cv2.imread(args.image)
    if bgr is None:
        print(json.dumps({'error': f'Failed to read image: {args.image}'}), file=sys.stderr)
        return 1

    detections = detect_all(bgr, config)
    planner = PickPlacePlanner(config)
    plans = []
    for obj in detections:
        try:
            plans.append(planner.plan(obj).to_dict())
        except WorkcellError as exc:
            plans.append({'target_label': obj.label, 'error': str(exc)})

    print(json.dumps({'detected_count': len(detections), 'plans': plans}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
