import math
from pathlib import Path

from vision_pick_place.detector import (
    detect_aruco_markers,
    detect_color_objects,
    generate_synthetic_scene,
    has_aruco,
)
from vision_pick_place.models import WorkcellConfig

CONFIG_PATH = Path(__file__).resolve().parent.parent / 'config' / 'workcell.yaml'


def test_color_block_detection_and_3d_accuracy():
    config = WorkcellConfig.from_yaml(CONFIG_PATH)
    blocks = [
        ('red', 0.32, -0.12),
        ('green', 0.45, 0.04),
        ('blue', 0.58, -0.06),
    ]
    img = generate_synthetic_scene(config, blocks=blocks)
    detections = detect_color_objects(img, config)

    by_label = {d.label: d for d in detections}
    assert set(by_label.keys()) == {'red', 'green', 'blue'}

    for label, tx, ty in blocks:
        p = by_label[label].pose_base
        err = math.hypot(p.x - tx, p.y - ty)
        assert err < 0.02, f'{label} localization error too high: {err:.4f} m'


def test_aruco_marker_detection_and_3d_accuracy():
    if not has_aruco():
        return
    config = WorkcellConfig.from_yaml(CONFIG_PATH)
    markers = [(7, 0.44, 0.16)]
    img = generate_synthetic_scene(config, blocks=[], aruco_markers=markers)
    detections = detect_aruco_markers(img, config)

    assert len(detections) == 1
    det = detections[0]
    assert det.source == 'aruco'
    assert det.marker_id == 7
    assert det.label == 'aruco_7'
    err = math.hypot(det.pose_base.x - 0.44, det.pose_base.y - 0.16)
    assert err < 0.02, f'aruco_7 localization error too high: {err:.4f} m'
