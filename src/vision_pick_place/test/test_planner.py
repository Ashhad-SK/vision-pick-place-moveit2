from pathlib import Path

import pytest

from vision_pick_place.models import DetectedObject, Pose3D, WorkcellConfig, WorkcellError
from vision_pick_place.planner import PickPlacePlanner

CONFIG_PATH = Path(__file__).resolve().parent.parent / 'config' / 'workcell.yaml'


def test_plan_sequence_and_gripper_transitions():
    config = WorkcellConfig.from_yaml(CONFIG_PATH)
    planner = PickPlacePlanner(config)

    obj = DetectedObject(
        label='red',
        source='color',
        pixel_xy=(230.0, 320.0),
        pose_base=Pose3D(x=0.32, y=-0.12, z=0.02, roll=3.14159, pitch=0.0, yaw=0.0),
    )
    plan = planner.plan(obj)
    assert plan.drop_bin == 'red'
    assert [wp.name for wp in plan.waypoints] == [
        'ready',
        'pre_grasp',
        'grasp',
        'close_gripper',
        'lift',
        'pre_place',
        'place',
        'release',
        'retreat',
        'ready',
    ]
    assert [wp.gripper for wp in plan.waypoints] == [
        'open',
        'open',
        'open',
        'closed',
        'closed',
        'closed',
        'closed',
        'open',
        'open',
        'open',
    ]
    assert plan.waypoints[1].pose.z > plan.waypoints[2].pose.z


def test_bin_routing_for_colors_and_aruco():
    config = WorkcellConfig.from_yaml(CONFIG_PATH)
    planner = PickPlacePlanner(config)

    for label, source, expected_bin in (
        ('green', 'color', 'green'),
        ('blue', 'color', 'blue'),
        ('aruco_7', 'aruco', 'aruco'),
        ('yellow', 'color', 'default'),
    ):
        obj = DetectedObject(
            label=label,
            source=source,
            pixel_xy=(320.0, 240.0),
            pose_base=Pose3D(x=0.45, y=0.0, z=0.02),
        )
        assert planner.plan(obj).drop_bin == expected_bin


def test_reject_out_of_workspace_target():
    config = WorkcellConfig.from_yaml(CONFIG_PATH)
    planner = PickPlacePlanner(config)
    obj = DetectedObject(
        label='red',
        source='color',
        pixel_xy=(0.0, 0.0),
        pose_base=Pose3D(x=1.5, y=0.0, z=0.02),
    )
    with pytest.raises(WorkcellError, match='outside workspace bounds'):
        planner.plan(obj)


def test_reject_table_collision_z():
    config = WorkcellConfig.from_yaml(CONFIG_PATH)
    planner = PickPlacePlanner(config)
    obj = DetectedObject(
        label='blue',
        source='color',
        pixel_xy=(320.0, 240.0),
        pose_base=Pose3D(x=0.45, y=0.0, z=0.0),
    )
    with pytest.raises(WorkcellError, match='safe table clearance'):
        planner.plan(obj)
