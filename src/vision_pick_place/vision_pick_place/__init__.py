"""Vision-guided 6-DOF pick-and-place perception and planning package."""

from .models import (
    CameraIntrinsics,
    DetectedObject,
    MotionWaypoint,
    PickPlacePlan,
    Pose3D,
    WorkcellConfig,
    WorkcellError,
)
from .planner import PickPlacePlanner
from .transforms import (
    base_to_pixel,
    camera_to_base,
    pixel_depth_to_camera_xyz,
    pose_to_matrix,
    project_pixel_to_plane_z,
    rpy_to_rotation_matrix,
)

__all__ = [
    'CameraIntrinsics',
    'DetectedObject',
    'MotionWaypoint',
    'PickPlacePlan',
    'PickPlacePlanner',
    'Pose3D',
    'WorkcellConfig',
    'WorkcellError',
    'base_to_pixel',
    'camera_to_base',
    'pixel_depth_to_camera_xyz',
    'pose_to_matrix',
    'project_pixel_to_plane_z',
    'rpy_to_rotation_matrix',
]
