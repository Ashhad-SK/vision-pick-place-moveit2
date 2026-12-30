import math

import numpy as np
import pytest

from vision_pick_place.models import CameraIntrinsics, Pose3D, WorkcellError
from vision_pick_place.transforms import (
    base_to_pixel,
    camera_to_base,
    pixel_depth_to_camera_xyz,
    pose_to_matrix,
    project_pixel_to_plane_z,
    rpy_to_rotation_matrix,
)


def test_rotation_matrix_orthogonal_and_proper():
    r = rpy_to_rotation_matrix(0.3, -0.4, 1.1)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-10)
    assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-10)


def test_pixel_depth_and_camera_to_base():
    intr = CameraIntrinsics(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    t_base_cam = pose_to_matrix(Pose3D(x=0.45, y=0.0, z=0.90, roll=math.pi, pitch=0.0, yaw=0.0))

    p_cam = pixel_depth_to_camera_xyz(320.0, 240.0, 0.90, intr)
    assert np.allclose(p_cam, [0.0, 0.0, 0.90], atol=1e-9)

    p_base = camera_to_base(p_cam, t_base_cam)
    assert np.allclose(p_base, [0.45, 0.0, 0.0], atol=1e-9)

    with pytest.raises(WorkcellError):
        pixel_depth_to_camera_xyz(320.0, 240.0, -0.1, intr)


def test_base_to_pixel_and_plane_projection_round_trip():
    intr = CameraIntrinsics(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    t_base_cam = pose_to_matrix(Pose3D(x=0.45, y=0.0, z=0.90, roll=math.pi, pitch=0.0, yaw=0.0))

    for target in (
        np.array([0.45, 0.0, 0.02]),
        np.array([0.32, -0.12, 0.02]),
        np.array([0.60, 0.18, 0.04]),
    ):
        u, v = base_to_pixel(target, intr, t_base_cam)
        recovered = project_pixel_to_plane_z(u, v, intr, t_base_cam, plane_z=float(target[2]))
        assert np.allclose(recovered, target, atol=1e-4)


def test_parallel_ray_raises():
    intr = CameraIntrinsics(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    # Optical +Z horizontal (pitch = pi/2)
    t_base_cam = pose_to_matrix(Pose3D(x=0.0, y=0.0, z=0.5, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))
    with pytest.raises(WorkcellError, match='parallel'):
        project_pixel_to_plane_z(320.0, 240.0, intr, t_base_cam, plane_z=0.0)
