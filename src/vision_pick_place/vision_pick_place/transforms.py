"""SE(3) transforms and pinhole ray-plane projection helpers."""

from __future__ import annotations

import math

import numpy as np

from .models import CameraIntrinsics, Pose3D, WorkcellError


def rpy_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return 3x3 ROS RPY rotation matrix: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def pose_to_matrix(pose: Pose3D) -> np.ndarray:
    """Convert a Pose3D into a 4x4 homogeneous transform matrix."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rpy_to_rotation_matrix(pose.roll, pose.pitch, pose.yaw)
    mat[:3, 3] = [pose.x, pose.y, pose.z]
    return mat


def pixel_depth_to_camera_xyz(
    u: float, v: float, depth_m: float, intrinsics: CameraIntrinsics
) -> np.ndarray:
    """Back-project pixel (u, v) with known optical Z depth into camera coordinates."""
    if depth_m <= 0.0:
        raise WorkcellError(f'Depth must be positive, got {depth_m}')
    x = (u - intrinsics.cx) * depth_m / intrinsics.fx
    y = (v - intrinsics.cy) * depth_m / intrinsics.fy
    return np.array([x, y, depth_m], dtype=np.float64)


def camera_to_base(p_cam: np.ndarray, t_base_cam: np.ndarray) -> np.ndarray:
    """Transform a 3D point from camera optical frame into base frame."""
    p_h = np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=np.float64)
    return (t_base_cam @ p_h)[:3]


def base_to_pixel(
    p_base: np.ndarray, intrinsics: CameraIntrinsics, t_base_cam: np.ndarray
) -> tuple[float, float]:
    """Project a 3D base-frame point into pixel coordinates (u, v)."""
    t_cam_base = np.linalg.inv(t_base_cam)
    p_h = np.array([p_base[0], p_base[1], p_base[2], 1.0], dtype=np.float64)
    p_cam = (t_cam_base @ p_h)[:3]
    if p_cam[2] <= 1e-6:
        raise WorkcellError(f'Point {p_base.tolist()} is behind or on the camera plane.')
    u = intrinsics.fx * (p_cam[0] / p_cam[2]) + intrinsics.cx
    v = intrinsics.fy * (p_cam[1] / p_cam[2]) + intrinsics.cy
    return (float(u), float(v))


def project_pixel_to_plane_z(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    t_base_cam: np.ndarray,
    plane_z: float,
) -> np.ndarray:
    """Intersect a camera pixel ray with the horizontal plane z = plane_z in base frame."""
    ray_cam = np.array(
        [(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0],
        dtype=np.float64,
    )
    origin_base = t_base_cam[:3, 3]
    dir_base = t_base_cam[:3, :3] @ ray_cam

    if abs(dir_base[2]) < 1e-8:
        raise WorkcellError('Camera ray is parallel to the table plane.')
    t = (plane_z - origin_base[2]) / dir_base[2]
    if t <= 0.0:
        raise WorkcellError('Plane intersection lies behind the camera optical center.')
    return origin_base + t * dir_base
