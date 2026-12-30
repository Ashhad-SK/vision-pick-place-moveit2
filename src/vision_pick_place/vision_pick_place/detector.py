"""OpenCV HSV color-block and ArUco marker detector with synthetic scene rendering."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .models import DetectedObject, Pose3D, WorkcellConfig
from .transforms import base_to_pixel, pose_to_matrix, project_pixel_to_plane_z

_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    'red': [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (180, 255, 255))],
    'green': [((40, 90, 70), (85, 255, 255))],
    'blue': [((100, 90, 70), (135, 255, 255))],
}

_BGR_COLORS: dict[str, tuple[int, int, int]] = {
    'red': (30, 30, 220),
    'green': (40, 190, 40),
    'blue': (220, 70, 30),
}


def has_aruco() -> bool:
    """Return True if the installed OpenCV build includes cv2.aruco."""
    return hasattr(cv2, 'aruco')


def _get_aruco_dict(dict_id: int | None = None):
    if not has_aruco():
        return None
    if dict_id is None:
        dict_id = cv2.aruco.DICT_4X4_50
    if hasattr(cv2.aruco, 'getPredefinedDictionary'):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)


def _render_aruco_marker(marker_id: int, size_px: int, dict_id: int | None = None) -> np.ndarray:
    aruco_dict = _get_aruco_dict(dict_id)
    if aruco_dict is None:
        raise RuntimeError('cv2.aruco is not available in this OpenCV installation.')
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    marker = np.zeros((size_px, size_px), dtype=np.uint8)
    cv2.aruco.drawMarker(aruco_dict, marker_id, size_px, marker, 1)
    return marker


def detect_color_objects(
    bgr_image: np.ndarray,
    config: WorkcellConfig,
    min_area: float = 200.0,
) -> list[DetectedObject]:
    """Detect red, green, and blue blocks via HSV thresholding and project onto the table."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    t_base_cam = pose_to_matrix(config.camera_extrinsics)
    plane_z = config.table_z + config.block_height / 2.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    detections: list[DetectedObject] = []

    for label, ranges in _HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask = cv2.bitwise_or(
                mask, cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue
            moments = cv2.moments(contour)
            if moments['m00'] <= 1e-6:
                continue
            u = moments['m10'] / moments['m00']
            v = moments['m01'] / moments['m00']
            p_base = project_pixel_to_plane_z(u, v, config.intrinsics, t_base_cam, plane_z)
            detections.append(
                DetectedObject(
                    label=label,
                    source='color',
                    pixel_xy=(float(u), float(v)),
                    pose_base=Pose3D(
                        x=float(p_base[0]),
                        y=float(p_base[1]),
                        z=float(plane_z),
                        roll=config.grasp_rpy[0],
                        pitch=config.grasp_rpy[1],
                        yaw=config.grasp_rpy[2],
                    ),
                    area_px=area,
                )
            )
    return detections


def detect_aruco_markers(
    bgr_image: np.ndarray,
    config: WorkcellConfig,
    dict_id: int | None = None,
) -> list[DetectedObject]:
    """Detect ArUco fiducial markers (compatible with both OpenCV 4.6 and 4.7+ APIs)."""
    aruco_dict = _get_aruco_dict(dict_id)
    if aruco_dict is None:
        return []

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if ids is None or len(ids) == 0:
        return []

    t_base_cam = pose_to_matrix(config.camera_extrinsics)
    plane_z = config.table_z + config.block_height
    detections: list[DetectedObject] = []

    for pts_raw, marker_id_arr in zip(corners, ids):
        pts = pts_raw.reshape(4, 2)
        u = float(np.mean(pts[:, 0]))
        v = float(np.mean(pts[:, 1]))
        area = float(cv2.contourArea(pts.astype(np.float32)))
        p_base = project_pixel_to_plane_z(u, v, config.intrinsics, t_base_cam, plane_z)
        marker_id = int(marker_id_arr[0])
        detections.append(
            DetectedObject(
                label=f'aruco_{marker_id}',
                source='aruco',
                pixel_xy=(u, v),
                pose_base=Pose3D(
                    x=float(p_base[0]),
                    y=float(p_base[1]),
                    z=float(plane_z),
                    roll=config.grasp_rpy[0],
                    pitch=config.grasp_rpy[1],
                    yaw=config.grasp_rpy[2],
                ),
                area_px=area,
                marker_id=marker_id,
            )
        )
    return detections


def detect_all(bgr_image: np.ndarray, config: WorkcellConfig) -> list[DetectedObject]:
    """Run color and ArUco detectors and return all detected objects."""
    return detect_color_objects(bgr_image, config) + detect_aruco_markers(bgr_image, config)


def generate_synthetic_scene(
    config: WorkcellConfig,
    blocks: Sequence[tuple[str, float, float]],
    aruco_markers: Sequence[tuple[int, float, float]] = (),
    block_half_size_px: int = 22,
    marker_size_px: int = 44,
    quiet_border_px: int = 8,
) -> np.ndarray:
    """Render a synthetic overhead tabletop image for deterministic tests and CLI demos."""
    img = np.full((config.intrinsics.height, config.intrinsics.width, 3), 210, dtype=np.uint8)
    t_base_cam = pose_to_matrix(config.camera_extrinsics)
    block_z = config.table_z + config.block_height / 2.0
    marker_z = config.table_z + config.block_height

    for label, x, y in blocks:
        u, v = base_to_pixel(np.array([x, y, block_z]), config.intrinsics, t_base_cam)
        cx, cy = int(round(u)), int(round(v))
        color = _BGR_COLORS.get(label, (80, 80, 80))
        cv2.rectangle(
            img,
            (cx - block_half_size_px, cy - block_half_size_px),
            (cx + block_half_size_px, cy + block_half_size_px),
            color,
            thickness=-1,
        )

    if aruco_markers and has_aruco():
        for marker_id, x, y in aruco_markers:
            u, v = base_to_pixel(np.array([x, y, marker_z]), config.intrinsics, t_base_cam)
            cx, cy = int(round(u)), int(round(v))
            marker_gray = _render_aruco_marker(marker_id, marker_size_px)
            patch_size = marker_size_px + 2 * quiet_border_px
            patch = np.full((patch_size, patch_size), 255, dtype=np.uint8)
            patch[
                quiet_border_px : quiet_border_px + marker_size_px,
                quiet_border_px : quiet_border_px + marker_size_px,
            ] = marker_gray
            patch_bgr = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
            x0 = cx - patch_size // 2
            y0 = cy - patch_size // 2
            x1 = x0 + patch_size
            y1 = y0 + patch_size
            if 0 <= x0 and 0 <= y0 and x1 <= img.shape[1] and y1 <= img.shape[0]:
                img[y0:y1, x0:x1] = patch_bgr

    return img
