"""Pure-Python data models for the vision pick-and-place workcell."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class WorkcellError(ValueError):
    """Raised when perception geometry or motion plans violate workcell constraints."""


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Pose3D:
    x: float
    y: float
    z: float
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            'x': round(float(self.x), 5),
            'y': round(float(self.y), 5),
            'z': round(float(self.z), 5),
            'roll': round(float(self.roll), 5),
            'pitch': round(float(self.pitch), 5),
            'yaw': round(float(self.yaw), 5),
        }


@dataclass(frozen=True)
class DetectedObject:
    label: str
    source: str  # "color" or "aruco"
    pixel_xy: tuple[float, float]
    pose_base: Pose3D
    area_px: float = 0.0
    marker_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'label': self.label,
            'source': self.source,
            'pixel_xy': [round(self.pixel_xy[0], 2), round(self.pixel_xy[1], 2)],
            'pose_base': self.pose_base.to_dict(),
            'area_px': round(float(self.area_px), 1),
        }
        if self.marker_id is not None:
            out['marker_id'] = self.marker_id
        return out


@dataclass(frozen=True)
class MotionWaypoint:
    name: str
    pose: Pose3D
    gripper: str  # "open" or "closed"

    def to_dict(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'pose': self.pose.to_dict(),
            'gripper': self.gripper,
        }


@dataclass(frozen=True)
class PickPlacePlan:
    target_label: str
    target_source: str
    drop_bin: str
    waypoints: tuple[MotionWaypoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            'target_label': self.target_label,
            'target_source': self.target_source,
            'drop_bin': self.drop_bin,
            'waypoints': [wp.to_dict() for wp in self.waypoints],
        }


@dataclass(frozen=True)
class WorkcellConfig:
    base_frame: str
    camera_frame: str
    table_z: float
    block_height: float
    intrinsics: CameraIntrinsics
    camera_extrinsics: Pose3D
    workspace_bounds: dict[str, float]
    approach_offset_z: float
    retreat_offset_z: float
    grasp_rpy: tuple[float, float, float]
    ready_pose: Pose3D
    drop_bins: dict[str, Pose3D]

    def is_within_workspace(self, pose: Pose3D) -> bool:
        b = self.workspace_bounds
        return (
            b['x_min'] <= pose.x <= b['x_max']
            and b['y_min'] <= pose.y <= b['y_max']
            and b['z_min'] <= pose.z <= b['z_max']
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> WorkcellConfig:
        with open(path, 'r', encoding='utf-8') as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}

        intr = raw['camera_intrinsics']
        ext = raw['camera_extrinsics_base_to_optical']
        grasp_rpy_raw = raw['grasp_rpy']
        grasp_rpy = (float(grasp_rpy_raw[0]), float(grasp_rpy_raw[1]), float(grasp_rpy_raw[2]))
        rp = raw['ready_pose']
        bins: dict[str, Pose3D] = {}
        for name, b in (raw.get('drop_bins') or {}).items():
            bins[str(name)] = Pose3D(
                x=float(b['x']),
                y=float(b['y']),
                z=float(b['z']),
                roll=grasp_rpy[0],
                pitch=grasp_rpy[1],
                yaw=grasp_rpy[2],
            )

        wb = raw['workspace_bounds']
        return cls(
            base_frame=str(raw.get('base_frame', 'arm_base_link')),
            camera_frame=str(raw.get('camera_frame', 'camera_optical_frame')),
            table_z=float(raw.get('table_z', 0.0)),
            block_height=float(raw.get('block_height', 0.04)),
            intrinsics=CameraIntrinsics(
                width=int(intr['width']),
                height=int(intr['height']),
                fx=float(intr['fx']),
                fy=float(intr['fy']),
                cx=float(intr['cx']),
                cy=float(intr['cy']),
            ),
            camera_extrinsics=Pose3D(
                x=float(ext['x']),
                y=float(ext['y']),
                z=float(ext['z']),
                roll=float(ext['roll']),
                pitch=float(ext['pitch']),
                yaw=float(ext['yaw']),
            ),
            workspace_bounds={k: float(v) for k, v in wb.items()},
            approach_offset_z=float(raw.get('approach_offset_z', 0.12)),
            retreat_offset_z=float(raw.get('retreat_offset_z', 0.14)),
            grasp_rpy=grasp_rpy,
            ready_pose=Pose3D(
                x=float(rp['x']),
                y=float(rp['y']),
                z=float(rp['z']),
                roll=float(rp['roll']),
                pitch=float(rp['pitch']),
                yaw=float(rp['yaw']),
            ),
            drop_bins=bins,
        )
