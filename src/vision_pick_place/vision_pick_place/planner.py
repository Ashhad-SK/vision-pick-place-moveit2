"""MoveIt 2 pick-and-place waypoint state machine planner."""

from __future__ import annotations

from .models import (
    DetectedObject,
    MotionWaypoint,
    PickPlacePlan,
    Pose3D,
    WorkcellConfig,
    WorkcellError,
)


class PickPlacePlanner:
    """Generates a validated 10-step pick-and-place sequence for a detected object."""

    def __init__(self, config: WorkcellConfig) -> None:
        self.config = config

    def _select_bin(self, obj: DetectedObject) -> tuple[str, Pose3D]:
        if obj.label in self.config.drop_bins:
            return obj.label, self.config.drop_bins[obj.label]
        if obj.source == 'aruco' and 'aruco' in self.config.drop_bins:
            return 'aruco', self.config.drop_bins['aruco']
        if 'default' in self.config.drop_bins:
            return 'default', self.config.drop_bins['default']
        raise WorkcellError(f'No drop bin configured for object {obj.label!r}.')

    def plan(self, obj: DetectedObject) -> PickPlacePlan:
        p = obj.pose_base
        min_safe_z = self.config.table_z + 0.01
        if p.z < min_safe_z:
            raise WorkcellError(
                f'Target {obj.label!r} z={p.z:.3f} is below safe table clearance ({min_safe_z:.3f}).'
            )
        if not self.config.is_within_workspace(p):
            raise WorkcellError(
                f'Target {obj.label!r} at ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) is outside workspace bounds.'
            )

        bin_name, bin_pose = self._select_bin(obj)
        if not self.config.is_within_workspace(bin_pose):
            raise WorkcellError(
                f'Drop bin {bin_name!r} at ({bin_pose.x:.3f}, {bin_pose.y:.3f}, {bin_pose.z:.3f}) '
                'is outside workspace bounds.'
            )

        grasp_roll, grasp_pitch, grasp_yaw = self.config.grasp_rpy
        grasp_pose = Pose3D(p.x, p.y, p.z, grasp_roll, grasp_pitch, grasp_yaw)
        pre_grasp = Pose3D(
            p.x, p.y, p.z + self.config.approach_offset_z, grasp_roll, grasp_pitch, grasp_yaw
        )
        lift_pose = Pose3D(
            p.x, p.y, p.z + self.config.retreat_offset_z, grasp_roll, grasp_pitch, grasp_yaw
        )
        pre_place = Pose3D(
            bin_pose.x,
            bin_pose.y,
            bin_pose.z + self.config.approach_offset_z,
            grasp_roll,
            grasp_pitch,
            grasp_yaw,
        )
        retreat_pose = Pose3D(
            bin_pose.x,
            bin_pose.y,
            bin_pose.z + self.config.retreat_offset_z,
            grasp_roll,
            grasp_pitch,
            grasp_yaw,
        )

        waypoints = (
            MotionWaypoint(name='ready', pose=self.config.ready_pose, gripper='open'),
            MotionWaypoint(name='pre_grasp', pose=pre_grasp, gripper='open'),
            MotionWaypoint(name='grasp', pose=grasp_pose, gripper='open'),
            MotionWaypoint(name='close_gripper', pose=grasp_pose, gripper='closed'),
            MotionWaypoint(name='lift', pose=lift_pose, gripper='closed'),
            MotionWaypoint(name='pre_place', pose=pre_place, gripper='closed'),
            MotionWaypoint(name='place', pose=bin_pose, gripper='closed'),
            MotionWaypoint(name='release', pose=bin_pose, gripper='open'),
            MotionWaypoint(name='retreat', pose=retreat_pose, gripper='open'),
            MotionWaypoint(name='ready', pose=self.config.ready_pose, gripper='open'),
        )

        return PickPlacePlan(
            target_label=obj.label,
            target_source=obj.source,
            drop_bin=bin_name,
            waypoints=waypoints,
        )
