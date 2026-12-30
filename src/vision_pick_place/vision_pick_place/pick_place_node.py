"""ROS 2 node converting detected objects into MoveIt 2 pick-and-place plans."""

from __future__ import annotations

import json
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .models import DetectedObject, Pose3D, WorkcellConfig, WorkcellError
from .planner import PickPlacePlanner


def _default_workcell_path() -> str:
    try:
        share = get_package_share_directory('vision_pick_place')
        return str(Path(share) / 'config' / 'workcell.yaml')
    except PackageNotFoundError:
        return str(Path(__file__).resolve().parent.parent / 'config' / 'workcell.yaml')


class PickPlaceNode(Node):
    """Subscribes to /detected_objects, plans pick-and-place trajectories, and publishes status."""

    def __init__(self) -> None:
        super().__init__('pick_place_node')
        self.declare_parameter('workcell_file', '')
        self.declare_parameter('dry_run', True)

        workcell_file = str(self.get_parameter('workcell_file').value) or _default_workcell_path()
        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.config = WorkcellConfig.from_yaml(workcell_file)
        self.planner = PickPlacePlanner(self.config)

        self.status_pub = self.create_publisher(String, '/pick_place_status', 10)
        self.det_sub = self.create_subscription(String, '/detected_objects', self._on_detections, 10)
        self.get_logger().info(f'pick_place_node ready (dry_run={self.dry_run})')

    def _publish_status(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self.status_pub.publish(msg)

    def _on_detections(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            objects = data.get('objects') or []
            if not objects:
                return
            first = objects[0]
            pb = first['pose_base']
            obj = DetectedObject(
                label=str(first['label']),
                source=str(first.get('source', 'color')),
                pixel_xy=(float(first['pixel_xy'][0]), float(first['pixel_xy'][1])),
                pose_base=Pose3D(
                    x=float(pb['x']),
                    y=float(pb['y']),
                    z=float(pb['z']),
                    roll=float(pb.get('roll', self.config.grasp_rpy[0])),
                    pitch=float(pb.get('pitch', self.config.grasp_rpy[1])),
                    yaw=float(pb.get('yaw', self.config.grasp_rpy[2])),
                ),
                area_px=float(first.get('area_px', 0.0)),
                marker_id=first.get('marker_id'),
            )
            plan = self.planner.plan(obj)
        except (KeyError, ValueError, TypeError, WorkcellError) as exc:
            self.get_logger().warning(f'Rejected detection: {exc}')
            self._publish_status({'status': 'error', 'error': str(exc)})
            return

        if self.dry_run:
            self._publish_status({'status': 'planned', 'plan': plan.to_dict()})
            return

        try:
            from moveit_msgs.action import MoveGroup  # noqa: F401
        except ImportError:
            err = (
                'dry_run=false requires MoveIt 2 (install ros-jazzy-moveit and launch move_group). '
                'Run with dry_run:=true to inspect planned waypoints.'
            )
            self.get_logger().error(err)
            self._publish_status({'status': 'error', 'error': err, 'plan': plan.to_dict()})
            return

        self._publish_status({'status': 'ready_for_move_group', 'plan': plan.to_dict()})


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PickPlaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
