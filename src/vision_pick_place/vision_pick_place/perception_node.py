"""ROS 2 node decoding RGB camera frames via NumPy and running OpenCV perception."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .detector import detect_all
from .models import WorkcellConfig


def _default_workcell_path() -> str:
    try:
        share = get_package_share_directory('vision_pick_place')
        return str(Path(share) / 'config' / 'workcell.yaml')
    except PackageNotFoundError:
        return str(Path(__file__).resolve().parent.parent / 'config' / 'workcell.yaml')


def _decode_image_msg(msg: Image) -> np.ndarray:
    """Decode sensor_msgs/Image (bgr8 or rgb8) without requiring cv_bridge."""
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    img = buf.reshape((msg.height, msg.width, 3))
    if msg.encoding.lower() == 'rgb8':
        return img[:, :, ::-1].copy()
    if msg.encoding.lower() == 'bgr8':
        return img.copy()
    raise ValueError(f'Unsupported image encoding: {msg.encoding!r} (expected bgr8 or rgb8)')


def _rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    w = cr * cp * cy + sr * sp * sy
    return (x, y, z, w)


class VisionDetectorNode(Node):
    """Subscribes to /camera/image_raw and publishes detections + first target pose."""

    def __init__(self) -> None:
        super().__init__('vision_detector_node')
        self.declare_parameter('workcell_file', '')
        workcell_file = str(self.get_parameter('workcell_file').value) or _default_workcell_path()
        self.config = WorkcellConfig.from_yaml(workcell_file)

        self.detections_pub = self.create_publisher(String, '/detected_objects', 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/target_object_pose', 10)
        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self._on_image, 10)
        self.get_logger().info(f'vision_detector_node ready (workcell={workcell_file})')

    def _on_image(self, msg: Image) -> None:
        try:
            bgr = _decode_image_msg(msg)
            detections = detect_all(bgr, self.config)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'Detection failed: {exc}')
            return

        payload = {'objects': [obj.to_dict() for obj in detections]}
        out = String()
        out.data = json.dumps(payload)
        self.detections_pub.publish(out)

        if detections:
            p = detections[0].pose_base
            pose_msg = PoseStamped()
            pose_msg.header.frame_id = self.config.base_frame
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.pose.position.x = p.x
            pose_msg.pose.position.y = p.y
            pose_msg.pose.position.z = p.z
            qx, qy, qz, qw = _rpy_to_quaternion(p.roll, p.pitch, p.yaw)
            pose_msg.pose.orientation.x = qx
            pose_msg.pose.orientation.y = qy
            pose_msg.pose.orientation.z = qz
            pose_msg.pose.orientation.w = qw
            self.target_pose_pub.publish(pose_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VisionDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
