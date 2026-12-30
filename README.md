# vision-pick-place-moveit2

[![ci](https://github.com/Ashhad-SK/vision-pick-place-moveit2/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashhad-SK/vision-pick-place-moveit2/actions/workflows/ci.yml)

Vision-guided 6-DOF tabletop pick-and-place arm in **ROS 2 Jazzy**: detects colored blocks (HSV segmentation) and **ArUco** fiducial markers with **OpenCV**, projects 2D pixel detections into 3D base-frame coordinates via pinhole ray-plane intersection, and generates a validated 10-step **MoveIt 2** pick-and-place trajectory.

## Architecture

```text
Overhead RGB Camera (/camera/image_raw)
          |
          v
  OpenCV Detector  (HSV red/green/blue blocks + ArUco 4x4_50 markers)
          |
          v
  Ray-Plane 3D Projection  (camera intrinsics + extrinsics -> arm_base_link)
          |
          v
  PickPlacePlanner  (workspace bounds + table clearance + 10-step state machine)
          |
          v
  MoveIt 2 Workcell  (URDF + SRDF + KDL kinematics + joint limits)
```

## What is included

| Component | Path |
|---|---|
| 6-DOF arm + parallel gripper + overhead camera URDF (xacro) | `src/vision_pick_place/urdf/arm_workcell.urdf.xacro` |
| MoveIt 2 semantic description (planning groups, presets, collision pairs) | `src/vision_pick_place/config/arm.srdf` |
| MoveIt 2 KDL kinematics & joint velocity/acceleration limits | `src/vision_pick_place/config/kinematics.yaml`, `joint_limits.yaml` |
| Camera intrinsics, extrinsics, workspace bounds & drop bins | `src/vision_pick_place/config/workcell.yaml` |
| SE(3) transforms & pinhole ray-plane projection | `src/vision_pick_place/vision_pick_place/transforms.py` |
| OpenCV HSV + ArUco detector & synthetic tabletop generator | `src/vision_pick_place/vision_pick_place/detector.py` |
| 10-step pick-and-place state machine (`ready -> ... -> release -> ready`) | `src/vision_pick_place/vision_pick_place/planner.py` |
| ROS 2 perception node (NumPy decode, no `cv_bridge` dependency) | `src/vision_pick_place/vision_pick_place/perception_node.py` |
| ROS 2 pick-and-place node (`dry_run:=true` by default) | `src/vision_pick_place/vision_pick_place/pick_place_node.py` |
| Standalone CLI demo (`--demo` or `--image <path>`) | `src/vision_pick_place/vision_pick_place/cli.py` |

## Build & Run (Ubuntu 24.04 + ROS 2 Jazzy)

```bash
sudo apt install ros-jazzy-xacro ros-jazzy-robot-state-publisher liburdfdom-tools \
  python3-opencv python3-numpy python3-yaml python3-pytest python3-colcon-common-extensions

git clone https://github.com/Ashhad-SK/vision-pick-place-moveit2.git
cd vision-pick-place-moveit2
source /opt/ros/jazzy/setup.bash && colcon build
source install/setup.bash

# Validate URDF & MoveIt SRDF
xacro src/vision_pick_place/urdf/arm_workcell.urdf.xacro > /tmp/arm_workcell.urdf
check_urdf /tmp/arm_workcell.urdf

# Run perception + 3D projection + planning demo on synthetic tabletop
ros2 run vision_pick_place pick_place_cli --demo

# Launch ROS 2 nodes in safe dry-run mode
ros2 launch vision_pick_place pick_place.launch.py dry_run:=true

# Run unit tests
pytest src/vision_pick_place/test -v
```

Or use Docker:

```bash
docker build -t vision-pick-place .
docker run -it --rm vision-pick-place
```

## Example `--demo` workflow

`pick_place_cli --demo` renders a `640x480` synthetic tabletop with red (`0.32, -0.12`), green (`0.45, 0.04`), and blue (`0.58, -0.06`) blocks plus ArUco marker ID `7` (`0.44, 0.16`, when `cv2.aruco` is installed), runs the OpenCV detectors, recovers 3D base coordinates via ray-plane intersection, reports `localization_error_mm`, and emits the 10-waypoint plan (`ready`, `pre_grasp`, `grasp`, `close_gripper`, `lift`, `pre_place`, `place`, `release`, `retreat`, `ready`) routed to each color/ArUco drop bin.

## Status and known gaps

- **Configured for CI (`ros:jazzy`):** `colcon build`, `xacro` + `check_urdf`, YAML/SRDF validation, `pytest` (transforms, OpenCV synthetic detection & 3D accuracy, pick-and-place state machine & safety checks), and the `--demo` CLI smoke test.
- **Not yet run live:** full MoveIt 2 `move_group` trajectory execution and Gazebo arm simulation (`dry_run:=false` checks for `moveit_msgs` and expects `ros-jazzy-moveit` with a running `move_group` controller).
- Planned: camera-to-base hand-eye calibration script, depth-camera point-cloud grasping, and Gazebo Fortress/Harmonic arm controller plugin configuration.

## License

MIT — see [LICENSE](LICENSE).
