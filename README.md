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

## Measured Perception & Planning Results (CI `ros:jazzy`)

| Object | Detector | Ground Truth `(x, y)` (m) | Recovered `(x, y, z)` (m) | Localization Error | Routed Bin |
|---|---|---:|---:|---:|---|
| `red` | HSV | `(0.320, -0.120)` | `(0.319, -0.120, 0.020)` | **0.60 mm** | `red` |
| `green` | HSV | `(0.450, 0.040)` | `(0.450, 0.040, 0.020)` | **0.40 mm** | `green` |
| `blue` | HSV | `(0.580, -0.060)` | `(0.581, -0.060, 0.020)` | **0.55 mm** | `blue` |
| `aruco_7` | ArUco `4x4_50` | `(0.440, 0.160)` | `(0.439, 0.161, 0.040)` | **1.46 mm** | `aruco` |

![OpenCV HSV + ArUco Perception Overlay](docs/perception_detection.png)

![Pick-and-Place Workcell Trajectories](docs/pick_place_trajectory.png)

## Quick Test (No ROS 2 Required)

```bash
git clone https://github.com/Ashhad-SK/vision-pick-place-moveit2.git
cd vision-pick-place-moveit2
pip install opencv-contrib-python-headless numpy matplotlib pyyaml pytest

# Run all 10 unit tests
PYTHONPATH=src/vision_pick_place pytest src/vision_pick_place/test -v

# Run synthetic demo and regenerate both PNG visuals
PYTHONPATH=src/vision_pick_place python3 -m vision_pick_place.cli --demo --out-dir .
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
| OpenCV overlay & matplotlib trajectory renderer | `src/vision_pick_place/vision_pick_place/plotter.py` |
| ROS 2 perception node (NumPy decode, no `cv_bridge` dependency) | `src/vision_pick_place/vision_pick_place/perception_node.py` |
| ROS 2 pick-and-place node (`dry_run:=true` by default) | `src/vision_pick_place/vision_pick_place/pick_place_node.py` |
| Standalone CLI demo (`--demo --out-dir .` or `--image <path>`) | `src/vision_pick_place/vision_pick_place/cli.py` |

## Full ROS 2 Jazzy Build & Run

```bash
sudo apt install ros-jazzy-xacro ros-jazzy-robot-state-publisher liburdfdom-tools \
  python3-opencv python3-numpy python3-matplotlib python3-yaml python3-pytest python3-colcon-common-extensions

source /opt/ros/jazzy/setup.bash && colcon build
source install/setup.bash

# Validate URDF & MoveIt SRDF
xacro src/vision_pick_place/urdf/arm_workcell.urdf.xacro > /tmp/arm_workcell.urdf
check_urdf /tmp/arm_workcell.urdf

# Launch ROS 2 nodes in safe dry-run mode
ros2 launch vision_pick_place pick_place.launch.py dry_run:=true
```

Or use Docker:

```bash
docker build -t vision-pick-place .
docker run -it --rm vision-pick-place
```

## Verification status

- **Verified in CI (`ros:jazzy`):** `colcon build`, `xacro` + `check_urdf`, YAML/SRDF validation, **10/10 `pytest`**, `aruco_available: true`, and `--demo` generating both embedded visuals (`0.40–1.46 mm` error across 4/4 objects).
- **Not yet run live:** full MoveIt 2 `move_group` trajectory execution and Gazebo arm simulation (`dry_run:=false` checks for `moveit_msgs` and expects `ros-jazzy-moveit` with a running `move_group` controller).
- Planned: camera-to-base hand-eye calibration script, depth-camera point-cloud grasping, and Gazebo Harmonic arm controller plugin configuration.

## License

MIT — see [LICENSE](LICENSE).
