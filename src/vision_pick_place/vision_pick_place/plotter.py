"""OpenCV detection overlay and matplotlib 3D workcell trajectory plots."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .models import DetectedObject, PickPlacePlan, WorkcellConfig  # noqa: E402

_OVERLAY_BGR = {
    'red': (60, 60, 255),
    'green': (70, 220, 70),
    'blue': (255, 130, 50),
    'aruco': (0, 200, 255),
}

_MPL_COLORS = {
    'red': '#ff5c5c',
    'green': '#2ecc71',
    'blue': '#58a6ff',
    'aruco': '#f5a623',
}


def save_detection_overlay(
    bgr_image,
    detections: list[DetectedObject],
    truth: dict[str, tuple[float, float]],
    out_path: str | Path,
) -> None:
    """Draw OpenCV detections, recovered 3D base coordinates, and errors onto the camera image."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    canvas = bgr_image.copy()
    header_h = 46
    framed = cv2.copyMakeBorder(canvas, header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 23, 28))
    title = f'OpenCV HSV + ArUco 4x4_50  |  {len(detections)}/{len(truth)} detected'
    cv2.putText(framed, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 245), 2, cv2.LINE_AA)

    for obj in detections:
        u = int(round(obj.pixel_xy[0]))
        v = int(round(obj.pixel_xy[1])) + header_h
        color = _OVERLAY_BGR.get(obj.label, _OVERLAY_BGR['aruco'])
        radius = 28 if obj.source == 'color' else 34
        cv2.circle(framed, (u, v), radius, color, 2, cv2.LINE_AA)
        cv2.drawMarker(framed, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

        err_txt = ''
        if obj.label in truth:
            tx, ty = truth[obj.label]
            err_mm = math.hypot(obj.pose_base.x - tx, obj.pose_base.y - ty) * 1000.0
            err_txt = f' err={err_mm:.2f}mm'

        line1 = f'{obj.label}{err_txt}'
        line2 = f'({obj.pose_base.x:.3f}, {obj.pose_base.y:.3f}, {obj.pose_base.z:.2f})m'
        tx_pos = max(8, min(framed.shape[1] - 185, u - 55))
        ty_pos = v - radius - 22 if v > header_h + 75 else v + radius + 16
        cv2.rectangle(framed, (tx_pos - 4, ty_pos - 14), (tx_pos + 178, ty_pos + 22), (16, 19, 23), -1)
        cv2.putText(framed, line1, (tx_pos, ty_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.putText(framed, line2, (tx_pos, ty_pos + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 226, 234), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_file), framed)


def save_trajectory_plot(
    config: WorkcellConfig,
    detections: list[DetectedObject],
    plans: list[PickPlacePlan],
    out_path: str | Path,
) -> None:
    """Plot top-down (X, Y) workcell layout and side-elevation (X, Z) 10-step trajectories."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_xy, ax_xz) = plt.subplots(1, 2, figsize=(11.4, 5.2))
    fig.patch.set_facecolor('#101317')

    for ax in (ax_xy, ax_xz):
        ax.set_facecolor('#161b22')
        ax.grid(True, color='#2b323c', linewidth=0.7, alpha=0.8)
        ax.tick_params(colors='#c9d1d9')
        for spine in ax.spines.values():
            spine.set_color('#30363d')

    # Workspace bounds
    wb = config.workspace_bounds
    ws_rect = patches.Rectangle(
        (wb['x_min'], wb['y_min']),
        wb['x_max'] - wb['x_min'],
        wb['y_max'] - wb['y_min'],
        facecolor='#1c2128', edgecolor='#8b949e', linestyle='--', linewidth=1.4, label='Workspace bounds',
    )
    ax_xy.add_patch(ws_rect)

    # Arm base & drop bins
    ax_xy.scatter([0.0], [0.0], s=180, color='#ff7a1a', edgecolor='#e6edf3', linewidth=1.5, zorder=5, label='Arm base (0, 0)')
    for bname, bpose in config.drop_bins.items():
        if bname == 'default':
            continue
        col = _MPL_COLORS.get(bname, '#8b949e')
        bin_rect = patches.Rectangle(
            (bpose.x - 0.04, bpose.y - 0.04), 0.08, 0.08,
            facecolor='none', edgecolor=col, linewidth=1.8, linestyle='-', zorder=4,
        )
        ax_xy.add_patch(bin_rect)
        dy = -0.07 if bpose.y < 0 else 0.055
        ax_xy.text(bpose.x, bpose.y + dy, f'{bname} bin', color=col, fontsize=7.6, ha='center', fontweight='bold')

    # Detected objects & pick-to-place paths
    for obj, plan in zip(detections, plans):
        col = _MPL_COLORS.get(obj.label, _MPL_COLORS['aruco'])
        xs = [wp.pose.x for wp in plan.waypoints]
        ys = [wp.pose.y for wp in plan.waypoints]
        zs = [wp.pose.z for wp in plan.waypoints]
        ax_xy.scatter([obj.pose_base.x], [obj.pose_base.y], s=95, color=col, edgecolor='#101317', linewidth=1.2, zorder=6)
        ax_xy.plot(xs, ys, color=col, linewidth=1.5, alpha=0.85, label=f'{obj.label} -> {plan.drop_bin}')
        ax_xz.plot(xs, zs, color=col, linewidth=1.7, marker='o', markersize=4, alpha=0.9, label=obj.label)

    ax_xy.set_xlim(-0.08, 0.80)
    ax_xy.set_ylim(-0.46, 0.46)
    ax_xy.set_aspect('equal', adjustable='box')
    ax_xy.set_title('Top-Down Workcell (X–Y): Pick → Bin Routing', color='#e6edf3', fontsize=11.5, pad=10)
    ax_xy.set_xlabel('x (m) — arm_base_link', color='#c9d1d9')
    ax_xy.set_ylabel('y (m) — arm_base_link', color='#c9d1d9')
    ax_xy.legend(loc='lower left', facecolor='#101317', edgecolor='#30363d', labelcolor='#e6edf3', fontsize=7.6)

    ax_xz.axhline(config.table_z, color='#ff5c5c', linestyle='--', linewidth=1.3, label='Tabletop (z = 0.0 m)')
    ax_xz.set_title('Side Elevation (X–Z): 10-Step Trajectory Clearance', color='#e6edf3', fontsize=11.5, pad=10)
    ax_xz.set_xlabel('x (m) — arm_base_link', color='#c9d1d9')
    ax_xz.set_ylabel('z (m) — height above table', color='#c9d1d9')
    ax_xz.set_ylim(-0.03, 0.42)
    ax_xz.legend(loc='upper right', facecolor='#101317', edgecolor='#30363d', labelcolor='#e6edf3', fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
