"""Shared geometry helpers and CARLA state extraction."""

from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------------
# Angle
# ---------------------------------------------------------------------------
def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


# ---------------------------------------------------------------------------
# Vehicle state extraction from CARLA actors
# ---------------------------------------------------------------------------
def get_vehicle_state(vehicle) -> dict:
    """Kinematic state: x, y, yaw (rad), v (m/s)."""
    t = vehicle.get_transform()
    vel = vehicle.get_velocity()
    return {
        "x": t.location.x,
        "y": t.location.y,
        "yaw": math.radians(t.rotation.yaw),
        "v": math.sqrt(vel.x**2 + vel.y**2),
    }



# ---------------------------------------------------------------------------
# Waypoint geometry
# ---------------------------------------------------------------------------
def find_nearest_waypoint(
    x: float, y: float, waypoints: np.ndarray
) -> tuple[int, float]:
    """Return (index, distance) of the closest waypoint."""
    dists = np.hypot(waypoints[:, 0] - x, waypoints[:, 1] - y)
    idx = int(np.argmin(dists))
    return idx, float(dists[idx])


def get_path_heading(waypoints: np.ndarray, idx: int) -> float:
    """Tangent angle of the path at waypoint idx."""
    i = min(idx, len(waypoints) - 2)
    dx = waypoints[i + 1, 0] - waypoints[i, 0]
    dy = waypoints[i + 1, 1] - waypoints[i, 1]
    return math.atan2(dy, dx)

