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


def get_dynamic_state(vehicle) -> dict:
    """Full dynamic state including body-frame vx, vy, yaw_rate."""
    t = vehicle.get_transform()
    vel = vehicle.get_velocity()
    av = vehicle.get_angular_velocity()

    yaw = math.radians(t.rotation.yaw)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)

    return {
        "x": t.location.x,
        "y": t.location.y,
        "yaw": yaw,
        "v": math.sqrt(vel.x**2 + vel.y**2),
        "vx": cos_y * vel.x + sin_y * vel.y,
        "vy": -sin_y * vel.x + cos_y * vel.y,
        "yaw_rate": math.radians(av.z),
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


def get_path_curvature(waypoints: np.ndarray, idx: int) -> float:
    """Finite-difference signed curvature at waypoint idx."""
    i = max(1, min(idx, len(waypoints) - 2))
    x1, y1 = waypoints[i - 1]
    x2, y2 = waypoints[i]
    x3, y3 = waypoints[i + 1]
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x3 - x2, y3 - y2
    cross = dx1 * dy2 - dy1 * dx2
    denom = (math.hypot(dx1, dy1) * math.hypot(dx2, dy2)) or 1e-6
    return cross / denom


def compute_cross_track_error(
    x: float, y: float, waypoints: np.ndarray
) -> tuple[float, int]:
    """Signed lateral distance from vehicle to path (positive = left)."""
    idx, _ = find_nearest_waypoint(x, y, waypoints)
    heading = get_path_heading(waypoints, idx)
    dx = x - waypoints[idx, 0]
    dy = y - waypoints[idx, 1]
    cte = -dx * math.sin(heading) + dy * math.cos(heading)
    return float(cte), idx


# ---------------------------------------------------------------------------
# CARLA waypoint generation
# ---------------------------------------------------------------------------


def generate_waypoints(
    world, vehicle, num_waypoints: int = 200, spacing: float = 2.0
) -> np.ndarray:
    """Follow the current lane forward from the vehicle's position."""
    carla_map = world.get_map()
    wp = carla_map.get_waypoint(vehicle.get_transform().location)
    wps = [wp]
    for _ in range(num_waypoints - 1):
        nexts = wp.next(spacing)
        if not nexts:
            break
        wp = nexts[0]
        wps.append(wp)
    return np.array([[w.transform.location.x, w.transform.location.y] for w in wps])


def extend_waypoints(
    world,
    waypoints: np.ndarray,
    vehicle_x: float,
    vehicle_y: float,
    spacing: float = 2.0,
    lookahead_keep: int = 60,
    extend_by: int = 40,
) -> np.ndarray:
    """Trim waypoints behind the vehicle and grow the tail if it runs short."""
    import carla

    dists = np.hypot(waypoints[:, 0] - vehicle_x, waypoints[:, 1] - vehicle_y)
    nearest = int(np.argmin(dists))
    waypoints = waypoints[max(0, nearest - 5) :]

    if len(waypoints) < lookahead_keep:
        carla_map = world.get_map()
        wp = carla_map.get_waypoint(
            carla.Location(x=float(waypoints[-1, 0]), y=float(waypoints[-1, 1]), z=0.0)
        )
        new_pts = []
        for _ in range(extend_by):
            nexts = wp.next(spacing)
            if not nexts:
                break
            wp = nexts[0]
            new_pts.append([wp.transform.location.x, wp.transform.location.y])
        if new_pts:
            waypoints = np.vstack([waypoints, np.array(new_pts)])

    return waypoints


def get_lane_change_waypoints(
    world,
    vehicle,
    direction: str,
    spacing: float = 2.0,
    num_ahead: int = 150,
    blend_steps: int = 20,
) -> np.ndarray | None:
    """Smooth path transitioning to the adjacent lane, or None if unavailable."""
    import carla

    carla_map = world.get_map()
    current_wp = carla_map.get_waypoint(vehicle.get_transform().location)
    target_wp = (
        current_wp.get_left_lane()
        if direction == "left"
        else current_wp.get_right_lane()
    )
    if target_wp is None:
        return None
    if target_wp.lane_type not in {
        carla.LaneType.Driving,
        carla.LaneType.Bidirectional,
    }:
        return None
    wps = [target_wp]
    wp = target_wp
    for _ in range(num_ahead - 1):
        nexts = wp.next(spacing)
        if not nexts:
            break
        wp = nexts[0]
        wps.append(wp)
    if len(wps) < 2:
        return None
    target_pts = np.array(
        [[w.transform.location.x, w.transform.location.y] for w in wps]
    )
    loc = vehicle.get_transform().location
    start = np.array([loc.x, loc.y])
    t = np.linspace(0.0, 1.0, blend_steps)
    s = 3 * t**2 - 2 * t**3  # smooth-step
    blend = np.column_stack(
        [
            start[0] + s * (target_pts[0, 0] - start[0]),
            start[1] + s * (target_pts[0, 1] - start[1]),
        ]
    )
    return np.vstack([blend, target_pts])


# ---------------------------------------------------------------------------
# Debug visualisation
# ---------------------------------------------------------------------------


def visualize_waypoints(
    world,
    waypoints: np.ndarray,
    life_time: float = 120.0,
    arrow_freq: int = 5,
    arrow_len: float = 1.5,
    thickness: float = 0.05,
):
    """Draw red directional arrows along the path in the CARLA debug layer."""
    try:
        import carla
    except ImportError:
        return

    for i in range(0, len(waypoints) - 1, arrow_freq):
        dx = waypoints[i + 1, 0] - waypoints[i, 0]
        dy = waypoints[i + 1, 1] - waypoints[i, 1]
        dist = math.hypot(dx, dy) or 1.0
        ex = waypoints[i, 0] + (dx / dist) * arrow_len
        ey = waypoints[i, 1] + (dy / dist) * arrow_len

        world.debug.draw_arrow(
            carla.Location(x=float(waypoints[i, 0]), y=float(waypoints[i, 1]), z=0.5),
            carla.Location(x=float(ex), y=float(ey), z=0.5),
            thickness=thickness,
            arrow_size=thickness * 2,
            color=carla.Color(255, 0, 0),
            life_time=life_time,
        )
