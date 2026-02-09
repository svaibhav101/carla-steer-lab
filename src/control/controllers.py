#!/usr/bin/env python3
"""Lateral controllers: Pure Pursuit, Stanley, LQR, MPC + longitudinal PID."""

from __future__ import annotations

import math
import numpy as np

from src.control.utils import normalize_angle, find_nearest_waypoint, get_path_heading


# ---------------------------------------------------------------------------
# Pure Pursuit
# ---------------------------------------------------------------------------


class PurePursuitController:
    """Geometric look-ahead lateral controller."""

    def __init__(self, wheelbase: float = 2.875, k: float = 0.5, Ld_min: float = 4.0):
        self.L = wheelbase
        self.k = k
        self.Ld_min = Ld_min

    def _lookahead_point(
        self, x: float, y: float, waypoints: np.ndarray, Ld: float
    ) -> np.ndarray:
        nearest_idx, _ = find_nearest_waypoint(x, y, waypoints)
        ahead = waypoints[nearest_idx:]
        dists = np.hypot(ahead[:, 0] - x, ahead[:, 1] - y)
        beyond = np.where(dists >= Ld)[0]
        return ahead[beyond[0]] if len(beyond) else ahead[-1]

    def get_control(self, state: dict, waypoints: np.ndarray) -> float:
        x, y, yaw = state["x"], state["y"], state["yaw"]
        v = max(state["v"], 1.0)
        Ld = self.k * v + self.Ld_min

        goal = self._lookahead_point(x, y, waypoints, Ld)
        alpha = normalize_angle(math.atan2(goal[1] - y, goal[0] - x) - yaw)
        return float(math.atan2(2.0 * self.L * math.sin(alpha), Ld))


# ---------------------------------------------------------------------------
# Stanley
# ---------------------------------------------------------------------------


class StanleyController:
    """Front-axle heading + cross-track error controller."""

    def __init__(self, wheelbase: float = 2.875, k: float = 2.5, k_soft: float = 1.0):
        self.L = wheelbase
        self.k = k
        self.k_soft = k_soft

    def get_control(self, state: dict, waypoints: np.ndarray) -> float:
        x, y, yaw = state["x"], state["y"], state["yaw"]
        v = state["v"]

        # Front-axle position
        fx = x + self.L * math.cos(yaw)
        fy = y + self.L * math.sin(yaw)

        idx, _ = find_nearest_waypoint(fx, fy, waypoints)
        path_yaw = get_path_heading(waypoints, idx)
        head_err = normalize_angle(path_yaw - yaw)

        ph_cos = math.cos(path_yaw)
        ph_sin = math.sin(path_yaw)
        dx = fx - waypoints[idx, 0]
        dy = fy - waypoints[idx, 1]
        cte = ph_cos * dy - ph_sin * dx

        return float(head_err - math.atan2(self.k * cte, v + self.k_soft))


# ---------------------------------------------------------------------------
# Longitudinal PID
# ---------------------------------------------------------------------------


class PIDSpeedController:
    def __init__(
        self,
        Kp: float = 1.0,
        Ki: float = 0.1,
        Kd: float = 0.05,
        dt: float = 0.05,
        integral_max: float = 10.0,
    ):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.dt = dt
        self.integral_max = integral_max
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0

    def get_control(
        self, current_speed: float, target_speed: float
    ) -> tuple[float, float]:
        error = target_speed - current_speed
        self._integral = float(
            np.clip(
                self._integral + error * self.dt, -self.integral_max, self.integral_max
            )
        )
        deriv = (error - self._prev_error) / self.dt
        self._prev_error = error
        output = self.Kp * error + self.Ki * self._integral + self.Kd * deriv

        if output >= 0:
            return float(np.clip(output, 0.0, 1.0)), 0.0
        return 0.0, float(np.clip(-output, 0.0, 1.0))
