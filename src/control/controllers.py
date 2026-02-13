#!/usr/bin/env python3
"""Lateral controllers: Pure Pursuit, Stanley, LQR, MPC + longitudinal PID."""

from __future__ import annotations

import math
import logging
import numpy as np
import cvxpy as cp
from scipy.linalg import solve_continuous_are


from src.control.utils import (
    normalize_angle,
    find_nearest_waypoint,
    get_path_heading,
    get_path_curvature,
    compute_cross_track_error,
)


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
# LQR
# ---------------------------------------------------------------------------


class LQRController:
    """Continuous-time LQR on a 4-state lateral error model with gain scheduling."""

    def __init__(self, params: dict, Q=None, R=None, vx_nominal: float = 10.0):
        self.params = params
        self.vx = max(float(vx_nominal), 1.0)
        self.Q = np.diag(Q) if Q is not None else np.diag([2.0, 0.5, 2.0, 0.5])
        self.R = np.atleast_2d(R) if R is not None else np.array([[0.5]])
        self._update_thresh = float(params.get("gain_update_threshold", 2.0))
        self.K = self._compute_gains()

    def _compute_gains(self) -> np.ndarray:
        m, Iz = self.params["mass"], self.params["Iz"]
        Lf, Lr = self.params["Lf"], self.params["Lr"]
        Cf, Cr = self.params["Cf"], self.params["Cr"]
        vx = self.vx

        A = np.array(
            [
                [0, 1, 0, 0],
                [
                    0,
                    -(Cf + Cr) / (m * vx),
                    (Cf + Cr) / m,
                    (Lr * Cr - Lf * Cf) / (m * vx),
                ],
                [0, 0, 0, 1],
                [
                    0,
                    (Lr * Cr - Lf * Cf) / (Iz * vx),
                    (Lf * Cf - Lr * Cr) / Iz,
                    -(Lf**2 * Cf + Lr**2 * Cr) / (Iz * vx),
                ],
            ]
        )
        B = np.array([[0], [Cf / m], [0], [Lf * Cf / Iz]])

        try:
            P = solve_continuous_are(A, B, self.Q, self.R)
            return (np.linalg.inv(self.R) @ B.T @ P).flatten()
        except Exception:
            return np.array([0.5, 0.1, 1.0, 0.1])

    def update_speed(self, vx: float):
        vx = max(vx, 1.0)
        if abs(vx - self.vx) > self._update_thresh:
            self.vx = vx
            self.K = self._compute_gains()

    def compute_error_state(self, state: dict, waypoints: np.ndarray) -> np.ndarray:
        e_y, idx = compute_cross_track_error(state["x"], state["y"], waypoints)
        path_yaw = get_path_heading(waypoints, idx)
        e_theta = normalize_angle(state["yaw"] - path_yaw)
        vx = max(state["vx"], 1.0)
        e_y_dot = state["vy"] + vx * math.sin(e_theta)
        kappa = get_path_curvature(waypoints, idx)
        e_theta_dot = state["yaw_rate"] - kappa * vx
        return np.array([e_y, e_y_dot, e_theta, e_theta_dot])

    def get_control(self, error_state: np.ndarray) -> float:
        return float(-self.K @ error_state)


# ---------------------------------------------------------------------------
# MPC
# ---------------------------------------------------------------------------


class MPCController:
    """
    Receding-horizon QP lateral controller.

    State: [lateral_error, heading_error]
    Input: steering angle (rad)
    Dynamics: linearized kinematic bicycle model, discretized at dt.
    Solver: CVXPY with OSQP backend (fallback to SCS).
    """

    def __init__(
        self,
        wheelbase: float = 2.875,
        horizon: int = 10,
        dt: float = 0.1,
        q_lat: float = 3.0,
        q_head: float = 1.0,
        r_steer: float = 0.5,
        r_rate: float = 10.0,
        max_steer_rad: float = math.radians(70),
    ):
        self.L = wheelbase
        self.N = horizon
        self.dt = dt
        self.Q = np.diag([q_lat, q_head])
        self.r_steer = r_steer
        self.r_rate = r_rate
        self.max_steer = max_steer_rad
        self._prev_steer = 0.0

    def get_control(self, state: dict, waypoints: np.ndarray) -> float:
        v = max(state["v"], 0.5)
        e_y, idx = compute_cross_track_error(state["x"], state["y"], waypoints)
        e_psi = normalize_angle(state["yaw"] - get_path_heading(waypoints, idx))
        x_init = np.array([e_y, e_psi])

        dt, L, N = self.dt, self.L, self.N
        A = np.array([[1.0, v * dt], [0.0, 1.0]])
        B = np.array([[0.5 * dt * dt * v * v / L], [dt * v / L]])

        x_var = cp.Variable((2, N + 1))
        u_var = cp.Variable((1, N))

        cost = 0.0
        constraints = [x_var[:, 0] == x_init]

        for k in range(N):
            cost += cp.quad_form(x_var[:, k], self.Q)
            cost += self.r_steer * cp.sum_squares(u_var[:, k])
            prev = self._prev_steer if k == 0 else u_var[0, k - 1]
            cost += self.r_rate * cp.sum_squares(u_var[:, k] - prev)
            constraints.append(x_var[:, k + 1] == A @ x_var[:, k] + B @ u_var[:, k])
            constraints.append(cp.abs(u_var[:, k]) <= self.max_steer)

        cost += 5.0 * cp.quad_form(x_var[:, N], self.Q)

        prob = cp.Problem(cp.Minimize(cost), constraints)
        try:
            prob.solve(solver=cp.OSQP, verbose=False, warm_starting=True)
        except cp.SolverError:
            try:
                prob.solve(solver=cp.SCS, verbose=False)
            except cp.SolverError:
                logging.warning("MPC: both solvers failed, holding last steer")
                return float(self._prev_steer)

        if u_var.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
            logging.warning("MPC: solver status=%s, holding last steer", prob.status)
            return float(self._prev_steer)

        steer = float(np.clip(u_var.value[0, 0], -self.max_steer, self.max_steer))
        self._prev_steer = steer
        return steer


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
