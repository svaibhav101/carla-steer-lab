"""
CARLA Lateral Control Lab - Interactive Runner
===============================================
Run Pure Pursuit, Stanley, LQR, or MPC in a CARLA world with a live HUD.

Usage
-----
  python -m src.control.main
  python -m src.control.main --controller stanley
  python -m src.control.main --host localhost --port 2000

Keys
----
  1  Pure Pursuit   2  Stanley   3  LQR   4  MPC
  Q  Toggle HUD     ESC  Quit
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import yaml

try:
    import carla
except ImportError:
    raise SystemExit(
        "carla package not found - add the CARLA Python API to PYTHONPATH."
    )

from src.control.controllers import (
    PurePursuitController,
    StanleyController,
    LQRController,
    MPCController,
    PIDSpeedController,
)
from src.control.utils import (
    get_vehicle_state,
    get_dynamic_state,
    generate_waypoints,
    extend_waypoints,
    visualize_waypoints,
    compute_cross_track_error,
    get_path_heading,
    normalize_angle,
)
from src.control.display import PygameDisplay

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
CONFIG_PATH = os.path.join(_ROOT, "config", "config.yaml")

MAX_STEER = math.radians(70.0)

CTRL_DISPLAY = {
    "pure_pursuit": "Pure Pursuit",
    "stanley": "Stanley",
    "lqr": "LQR",
    "mpc": "MPC",
}


class ControllerManager:
    def __init__(self, cfg: dict, target_speed: float):
        pp = cfg["pure_pursuit"]
        st = cfg["stanley"]
        lqr = cfg["lqr"]
        mpc = cfg["mpc"]
        pid = cfg["speed_pid"]
        dt = cfg["simulation"]["timestep"]

        self._controllers = {
            "pure_pursuit": PurePursuitController(
                wheelbase=pp["wheelbase"], k=pp["k"], Ld_min=pp["Ld_min"]
            ),
            "stanley": StanleyController(
                wheelbase=st["wheelbase"], k=st["k"], k_soft=st["k_soft"]
            ),
            "lqr": LQRController(
                params={
                    k: lqr[k]
                    for k in (
                        "mass",
                        "Iz",
                        "Lf",
                        "Lr",
                        "Cf",
                        "Cr",
                        "gain_update_threshold",
                    )
                },
                Q=lqr["Q"],
                R=np.array([[lqr["R"]]]),
                vx_nominal=target_speed,
            ),
            "mpc": MPCController(
                wheelbase=mpc["wheelbase"],
                horizon=mpc["horizon"],
                dt=mpc["dt"],
                q_lat=mpc["q_lat"],
                q_head=mpc["q_head"],
                r_steer=mpc["r_steer"],
                r_rate=mpc["r_rate"],
                max_steer_rad=mpc["max_steer_rad"],
            ),
        }
        self._speed_ctrl = PIDSpeedController(
            Kp=pid["Kp"],
            Ki=pid["Ki"],
            Kd=pid["Kd"],
            dt=dt,
            integral_max=pid["integral_max"],
        )
        self.active = cfg["controller"]["default"]
        self._target_speed = target_speed

    @property
    def display_name(self) -> str:
        return CTRL_DISPLAY.get(self.active, self.active)

    def switch(self, name: str):
        if name in self._controllers and name != self.active:
            self.active = name
            self._speed_ctrl.reset()
            print(f"[Controller] -> {self.display_name}")

    def compute(self, vehicle, waypoints: np.ndarray) -> tuple:
        """Returns (steer_norm, throttle, brake, cte, head_err, speed, delta_rad)."""
        if self.active == "lqr":
            state = get_dynamic_state(vehicle)
            ctrl = self._controllers["lqr"]
            ctrl.update_speed(state["vx"])
            err = ctrl.compute_error_state(state, waypoints)
            delta = ctrl.get_control(err)
            cte = float(err[0])
            head_err = float(err[2])
            speed = state["v"]
        else:
            state = get_vehicle_state(vehicle)
            delta = self._controllers[self.active].get_control(state, waypoints)
            cte, idx = compute_cross_track_error(state["x"], state["y"], waypoints)
            head_err = normalize_angle(state["yaw"] - get_path_heading(waypoints, idx))
            speed = state["v"]

        delta = float(np.clip(delta, -MAX_STEER, MAX_STEER))
        steer_norm = delta / MAX_STEER
        throttle, brake = self._speed_ctrl.get_control(speed, self._target_speed)

        return steer_norm, throttle, brake, cte, head_err, speed, delta


def run(cfg: dict, initial_controller: str | None = None):
    sim_cfg = cfg["simulation"]
    veh_cfg = cfg["vehicle"]
    path_cfg = cfg["path"]
    disp_cfg = cfg["display"]

    if initial_controller:
        cfg["controller"]["default"] = initial_controller

    client = carla.Client(sim_cfg["host"], sim_cfg["port"])
    client.set_timeout(sim_cfg["timeout"])
    world = client.get_world()

    orig = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = sim_cfg["timestep"]
    world.apply_settings(s)
    client.get_trafficmanager().set_synchronous_mode(True)

    vehicle = None
    display = None
    try:
        bp = world.get_blueprint_library().filter(veh_cfg["blueprint"])[0]
        bp.set_attribute("role_name", "lateral_control_lab")
        vehicle = world.spawn_actor(
            bp, world.get_map().get_spawn_points()[veh_cfg["spawn_point"]]
        )
        world.tick()

        waypoints = generate_waypoints(
            world,
            vehicle,
            num_waypoints=path_cfg["num_waypoints"],
            spacing=path_cfg["waypoints_spacing"],
        )
        print(f"[Path] {len(waypoints)} waypoints generated.")

        ctrl_mgr = ControllerManager(cfg, veh_cfg["target_speed"])
        print(f"[Controller] Starting with {ctrl_mgr.display_name}")

        display = PygameDisplay(width=disp_cfg["width"], height=disp_cfg["height"])
        display.show_hud = disp_cfg["show_hud"]
        display.setup_camera(
            world,
            vehicle,
            camera_x=disp_cfg["camera_x"],
            camera_z=disp_cfg["camera_z"],
            camera_pitch=disp_cfg["camera_pitch"],
        )

        t0 = time.time()
        frame = 0

        while display.running and (time.time() - t0) < sim_cfg["duration"]:
            if not display.process_events():
                break

            if display.controller_switch:
                ctrl_mgr.switch(display.controller_switch)

            world.tick()

            loc = vehicle.get_transform().location
            waypoints = extend_waypoints(
                world, waypoints, loc.x, loc.y, spacing=path_cfg["waypoints_spacing"]
            )
            visualize_waypoints(world, waypoints, life_time=0.2)

            steer, throttle, brake, cte, head_err, speed, delta = ctrl_mgr.compute(
                vehicle, waypoints
            )
            vehicle.apply_control(
                carla.VehicleControl(
                    steer=float(steer),
                    throttle=float(throttle),
                    brake=float(brake),
                )
            )

            display.update_hud(
                controller_name=ctrl_mgr.display_name,
                speed=speed,
                steering=delta,
                throttle=throttle,
                cte=cte,
                head_err=head_err,
            )
            display.render(fps=disp_cfg["fps"])

            if frame % 100 == 0:
                print(
                    f"[{ctrl_mgr.display_name:12s}]  "
                    f"spd={speed * 3.6:5.1f} km/h  "
                    f"steer={math.degrees(delta):+6.1f}°  "
                    f"CTE={cte:+.3f} m"
                )
            frame += 1

    except KeyboardInterrupt:
        print("\n[Interrupted]")
    finally:
        if display is not None:
            display.destroy()
        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()
        world.apply_settings(orig)
        print("[Done] CARLA settings restored.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CARLA Lateral Control Lab")
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument(
        "--controller", choices=["pure_pursuit", "stanley", "lqr", "mpc"], default=None
    )
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.host:
        cfg["simulation"]["host"] = args.host
    if args.port:
        cfg["simulation"]["port"] = args.port
    run(cfg, initial_controller=args.controller)
