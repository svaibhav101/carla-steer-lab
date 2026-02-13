#!/usr/bin/env python3
"""
Lateral Control Benchmark - CARLA
==================================
Runs Pure Pursuit, Stanley, LQR, and MPC on tracks discovered from the CARLA
map topology using real vehicle physics (synchronous mode).

Outputs
-------
  output/<track>/<controller>.csv    per-step telemetry
  output/summary.csv                 aggregate metrics

Usage
-----
  python -m src.benchmark.run_benchmark
  python -m src.benchmark.run_benchmark --speed 6.0 --tracks curve roundabout
"""

from __future__ import annotations

import argparse
import csv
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
    compute_cross_track_error,
    get_path_heading,
    normalize_angle,
    find_nearest_waypoint,
    visualize_waypoints,
)
from src.benchmark.carla_tracks import CarlaTrackBuilder, waypoints_to_xy

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
RESULTS_DIR = os.path.join(_ROOT, "output")
CONFIG_PATH = os.path.join(_ROOT, "config", "config.yaml")

WARMUP_TICKS = 40
MAX_TICKS = 8000
MAX_CTE = 12.0
MAX_STEER = math.radians(70.0)
TRACK_CHOICES = ["straight", "curve", "s_curve", "t_junction", "roundabout", "highway"]


def _build_controllers(cfg: dict, target_speed: float) -> dict:
    pp = cfg["pure_pursuit"]
    st = cfg["stanley"]
    lqr = cfg["lqr"]
    mpc = cfg["mpc"]
    return {
        "Pure Pursuit": PurePursuitController(
            wheelbase=pp["wheelbase"], k=pp["k"], Ld_min=pp["Ld_min"]
        ),
        "Stanley": StanleyController(
            wheelbase=st["wheelbase"], k=st["k"], k_soft=st["k_soft"]
        ),
        "LQR": LQRController(
            params={
                k: lqr[k]
                for k in ("mass", "Iz", "Lf", "Lr", "Cf", "Cr", "gain_update_threshold")
            },
            Q=lqr["Q"],
            R=np.array([[lqr["R"]]]),
            vx_nominal=target_speed,
        ),
        "MPC": MPCController(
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


def _build_speed_ctrl(cfg: dict, dt: float) -> PIDSpeedController:
    pid = cfg["speed_pid"]
    return PIDSpeedController(
        Kp=pid["Kp"],
        Ki=pid["Ki"],
        Kd=pid["Kd"],
        dt=dt,
        integral_max=pid["integral_max"],
    )


def _run(
    world,
    vehicle,
    ctrl_name: str,
    controller,
    speed_ctrl: PIDSpeedController,
    waypoints: np.ndarray,
    target_speed: float,
    dt: float,
) -> list[dict]:
    records: list[dict] = []
    t = 0.0
    last_wp_idx = 0
    speed_ctrl.reset()

    for _ in range(WARMUP_TICKS):
        vehicle.apply_control(carla.VehicleControl(throttle=0.3, steer=0.0, brake=0.0))
        world.tick()

    for _ in range(MAX_TICKS):
        if isinstance(controller, LQRController):
            state = get_dynamic_state(vehicle)
            controller.update_speed(max(state["vx"], 1.0))
            err = controller.compute_error_state(state, waypoints)
            delta = controller.get_control(err)
            cte = float(err[0])
            head_err = float(err[2])
        else:
            state = get_vehicle_state(vehicle)
            delta = controller.get_control(state, waypoints)
            cte, ni = compute_cross_track_error(state["x"], state["y"], waypoints)
            head_err = normalize_angle(state["yaw"] - get_path_heading(waypoints, ni))

        speed = state["v"]
        delta = float(np.clip(delta, -MAX_STEER, MAX_STEER))
        throttle, brake = speed_ctrl.get_control(speed, target_speed)

        vehicle.apply_control(
            carla.VehicleControl(
                steer=float(delta / MAX_STEER),
                throttle=float(throttle),
                brake=float(brake),
            )
        )
        world.tick()

        post = get_vehicle_state(vehicle)
        nearest_idx, _ = find_nearest_waypoint(post["x"], post["y"], waypoints)
        last_wp_idx = max(last_wp_idx, nearest_idx)

        records.append(
            {
                "t": round(t, 4),
                "x": round(post["x"], 4),
                "y": round(post["y"], 4),
                "yaw_deg": round(math.degrees(post["yaw"]), 4),
                "speed": round(speed, 4),
                "delta_deg": round(math.degrees(delta), 4),
                "cte": round(cte, 6),
                "head_err_deg": round(math.degrees(head_err), 4),
                "wp_idx": last_wp_idx,
            }
        )

        if abs(cte) > MAX_CTE:
            print(f"  [{ctrl_name}] EARLY STOP  CTE={cte:.2f} m  t={t:.1f}s")
            break
        if last_wp_idx >= len(waypoints) - 5:
            break

        t += dt

    return records


def _metrics(records: list[dict], track_length_m: float) -> dict:
    if not records:
        return {}
    ctes = [r["cte"] for r in records]
    heads = [r["head_err_deg"] for r in records]
    deltas = [r["delta_deg"] for r in records]
    speeds = [r["speed"] for r in records]

    steer_activity = sum(abs(deltas[i] - deltas[i - 1]) for i in range(1, len(deltas)))
    dist_covered = min(max(r["wp_idx"] for r in records) * 2.0, track_length_m)

    return {
        "mean_abs_cte_m": round(float(np.mean([abs(c) for c in ctes])), 4),
        "max_abs_cte_m": round(float(np.max([abs(c) for c in ctes])), 4),
        "rmse_cte_m": round(float(np.sqrt(np.mean(np.array(ctes) ** 2))), 4),
        "std_cte_m": round(float(np.std(ctes)), 4),
        "mean_abs_head_deg": round(float(np.mean([abs(h) for h in heads])), 4),
        "max_abs_head_deg": round(float(np.max([abs(h) for h in heads])), 4),
        "steer_activity_deg": round(steer_activity, 4),
        "mean_speed_mps": round(float(np.mean(speeds)), 4),
        "duration_s": round(records[-1]["t"] - records[0]["t"], 2),
        "steps": len(records),
        "completion_pct": round(100.0 * dist_covered / track_length_m, 1),
        "dist_covered_m": round(dist_covered, 1),
    }


def _save_csv(path: str, rows: list[dict]):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Lateral Control Benchmark (CARLA)")
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--speed", type=float, default=None, help="Target speed m/s")
    ap.add_argument(
        "--tracks",
        nargs="+",
        choices=TRACK_CHOICES,
        default=None,
        help="Tracks to run (default: all available)",
    )
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    sim_cfg = cfg["simulation"]
    veh_cfg = cfg["vehicle"]
    path_cfg = cfg.get("path", {})

    host = args.host or sim_cfg["host"]
    port = args.port or sim_cfg["port"]
    dt = sim_cfg["timestep"]
    target_speed = args.speed or veh_cfg["target_speed"]

    print(f"\n{'=' * 50}")
    print(f"  CARLA Lateral Control Benchmark")
    print(f"  host={host}:{port}   speed={target_speed} m/s")
    print(f"{'=' * 50}")

    client = carla.Client(host, port)
    client.set_timeout(sim_cfg["timeout"])
    world = client.get_world()

    orig = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = dt
    world.apply_settings(s)
    client.get_trafficmanager().set_synchronous_mode(True)

    map_name = world.get_map().name
    print(f"\n[Map] {map_name}")

    print("[Tracks] Scanning map topology ...")
    all_tracks = CarlaTrackBuilder(world).all_tracks(names=args.tracks)
    if not all_tracks:
        print("[Error] No tracks found. Aborting.")
        world.apply_settings(orig)
        return
    print(f"[Tracks] Found: {list(all_tracks.keys())}\n")

    summary_rows: list[dict] = []
    vehicle = None

    try:
        for track_name, track_wps in all_tracks.items():
            xy = waypoints_to_xy(track_wps)
            track_length_m = len(track_wps) * 2.0

            print(
                f"\n[Track: {track_name}]  {len(track_wps)} waypoints  (~{track_length_m:.0f} m)"
            )

            visualize_waypoints(
                world,
                xy,
                life_time=path_cfg.get("visualization_life", 120.0),
                arrow_freq=path_cfg.get("arrow_freq", 5),
                arrow_len=path_cfg.get("arrow_len", 1.5),
                thickness=path_cfg.get("arrow_thickness", 0.05),
            )

            controllers = _build_controllers(cfg, target_speed)

            for ctrl_name, ctrl in controllers.items():
                if vehicle is not None and vehicle.is_alive:
                    vehicle.destroy()
                    world.tick()

                bp = world.get_blueprint_library().filter(veh_cfg["blueprint"])[0]
                bp.set_attribute("role_name", "benchmark")
                tf = track_wps[0].transform
                tf.location.z += 0.3
                vehicle = world.try_spawn_actor(bp, tf)

                if vehicle is None:
                    print(f"  [{ctrl_name}] SKIP - spawn failed")
                    continue
                world.tick()

                speed_ctrl = _build_speed_ctrl(cfg, dt)

                t0 = time.perf_counter()
                records = _run(
                    world=world,
                    vehicle=vehicle,
                    ctrl_name=ctrl_name,
                    controller=ctrl,
                    speed_ctrl=speed_ctrl,
                    waypoints=xy,
                    target_speed=target_speed,
                    dt=dt,
                )
                wall = time.perf_counter() - t0
                m = _metrics(records, track_length_m)

                print(
                    f"  {ctrl_name:<14s}  "
                    f"RMSE={m.get('rmse_cte_m', 0):.4f} m  "
                    f"maxCTE={m.get('max_abs_cte_m', 0):.4f} m  "
                    f"done={m.get('completion_pct', 0):.0f}%  "
                    f"({wall:.1f}s)"
                )

                _save_csv(
                    os.path.join(
                        RESULTS_DIR,
                        track_name,
                        ctrl_name.lower().replace(" ", "_") + ".csv",
                    ),
                    records,
                )

                row = {
                    "track": track_name,
                    "controller": ctrl_name,
                    "target_speed_mps": target_speed,
                    "map": map_name,
                }
                row.update(m)
                summary_rows.append(row)

    except KeyboardInterrupt:
        print("\n[Interrupted]")
    finally:
        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()
        world.apply_settings(orig)
        print("[CARLA] Settings restored.")
    _save_csv(os.path.join(RESULTS_DIR, "summary.csv"), summary_rows)

    print(f"\n[Done]  output -> {RESULTS_DIR}\n")


if __name__ == "__main__":
    main()
