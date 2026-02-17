# CARLA Steer Lab

Benchmarking lateral control algorithms - **Pure Pursuit, Stanley, LQR, MPC** - in **CARLA** with real vehicle physics (synchronous mode, Tesla Model 3 blueprint), plus a live interactive runner with a pygame HUD.

Map: **Town10HD_Opt** · Target speed: **14.0 km/h** · Timestep: **0.05 s (20 Hz)**

Results and analysis: [REPORT.md](REPORT.md)

---

## Project Structure

```
carla-steer-lab/
├── config/
│   └── config.yaml                  # vehicle, controller, and sim parameters
├── src/
│   ├── control/
│   │   ├── controllers.py           # PP, Stanley, LQR, MPC, PID speed controller
│   │   ├── utils.py                 # geometry helpers, CARLA state extraction
│   │   ├── display.py               # pygame HUD
│   │   └── main.py                  # live CARLA runner
│   └── benchmark/
│       ├── carla_tracks.py          # track discovery from CARLA map topology
│       ├── run_benchmark.py         # runs all controllers × tracks -> CSVs
│       └── plot_results.py          # generates plots from CSVs
└── output/
    ├── <track>/
    │   └── <controller>.csv         # per-step telemetry
    └── plots/
        ├── per_track/               # CTE time-series, trajectory, heading, steering, histogram
        └── summary/                 # bar charts, heatmaps, radar charts, overall ranking
```

---

## Controllers

| Controller | Method | Key parameters |
|---|---|---|
| **Pure Pursuit** | Geometric look-ahead | `k=0.5`, `Ld_min=4.0 m` |
| **Stanley** | Front-axle CTE + heading | `k=2.5`, `k_soft=1.0` |
| **LQR** | Continuous-time optimal, gain-scheduled via CARE | `Q=[2,0.5,2,0.5]`, `R=0.5` |
| **MPC** | Kinematic brute-force search, N=10 horizon | `q_lat=3.0`, `q_head=1.0`, `r_steer=0.1`, `r_rate=0.5` |

All share a PID longitudinal controller (`Kp=1.0`, `Ki=0.1`, `Kd=0.05`).

---

## Tracks

Tracks are discovered automatically from the CARLA map topology at runtime. On Town10HD the following four were found:

| Track | Waypoints | Approx length | Description |
|---|---|---|---|
| **Curve** | 100 | 200 m | Gentle single-direction curve |
| **S-Curve** | 100 | 200 m | Back-to-back opposite curves |
| **T-Junction** | 90 | 180 m | Straight approach into a junction turn |
| **Roundabout** | 80 | 160 m | Consistently curved loop |

Tracks unavailable in the loaded map are skipped gracefully.

---

## Usage

### Benchmark

```bash
# Requires CARLA server running on localhost:2000
python -m src.benchmark.run_benchmark

# Custom speed or specific tracks
python -m src.benchmark.run_benchmark --speed 8.0 --tracks curve s_curve roundabout

# Different host/port
python -m src.benchmark.run_benchmark --host 192.168.1.10 --port 2000

# Generate plots from existing CSVs
python -m src.benchmark.plot_results
```

### Live runner

```bash
python -m src.control.main --controller stanley

# Keys: 1 Pure Pursuit  2 Stanley  3 LQR  4 MPC  Q HUD  ESC Quit
```

All tunable parameters live in `config/config.yaml` - vehicle blueprint, spawn point, target speed, waypoint spacing, and per-controller gains.

---

## Dependencies

```
carla 0.9.16
numpy
scipy
pygame
matplotlib
```

---


## License

`CARLA-Steer-Lab` is made available under the MIT License. For more details, see [LICENSE](./LICENSE)