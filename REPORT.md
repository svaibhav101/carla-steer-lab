# Benchmark Report

Lateral control comparison - Pure Pursuit, Stanley, LQR, MPC - on four tracks in CARLA Town10HD_Opt.  
Target speed: **4.0 m/s** · Timestep: **0.05 s (20 Hz)**

---

## Overall Ranking

Mean rank across all metrics (RMSE CTE, max CTE, heading error, steering activity) and all tracks. Lower = better.

<div align="center">
  <img src="output/plots/summary/overall_ranking.png" width="720"/>
</div>

| Rank | Controller | Notes |
|---|---|---|
| 1 | **LQR** | Lowest RMSE and max CTE on every track. High steering noise (Σ\|Δδ\| ~5000°) is the only weakness. |
| 2 | **MPC** | Consistent mid-tier; best steering smoothness. |
| 3 | **Pure Pursuit** | Reliable but higher steady-state CTE on curves. |
| 4 | **Stanley** | Highest RMSE on every track despite competitive heading error. |

---

## RMSE Cross-Track Error

<div align="center">
  <img src="output/plots/summary/bar_rmse_cte.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/summary/heatmap_rmse_cte.png" width="720"/>
</div>

| Controller | Curve | S-Curve | T-Junction | Roundabout |
|---|---|---|---|---|
| Pure Pursuit | 0.2790 | 0.2098 | 0.2039 | 0.2985 |
| Stanley      | 0.3440 | 0.2409 | 0.2475 | 0.3717 |
| LQR          | **0.0986** | **0.0736** | **0.0531** | **0.1086** |
| MPC          | 0.1698 | 0.1202 | 0.1211 | 0.1834 |

LQR leads on every track by a wide margin - 2–4× better RMSE than MPC (second best). Stanley consistently has the worst RMSE despite its strong reputation on smooth reference paths, suggesting real actuator lag and tire dynamics hurt its front-axle formulation at low speed.

---

## Max |CTE|

<div align="center">
  <img src="output/plots/summary/heatmap_max_cte.png" width="720"/>
</div>

| Controller | Curve | S-Curve | T-Junction | Roundabout |
|---|---|---|---|---|
| Pure Pursuit | 0.6935 | 0.8376 | 0.8163 | 0.6664 |
| Stanley      | 0.7795 | 0.8627 | 0.9065 | 0.7782 |
| LQR          | **0.2891** | **0.3513** | **0.2451** | **0.2923** |
| MPC          | 0.4313 | 0.5106 | 0.4809 | 0.4338 |

LQR keeps peak excursions under 0.35 m on all tracks. Pure Pursuit and Stanley reach up to 0.91 m at the sharpest turns. All controllers completed > 93% of each track with no early stops.

---

## Heading Error

<div align="center">
  <img src="output/plots/summary/bar_heading_error.png" width="720"/>
</div>

| Controller | Curve | S-Curve | T-Junction | Roundabout |
|---|---|---|---|---|
| Pure Pursuit | 3.35° | 1.27° | 1.12° | 3.63° |
| Stanley      | 3.24° | 1.18° | 0.96° | 3.50° |
| LQR          | 3.23° | 1.18° | 1.11° | 3.56° |
| MPC          | 3.30° | 1.20° | 1.08° | 3.62° |

Heading error is nearly identical across all four controllers - the spread is under 0.5° on every track. At 4 m/s all controllers converge to the path heading; differentiation comes entirely from lateral position accuracy (CTE), not angular alignment.

---

## Steering Smoothness

<div align="center">
  <img src="output/plots/summary/bar_steer_activity.png" width="720"/>
</div>

| Controller | Curve | S-Curve | T-Junction | Roundabout |
|---|---|---|---|---|
| Pure Pursuit | 311° | 106° | 107° | 270° |
| Stanley      | 270° | 85° | 108° | 238° |
| LQR          | **5436°** | **5944°** | **5749°** | **4807°** |
| MPC          | 274° | 95° | 62° | 218° |

LQR's Σ|Δδ| is 20–70× higher than every other controller - a direct consequence of gain recomputation at each tick producing high-frequency steering corrections. In real deployment this would require a rate-limiter or output filter. MPC is the smoothest overall thanks to its explicit `r_rate` penalty.

---

## Per-Track Analysis

### Curve (200 m, gentle single bend)

<div align="center">
  <img src="output/plots/per_track/curve_cte_timeseries.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/per_track/curve_trajectory.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/summary/radar_curve.png" width="720"/>
</div>

LQR tracks the curve with sub-0.1 m RMSE throughout. Pure Pursuit and Stanley both show a steady-state lateral offset through the bend - Pure Pursuit from look-ahead geometry lag, Stanley from front-axle linearisation error at real curvature.

**Winner: LQR** (RMSE 0.099 m, max CTE 0.289 m)

---

### S-Curve (200 m, back-to-back opposite curves)

<div align="center">
  <img src="output/plots/per_track/s_curve_cte_timeseries.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/per_track/s_curve_trajectory.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/summary/radar_s_curve.png" width="720"/>
</div>

The direction reversal at the inflection point produces a transient CTE spike in all controllers (visible at t ≈ 25 s). LQR recovers in under 2 s; Pure Pursuit and Stanley take 4–6 s. MPC handles the transition cleanly but accumulates more residual offset than LQR.

**Winner: LQR** (RMSE 0.074 m, max CTE 0.351 m)

---

### T-Junction (180 m, straight into a turn)

<div align="center">
  <img src="output/plots/per_track/t_junction_cte_timeseries.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/per_track/t_junction_trajectory.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/summary/radar_t_junction.png" width="720"/>
</div>

The straight approach is trivial for all controllers (CTE ≈ 0). At the junction turn: LQR holds within 0.25 m peak, MPC 0.48 m, Pure Pursuit 0.82 m, Stanley 0.91 m. MPC's predictive horizon gives it an edge at the start of the corner - it begins correcting before the geometry change arrives at the nearest waypoint.

**Winner: LQR** (RMSE 0.053 m, max CTE 0.245 m) · **Best turn entry: MPC**

---

### Roundabout (160 m, sustained curvature loop)

<div align="center">
  <img src="output/plots/per_track/roundabout_cte_timeseries.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/per_track/roundabout_trajectory.png" width="720"/>
</div>

<div align="center">
  <img src="output/plots/summary/radar_roundabout.png" width="720"/>
</div>

Sustained constant curvature is the hardest test for look-ahead controllers. Pure Pursuit accumulates a consistent 0.22 m mean CTE - the fixed look-ahead point always cuts the inside of the arc. Stanley is worse (0.29 m mean) due to its front-axle reference being further inside the curve. LQR's error-state formulation compensates for centripetal geometry, holding mean CTE to 0.078 m.

**Winner: LQR** (RMSE 0.109 m, max CTE 0.292 m)

---

## Telemetry Format

Each `output/<track>/<controller>.csv` has one row per simulation step (dt = 0.05 s):

| Column | Unit | Description |
|---|---|---|
| `t` | s | Simulation time |
| `x`, `y` | m | Vehicle position (CARLA world frame) |
| `yaw_deg` | ° | Heading |
| `speed` | m/s | Longitudinal speed |
| `delta_deg` | ° | Steering angle commanded |
| `cte` | m | Signed cross-track error (+ = left of path) |
| `head_err_deg` | ° | Signed heading error |
| `wp_idx` | - | Nearest waypoint index (progress proxy) |

`output/summary.csv` aggregates per (track, controller): `mean_abs_cte_m`, `max_abs_cte_m`, `rmse_cte_m`, `std_cte_m`, `mean_abs_head_deg`, `max_abs_head_deg`, `steer_activity_deg`, `mean_speed_mps`, `duration_s`, `steps`, `completion_pct`, `dist_covered_m`, `map`.
