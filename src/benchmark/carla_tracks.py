#!/usr/bin/env python3
"""
CARLA map-based track discovery.

CarlaTrackBuilder queries the live map topology to find road segments matching
six track archetypes. Each builder method returns list[carla.Waypoint]; call
waypoints_to_xy() to get the (N, 2) numpy array used by the controllers.

Tracks
------
straight    Long straight segment  (~200 m)
curve       Gentle single-direction curve  (~200 m)
s_curve     Back-to-back opposite curves  (~200 m)
t_junction  Straight approach into a junction turn  (~180 m)
roundabout  Sustained same-direction curvature loop  (~160 m)
highway     Long high-speed straight  (~300 m)

Tracks whose topology does not exist in the loaded map are skipped silently.
"""

from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _follow(wp, n: int, spacing: float = 2.0) -> list:
    """Walk a lane forward for n steps and return the waypoint list."""
    wps = [wp]
    for _ in range(n - 1):
        nexts = wp.next(spacing)
        if not nexts:
            break
        wp = nexts[0]
        wps.append(wp)
    return wps


def _curvature(wps: list, i: int) -> float:
    """Finite-difference signed curvature at index i."""
    i = max(1, min(i, len(wps) - 2))
    x1, y1 = wps[i - 1].transform.location.x, wps[i - 1].transform.location.y
    x2, y2 = wps[i].transform.location.x, wps[i].transform.location.y
    x3, y3 = wps[i + 1].transform.location.x, wps[i + 1].transform.location.y
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x3 - x2, y3 - y2
    cross = dx1 * dy2 - dy1 * dx2
    denom = (math.hypot(dx1, dy1) * math.hypot(dx2, dy2)) or 1e-6
    return cross / denom


def _curvature_profile(wps: list) -> list[float]:
    return [_curvature(wps, i) for i in range(len(wps))]


def _classify(curvs: list[float], threshold: float = 0.005) -> str:
    """'straight', 'left', or 'right'."""
    mean_abs = float(np.mean([abs(c) for c in curvs]))
    mean_signed = float(np.mean(curvs))
    if mean_abs < threshold:
        return "straight"
    return "left" if mean_signed > 0 else "right"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


class CarlaTrackBuilder:
    SPACING = 2.0

    def __init__(self, world):
        self._map = world.get_map()
        self._topology = None
        self._spawns = None

    def _get_topology(self):
        if self._topology is None:
            self._topology = self._map.get_topology()
        return self._topology

    def _spawn_wps(self) -> list:
        if self._spawns is None:
            pts = self._map.get_spawn_points()
            self._spawns = [
                w for p in pts if (w := self._map.get_waypoint(p.location)) is not None
            ]
        return self._spawns

    # ------------------------------------------------------------------
    # Track generators
    # ------------------------------------------------------------------

    def straight(self, length: int = 100) -> list:
        """Longest straight segment of at least `length` waypoints."""
        best: list = []
        for wp0 in self._spawn_wps():
            seg = _follow(wp0, length + 50, self.SPACING)
            curvs = _curvature_profile(seg[:length])
            if (
                len(seg) >= length
                and _classify(curvs) == "straight"
                and len(seg) > len(best)
            ):
                best = seg
        return best[:length]

    def curve(self, length: int = 100) -> list:
        """Moderately curved segment (neither too sharp nor too flat)."""
        best: list = []
        for wp0 in self._spawn_wps():
            seg = _follow(wp0, length + 20, self.SPACING)
            if len(seg) < length:
                continue
            curvs = _curvature_profile(seg[:length])
            kind = _classify(curvs)
            mean_abs = float(np.mean([abs(c) for c in curvs]))
            if kind != "straight" and 0.003 < mean_abs < 0.06 and len(seg) > len(best):
                best = seg
        return best[:length]

    def s_curve(self, length: int = 100) -> list:
        """Two consecutive curves in opposite directions."""
        for wp0 in self._spawn_wps():
            seg = _follow(wp0, length + 60, self.SPACING)
            if len(seg) < length:
                continue
            half = len(seg) // 2
            k1 = _classify(_curvature_profile(seg[:half]))
            k2 = _classify(_curvature_profile(seg[half:]))
            if k1 in ("left", "right") and k2 in ("left", "right") and k1 != k2:
                return seg[:length]
        return []

    def t_junction(self, approach: int = 50) -> list:
        """Straight approach leading into a junction turn."""
        for wp_start, _ in self._get_topology():
            if wp_start.is_junction:
                continue
            seg = _follow(wp_start, approach + 10, self.SPACING)
            if len(seg) < approach:
                continue
            if _classify(_curvature_profile(seg[:approach])) != "straight":
                continue
            turn = _follow(seg[-1], 40, self.SPACING)
            combined = seg[:approach] + turn
            if len(combined) >= approach + 10:
                return combined
        return []

    def roundabout(self, length: int = 80) -> list:
        """Sustained, consistent same-direction curvature."""
        for wp0 in self._spawn_wps():
            seg = _follow(wp0, length + 40, self.SPACING)
            if len(seg) < length:
                continue
            curvs = _curvature_profile(seg[:length])
            mean_abs = float(np.mean([abs(c) for c in curvs]))
            signed = float(np.mean(curvs))
            if mean_abs > 0.02 and abs(signed) > 0.015:
                return seg[:length]
        return []

    def highway(self, length: int = 150) -> list:
        """Long straight, typically a motorway."""
        best: list = []
        for wp0 in self._spawn_wps():
            seg = _follow(wp0, length + 60, self.SPACING)
            curvs = _curvature_profile(seg[:length])
            if (
                len(seg) >= length
                and _classify(curvs) == "straight"
                and len(seg) > len(best)
            ):
                best = seg
        # Prefer longer than straight() - same logic but different min length
        return best[:length]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def all_tracks(self, names: list[str] | None = None) -> dict[str, list]:
        """Return {track_name: waypoint_list} for all available tracks."""
        builders = {
            "straight": self.straight,
            "curve": self.curve,
            "s_curve": self.s_curve,
            "t_junction": self.t_junction,
            "roundabout": self.roundabout,
            "highway": self.highway,
        }
        selected = names or list(builders.keys())
        result = {}
        for name in selected:
            if name not in builders:
                print(f"  [Tracks] Unknown track '{name}', skipping.")
                continue
            wps = builders[name]()
            if wps:
                result[name] = wps
            else:
                print(f"  [Tracks] '{name}' not available on this map, skipping.")
        return result


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def waypoints_to_xy(wps: list) -> np.ndarray:
    """Convert list[carla.Waypoint] -> (N, 2) float64 array."""
    return np.array(
        [[w.transform.location.x, w.transform.location.y] for w in wps],
        dtype=np.float64,
    )
