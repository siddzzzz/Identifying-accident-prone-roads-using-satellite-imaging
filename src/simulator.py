"""India-tuned heterogeneous microscopic traffic simulator."""

from collections.abc import Callable
from dataclasses import dataclass
import numpy as np

from src.road_extractor import RoadNetwork
from src.scale import ScaleInfo


@dataclass(frozen=True)
class VehicleProfile:
    """Physical and behavioral parameters for an Indian traffic vehicle class."""

    name: str
    length_m: float
    width_m: float
    desired_speed_mps: float
    max_accel_mps2: float
    max_decel_mps2: float
    lateral_aggressiveness: float  # 0..1 (higher = more gap filtering)
    proportion: float


INDIA_FLEET: list[VehicleProfile] = [
    VehicleProfile("two_wheeler", 1.9, 0.7, 12.5, 2.8, 6.0, 0.90, 0.45),
    VehicleProfile("auto_rickshaw", 2.6, 1.3, 9.5, 2.0, 5.0, 0.65, 0.20),
    VehicleProfile("car", 4.2, 1.75, 13.5, 2.2, 5.5, 0.35, 0.22),
    VehicleProfile("bus_truck", 8.5, 2.4, 8.5, 1.1, 4.0, 0.10, 0.13),
]


@dataclass
class Vehicle:
    """Active simulated vehicle state."""

    vid: int
    profile: VehicleProfile
    path: np.ndarray  # (N, 2) in pixels
    path_idx: int
    pos_px: np.ndarray  # (2,)
    vel_mps: float
    heading_rad: float
    lateral_offset_m: float
    age_steps: int = 0
    wrong_side: bool = False


@dataclass
class ConflictEvent:
    """A near-miss, low-TTC, or harsh-braking event."""

    x_px: float
    y_px: float
    severity: float  # 0..1+
    kind: str  # "ttc" | "harsh_brake" | "near_miss"


def _sample_profile(rng: np.random.Generator) -> VehicleProfile:
    probs = [p.proportion for p in INDIA_FLEET]
    idx = int(rng.choice(len(INDIA_FLEET), p=probs))
    return INDIA_FLEET[idx]


def run_india_traffic_simulation(
    network: RoadNetwork,
    scale: ScaleInfo,
    steps: int = 300,
    dt: float = 0.2,
    target_vehicles: int = 45,
    seed: int = 42,
    on_step: Callable[[int, list[Vehicle], list[ConflictEvent]], None] | None = None,
) -> list[ConflictEvent]:
    """Run an India-tuned high-volume traffic simulation and return conflict events."""
    if not network.paths_px:
        return []

    rng = np.random.default_rng(seed)
    vehicles: list[Vehicle] = []
    conflicts: list[ConflictEvent] = []
    next_vid = 1

    # Pre-filter paths that have enough points
    valid_paths = [p for p in network.paths_px if len(p) >= 4]
    if not valid_paths:
        return []

    # Spatial occupancy map for Post-Encroachment Time (PET) in 2m x 2m cells
    cell_size_m = 2.0
    last_occupied: dict[tuple[int, int], tuple[int, float]] = {}

    for step_idx in range(steps):
        sim_time_s = step_idx * dt
        step_conflicts_start = len(conflicts)
        # 1. Spawn vehicles up to target_vehicles (with clearance check)
        spawn_attempts = 0
        while len(vehicles) < target_vehicles and spawn_attempts < 10:
            spawn_attempts += 1
            path = valid_paths[int(rng.integers(0, len(valid_paths)))]
            if rng.random() < 0.5:
                path = path[::-1].copy()
            profile = _sample_profile(rng)
            p0, p1 = path[0], path[1]
            heading = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
            lat_off = float(rng.uniform(-2.2, 2.2))
            wrong_side = profile.name == "two_wheeler" and rng.random() < 0.08
            if wrong_side:
                lat_off = -abs(lat_off) - 1.0  # Ride against traffic on opposite edge
            normal = np.array([-np.sin(heading), np.cos(heading)])
            pos = p0 + normal * (lat_off * scale.pixels_per_meter)

            # Skip spawning if another vehicle is too close to the spawn point
            too_close = any(
                np.linalg.norm((v.pos_px - pos) * scale.meters_per_pixel) < 7.0
                for v in vehicles
            )
            if too_close:
                continue

            vehicles.append(
                Vehicle(
                    vid=next_vid,
                    profile=profile,
                    path=path,
                    path_idx=1,
                    pos_px=pos,
                    vel_mps=profile.desired_speed_mps * float(rng.uniform(0.6, 1.0)),
                    heading_rad=heading,
                    lateral_offset_m=lat_off,
                    wrong_side=wrong_side,
                )
            )
            next_vid += 1

        # 2. Pairwise interaction, TTC, and lateral seepage
        n = len(vehicles)
        positions_m = np.array([v.pos_px * scale.meters_per_pixel for v in vehicles])
        velocities = np.array(
            [
                [v.vel_mps * np.cos(v.heading_rad), v.vel_mps * np.sin(v.heading_rad)]
                for v in vehicles
            ]
        )

        accels = np.zeros(n, dtype=np.float64)
        for i in range(n):
            vi = vehicles[i]
            desired_v = vi.profile.desired_speed_mps
            accel = vi.profile.max_accel_mps2 * (1.0 - (vi.vel_mps / max(desired_v, 0.1)) ** 2)

            # Local road width (roadside friction) & curve sight-distance factor
            ix = int(np.clip(round(vi.pos_px[0]), 0, network.dist_transform_px.shape[1] - 1))
            iy = int(np.clip(round(vi.pos_px[1]), 0, network.dist_transform_px.shape[0] - 1))
            local_half_w_m = float(network.dist_transform_px[iy, ix]) * scale.meters_per_pixel
            friction_factor = 1.25 if local_half_w_m < 4.0 else 1.0

            # Sharp curve reduces sight distance -> higher TTC threshold
            ttc_thresh = 2.2 * friction_factor
            if vi.path_idx + 1 < len(vi.path):
                v1 = vi.path[vi.path_idx] - vi.pos_px
                v2 = vi.path[vi.path_idx + 1] - vi.path[vi.path_idx]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 1e-3 and n2 > 1e-3:
                    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                    if cos_a < 0.85:  # Sharp bend / junction turn
                        ttc_thresh *= 1.25

            # Check nearby vehicles
            diffs = positions_m - positions_m[i]
            dists = np.linalg.norm(diffs, axis=1)
            for j in range(n):
                if i == j or dists[j] > 18.0:
                    continue
                d = max(dists[j], 0.1)
                rel_v = velocities[i] - velocities[j]
                closing_speed = float(np.dot(rel_v, diffs[j] / d))

                # Minimum safe gap (Indian traffic has tight following gaps)
                min_gap = 0.5 * (vi.profile.length_m + vehicles[j].profile.length_m) + 1.2
                if closing_speed > 0.2:
                    ttc = max(0.05, (d - min_gap) / closing_speed)
                    if ttc < ttc_thresh:
                        # Harsh braking + potential lateral seepage
                        brake = -min(vi.profile.max_decel_mps2, 2.5 / ttc)
                        accel = min(accel, brake)

                        if ttc < 1.5 * friction_factor and vi.age_steps >= 5:
                            sev = float(np.clip((1.5 * friction_factor - ttc) / (1.5 * friction_factor), 0.2, 1.0))
                            if vi.wrong_side or vehicles[j].wrong_side:
                                sev = min(1.0, sev * 1.3)
                            conflicts.append(
                                ConflictEvent(
                                    x_px=float(vi.pos_px[0]),
                                    y_px=float(vi.pos_px[1]),
                                    severity=sev,
                                    kind="ttc",
                                )
                            )
                        # Two-wheelers/autos try lateral gap-filtering
                        if rng.random() < vi.profile.lateral_aggressiveness:
                            vi.lateral_offset_m += float(rng.choice([-0.4, 0.4]))
                            vi.lateral_offset_m = float(np.clip(vi.lateral_offset_m, -3.0, 3.0))

                if d < min_gap:
                    accel = min(accel, -vi.profile.max_decel_mps2)
                    if vi.age_steps >= 5:
                        conflicts.append(
                            ConflictEvent(
                                x_px=float(vi.pos_px[0]),
                                y_px=float(vi.pos_px[1]),
                                severity=1.0,
                                kind="near_miss",
                            )
                        )

            accels[i] = accel
            if accel < -3.8 and vi.age_steps >= 5:
                conflicts.append(
                    ConflictEvent(
                        x_px=float(vi.pos_px[0]),
                        y_px=float(vi.pos_px[1]),
                        severity=0.6,
                        kind="harsh_brake",
                    )
                )

        # 3. Integrate motion along path & log Post-Encroachment Time (PET)
        surviving: list[Vehicle] = []
        for i, v in enumerate(vehicles):
            v.age_steps += 1
            if v.age_steps >= 5:
                cx = int((v.pos_px[0] * scale.meters_per_pixel) // cell_size_m)
                cy = int((v.pos_px[1] * scale.meters_per_pixel) // cell_size_m)
                prev = last_occupied.get((cx, cy))
                if prev is not None and prev[0] != v.vid:
                    pet_s = sim_time_s - prev[1]
                    if 0.0 < pet_s < 2.0:
                        sev = float(np.clip((2.0 - pet_s) / 2.0, 0.25, 1.0))
                        conflicts.append(
                            ConflictEvent(
                                x_px=float(v.pos_px[0]),
                                y_px=float(v.pos_px[1]),
                                severity=sev,
                                kind="pet",
                            )
                        )
                last_occupied[(cx, cy)] = (v.vid, sim_time_s)
            v.vel_mps = float(np.clip(v.vel_mps + accels[i] * dt, 0.0, v.profile.desired_speed_mps * 1.15))
            step_px = v.vel_mps * dt * scale.pixels_per_meter

            target = v.path[v.path_idx]
            normal = np.array([-np.sin(v.heading_rad), np.cos(v.heading_rad)])
            target_with_lat = target + normal * (v.lateral_offset_m * scale.pixels_per_meter)
            vec = target_with_lat - v.pos_px
            dist_to_target = float(np.linalg.norm(vec))

            if dist_to_target <= max(step_px, 2.0):
                v.path_idx += 1
                if v.path_idx >= len(v.path):
                    continue  # Reached end of road
                new_target = v.path[v.path_idx]
                v.heading_rad = float(
                    np.arctan2(new_target[1] - v.pos_px[1], new_target[0] - v.pos_px[0])
                )
            else:
                v.heading_rad = float(np.arctan2(vec[1], vec[0]))
                v.pos_px = v.pos_px + (vec / dist_to_target) * step_px

            surviving.append(v)

        vehicles = surviving
        if on_step is not None:
            on_step(step_idx, vehicles, conflicts[step_conflicts_start:])

    return conflicts
