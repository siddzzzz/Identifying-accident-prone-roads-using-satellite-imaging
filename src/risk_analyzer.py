"""Conflict aggregation, hotspot detection, and risk heatmap visualization."""

from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.scale import ScaleInfo
from src.simulator import ConflictEvent


@dataclass
class Hotspot:
    """An identified accident-prone location."""

    x_px: int
    y_px: int
    risk_score: float  # 0..1 normalized


@dataclass
class RiskReport:
    """Summary of simulation-based accident risk analysis."""

    total_conflicts: int
    max_risk_score: float
    is_accident_prone: bool
    hotspots: list[Hotspot]
    heatmap: np.ndarray
    counts_by_kind: dict[str, int] = field(default_factory=dict)


CONFLICT_WEIGHTS: dict[str, float] = {
    "near_miss": 1.0,
    "pet": 0.9,
    "ttc": 0.75,
    "harsh_brake": 0.5,
}


def analyze_risk(
    image_shape: tuple[int, int],
    conflicts: list[ConflictEvent],
    scale: ScaleInfo,
    road_mask: np.ndarray | None = None,
    sigma_m: float = 3.0,
    hotspot_threshold: float = 0.50,
) -> RiskReport:
    """Convert simulated conflict events into a road-constrained risk heatmap and hotspot list."""
    h, w = image_shape[:2]
    grid = np.zeros((h, w), dtype=np.float32)

    counts_by_kind: dict[str, int] = {}
    for ev in conflicts:
        counts_by_kind[ev.kind] = counts_by_kind.get(ev.kind, 0) + 1
        ix = int(round(ev.x_px))
        iy = int(round(ev.y_px))
        if 0 <= ix < w and 0 <= iy < h:
            grid[iy, ix] += ev.severity * CONFLICT_WEIGHTS.get(ev.kind, 0.75)

    sigma_px = max(2.0, sigma_m * scale.pixels_per_meter)
    smooth = gaussian_filter(grid, sigma=sigma_px)

    if road_mask is not None:
        smooth = smooth * (road_mask > 0).astype(np.float32)

    max_val = float(np.max(smooth))
    if max_val > 0:
        norm_map = smooth / max_val
    else:
        norm_map = smooth

    # Extract local maxima above threshold as hotspots
    hotspots: list[Hotspot] = []
    if max_val > 0:
        # Simple non-maximum suppression via dilation
        k = max(15, int(round(12.0 * scale.pixels_per_meter)) | 1)
        dilated = cv2.dilate(norm_map, np.ones((k, k), dtype=np.float32))
        peaks = np.argwhere((norm_map == dilated) & (norm_map >= hotspot_threshold))
        for py, px in peaks:
            hotspots.append(Hotspot(x_px=int(px), y_px=int(py), risk_score=float(norm_map[py, px])))
        hotspots.sort(key=lambda hs: hs.risk_score, reverse=True)

    is_prone = len(conflicts) >= 25 and len(hotspots) > 0
    return RiskReport(
        total_conflicts=len(conflicts),
        max_risk_score=max_val,
        is_accident_prone=is_prone,
        hotspots=hotspots[:5],
        heatmap=norm_map,
        counts_by_kind=counts_by_kind,
    )


def save_risk_overlay(
    image_bgr: np.ndarray,
    report: RiskReport,
    output_path: str | Path,
) -> Path:
    """Overlay the risk heatmap and hotspot markers onto the satellite image."""
    heat_uint8 = np.clip(report.heatmap * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)

    # Blend only where risk is non-trivial
    alpha = np.clip(report.heatmap * 0.75, 0.0, 0.75)[..., None]
    overlay = (image_bgr.astype(np.float32) * (1.0 - alpha) + heat_color.astype(np.float32) * alpha)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    for idx, hs in enumerate(report.hotspots, start=1):
        cv2.circle(overlay, (hs.x_px, hs.y_px), 18, (0, 255, 255), 2)
        cv2.putText(
            overlay,
            f"#{idx} ({hs.risk_score:.2f})",
            (hs.x_px + 20, hs.y_px - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), overlay)
    return out
