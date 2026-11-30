"""Scale calibration utilities for satellite imagery (meters per pixel / GSD)."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ScaleInfo:
    """Spatial scale of a satellite image."""

    meters_per_pixel: float
    source: str

    @property
    def pixels_per_meter(self) -> float:
        return 1.0 / self.meters_per_pixel


def gsd_from_zoom(zoom: int, latitude_deg: float = 28.6139) -> ScaleInfo:
    """Compute Ground Sample Distance (m/px) from Web Mercator zoom and latitude.

    Defaults to New Delhi latitude (28.6139 N).
    """
    lat_rad = math.radians(latitude_deg)
    gsd = 156543.03392 * math.cos(lat_rad) / (2**zoom)
    return ScaleInfo(meters_per_pixel=gsd, source=f"web_mercator_z{zoom}_lat{latitude_deg:.2f}")


def gsd_from_reference_width(measured_road_px: float, expected_road_m: float = 7.0) -> ScaleInfo:
    """Estimate GSD (m/px) from a measured road width in pixels."""
    if measured_road_px <= 0:
        raise ValueError("measured_road_px must be positive")
    return ScaleInfo(
        meters_per_pixel=expected_road_m / measured_road_px,
        source=f"reference_width_{expected_road_m}m",
    )


def resolve_scale(
    meters_per_pixel: float | None = None,
    zoom: int | None = None,
    latitude_deg: float = 28.6139,
) -> ScaleInfo:
    """Resolve image scale from explicit GSD or Web Mercator zoom."""
    if meters_per_pixel is not None:
        if meters_per_pixel <= 0:
            raise ValueError("meters_per_pixel must be positive")
        return ScaleInfo(meters_per_pixel=meters_per_pixel, source="explicit")
    if zoom is not None:
        return gsd_from_zoom(zoom=zoom, latitude_deg=latitude_deg)
    # Default: 0.25 m/px (typical high-res urban satellite/drone imagery)
    return ScaleInfo(meters_per_pixel=0.25, source="default_0.25m_px")
