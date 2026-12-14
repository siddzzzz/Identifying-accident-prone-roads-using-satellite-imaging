"""Fetch real satellite imagery tiles from Esri World Imagery by lat/lon/zoom."""

import math
from pathlib import Path
from urllib.request import Request, urlopen
import cv2
import numpy as np


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0**zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def fetch_satellite_patch(
    lat_deg: float,
    lon_deg: float,
    zoom: int = 18,
    output_path: str | Path = "outputs/fetched_satellite.png",
    grid_radius: int = 1,
) -> Path:
    """Download a (2*grid_radius+1)x(2*grid_radius+1) stitched satellite patch."""
    cx, cy = _deg2num(lat_deg, lon_deg, zoom)
    rows: list[np.ndarray] = []

    for dy in range(-grid_radius, grid_radius + 1):
        cols: list[np.ndarray] = []
        for dx in range(-grid_radius, grid_radius + 1):
            url = (
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                f"World_Imagery/MapServer/tile/{zoom}/{cy + dy}/{cx + dx}"
            )
            req = Request(url, headers={"User-Agent": "AccidentProneRoadMVP/1.0"})
            with urlopen(req, timeout=15) as resp:
                data = np.frombuffer(resp.read(), dtype=np.uint8)
            tile = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if tile is None:
                raise RuntimeError(f"Failed to decode satellite tile from {url}")
            cols.append(tile)
        rows.append(np.hstack(cols))

    stitched = np.vstack(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), stitched)
    return out
