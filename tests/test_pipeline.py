"""Unit and integration tests for the accident-prone road identification pipeline."""

import cv2
import pytest

from src.risk_analyzer import analyze_risk
from src.road_extractor import build_road_network
from src.sample_data import generate_synthetic_satellite_image
from src.scale import gsd_from_reference_width, gsd_from_zoom, resolve_scale
from src.simulator import run_india_traffic_simulation


def test_scale_calibration() -> None:
    s_zoom = gsd_from_zoom(18, latitude_deg=28.6139)
    assert 0.4 < s_zoom.meters_per_pixel < 0.7

    s_ref = gsd_from_reference_width(28.0, expected_road_m=7.0)
    assert s_ref.meters_per_pixel == pytest.approx(0.25)

    s_def = resolve_scale()
    assert s_def.meters_per_pixel == pytest.approx(0.25)


def test_end_to_end_pipeline(tmp_path) -> None:
    img_path = generate_synthetic_satellite_image(tmp_path / "sample.png", size=400, seed=7)
    img = cv2.imread(str(img_path))
    assert img is not None

    scale = resolve_scale(meters_per_pixel=0.25)
    network = build_road_network(img, scale)
    assert network.mask.shape == img.shape[:2]
    assert len(network.paths_px) > 0

    conflicts = run_india_traffic_simulation(network, scale, steps=60, target_vehicles=20, seed=7)
    assert len(conflicts) > 0

    report = analyze_risk(img.shape[:2], conflicts, scale, road_mask=network.mask)
    assert report.total_conflicts == len(conflicts)
    assert 0.0 <= float(report.heatmap.max()) <= 1.0
