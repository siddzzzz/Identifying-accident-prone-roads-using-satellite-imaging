"""CLI entry point for the satellite-based accident-prone road identification MVP."""

import argparse
from pathlib import Path
import cv2

from src.risk_analyzer import analyze_risk, save_risk_overlay
from src.road_extractor import build_road_network
from src.sample_data import generate_synthetic_satellite_image
from src.scale import resolve_scale
from src.simulator import run_india_traffic_simulation
from src.tile_fetcher import fetch_satellite_patch
from src.visualizer import SimulationRecorder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Identify accident-prone roads from satellite imagery using India-tuned traffic simulation."
    )
    parser.add_argument("--image", type=str, default=None, help="Path to satellite image (PNG/JPG).")
    parser.add_argument("--mpp", type=float, default=None, help="Scale in meters per pixel (GSD).")
    parser.add_argument("--zoom", type=int, default=None, help="Web Mercator zoom level (if --mpp omitted).")
    parser.add_argument("--lat", type=float, default=28.6139, help="Latitude in degrees (default: New Delhi).")
    parser.add_argument("--lon", type=float, default=None, help="Longitude in degrees (fetches live satellite tile).")
    parser.add_argument("--steps", type=int, default=300, help="Simulation steps.")
    parser.add_argument("--vehicles", type=int, default=45, help="Target concurrent vehicles (Indian heavy volume).")
    parser.add_argument(
        "--seg-backend",
        type=str,
        default="adaptive_lab",
        choices=["adaptive_lab", "segformer"],
        help="Road segmentation backend.",
    )
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory for output images.")
    parser.add_argument("--save-video", action="store_true", help="Save animated simulation video (outputs/simulation.mp4).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.image is not None:
        img_path = Path(args.image)
        print(f"[1/5] Loaded satellite image: {img_path}")
    elif args.lon is not None:
        zoom = args.zoom if args.zoom is not None else 18
        img_path = fetch_satellite_patch(args.lat, args.lon, zoom=zoom, output_path=out_dir / "fetched_satellite.png")
        args.zoom = zoom
        print(f"[1/5] Fetched live satellite patch ({args.lat:.4f}, {args.lon:.4f}, z={zoom}): {img_path}")
    else:
        img_path = generate_synthetic_satellite_image(out_dir / "sample_satellite.png")
        print(f"[1/5] Generated synthetic satellite image: {img_path}")

    image_bgr = cv2.imread(str(img_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at {img_path}")

    scale = resolve_scale(meters_per_pixel=args.mpp, zoom=args.zoom, latitude_deg=args.lat)
    print(f"[2/5] Scale calibrated: {scale.meters_per_pixel:.3f} m/px ({scale.source})")

    network = build_road_network(image_bgr, scale, backend=args.seg_backend)
    cv2.imwrite(str(out_dir / "road_mask.png"), network.mask)
    print(
        f"[3/5] Extracted {len(network.paths_px)} road paths "
        f"(avg width ~{network.avg_width_m:.1f} m)"
    )

    recorder = SimulationRecorder(image_bgr, out_dir / "simulation.mp4") if args.save_video else None
    conflicts = run_india_traffic_simulation(
        network=network,
        scale=scale,
        steps=args.steps,
        target_vehicles=args.vehicles,
        on_step=recorder.record_step if recorder else None,
    )
    if recorder is not None:
        vid_path = recorder.close()
        print(f"      Simulation video saved: {vid_path}")
    print(f"[4/5] Simulated {args.steps} steps ({args.vehicles} vehicles): {len(conflicts)} conflict events")

    report = analyze_risk(image_bgr.shape[:2], conflicts, scale, road_mask=network.mask)
    overlay_path = save_risk_overlay(image_bgr, report, out_dir / "risk_overlay.png")
    print(f"[5/5] Risk overlay saved: {overlay_path}")
    print(f"      Accident-prone area: {'YES' if report.is_accident_prone else 'NO'}")
    print(f"      Conflict breakdown: {report.counts_by_kind}")
    for i, hs in enumerate(report.hotspots, start=1):
        print(f"      Hotspot #{i}: (x={hs.x_px}, y={hs.y_px}) | risk={hs.risk_score:.2f}")


if __name__ == "__main__":
    main()
