"""Road segmentation and centerline graph extraction from satellite imagery."""

from dataclasses import dataclass
import cv2
import numpy as np

from src.scale import ScaleInfo


@dataclass
class RoadSegment:
    """A directed/undirected road polyline between two endpoints or junctions."""

    points_px: np.ndarray  # shape (N, 2) as (x, y)
    width_m: float


@dataclass
class RoadNetwork:
    """Extracted road mask, skeleton, and traversable paths."""

    mask: np.ndarray
    skeleton: np.ndarray
    dist_transform_px: np.ndarray
    paths_px: list[np.ndarray]
    avg_width_m: float


def extract_road_mask(image_bgr: np.ndarray, scale: ScaleInfo) -> np.ndarray:
    """Segment asphalt/road surfaces using color, saturation, and morphology."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Asphalt roads are neutral/low-saturation gray, darker than urban ground/buildings
    lower = np.array([0, 0, 20], dtype=np.uint8)
    upper = np.array([180, 30, 85], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # Close small gaps (e.g. lane markings, shadows) scaled by image resolution
    k_close = max(5, int(round(2.0 * scale.pixels_per_meter)) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Remove tiny isolated noise blobs
    k_open = max(3, int(round(1.5 * scale.pixels_per_meter)) | 1)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    # Keep only connected components large enough to be roads
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area_px = max(200, int(50.0 * (scale.pixels_per_meter**2)))
    clean_mask = np.zeros_like(mask)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area_px:
            clean_mask[labels == label_id] = 255
    return clean_mask


def _morphological_skeleton(mask: np.ndarray) -> np.ndarray:
    """Compute 1-pixel-wide skeleton using iterative morphological thinning."""
    img = (mask > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel


def _extract_paths_from_skeleton(skel: np.ndarray, min_len: int = 15) -> list[np.ndarray]:
    """Trace connected contours/paths from the road skeleton."""
    contours, _ = cv2.findContours(skel, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    paths: list[np.ndarray] = []
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) >= min_len:
            # Subsample slightly for smoother vehicle trajectories
            step = max(1, len(pts) // 60)
            paths.append(pts[::step].astype(np.float64))
    return paths


def build_road_network(image_bgr: np.ndarray, scale: ScaleInfo) -> RoadNetwork:
    """Extract road mask, skeleton, widths, and traversable paths."""
    mask = extract_road_mask(image_bgr, scale)
    dist_px = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    skel = _morphological_skeleton(mask)
    paths = _extract_paths_from_skeleton(skel)

    skel_dists = dist_px[skel > 0]
    avg_half_width_px = float(np.median(skel_dists)) if len(skel_dists) > 0 else 15.0
    avg_width_m = 2.0 * avg_half_width_px * scale.meters_per_pixel

    return RoadNetwork(
        mask=mask,
        skeleton=skel,
        dist_transform_px=dist_px,
        paths_px=paths,
        avg_width_m=avg_width_m,
    )
