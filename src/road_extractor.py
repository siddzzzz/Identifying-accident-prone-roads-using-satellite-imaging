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


def extract_road_mask(
    image_bgr: np.ndarray,
    scale: ScaleInfo,
    backend: str = "adaptive_lab",
) -> np.ndarray:
    """Segment road surfaces using shadow-robust LAB+CLAHE or optional SegFormer DL."""
    if backend == "segformer":
        try:
            return _extract_road_mask_segformer(image_bgr)
        except ImportError:
            pass  # Fall back to adaptive_lab if torch/transformers not installed

    # Convert to LAB: L=lightness, A/B=color opponent channels (neutral gray roads have A~128, B~128)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # Normalize local illumination (handles shadows on real satellite imagery)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_chan)

    # Neutrality (low chroma distance from gray 128,128) + road-like lightness
    chroma = np.hypot(a_chan.astype(np.float32) - 128.0, b_chan.astype(np.float32) - 128.0)
    mask = ((chroma < 6.0) & (l_norm >= 20) & (l_norm <= 90)).astype(np.uint8) * 255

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


def _extract_road_mask_segformer(image_bgr: np.ndarray) -> np.ndarray:
    """Optional deep-learning road segmentation using HuggingFace SegFormer."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    model_id = "nvidia/segformer-b0-finetuned-ade-512-512"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_id)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(image_rgb), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    upsampled = torch.nn.functional.interpolate(
        logits, size=image_bgr.shape[:2], mode="bilinear", align_corners=False
    )
    pred = upsampled.argmax(dim=1)[0].cpu().numpy()
    # ADE20K class 6 = road, class 11 = sidewalk
    return ((pred == 6) * 255).astype(np.uint8)


def build_road_network(
    image_bgr: np.ndarray,
    scale: ScaleInfo,
    backend: str = "adaptive_lab",
) -> RoadNetwork:
    """Extract road mask, skeleton, widths, and traversable paths."""
    mask = extract_road_mask(image_bgr, scale, backend=backend)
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
