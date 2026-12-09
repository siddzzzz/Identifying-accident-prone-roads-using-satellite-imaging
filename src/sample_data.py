"""Synthetic satellite image generator for testing the MVP pipeline."""

from pathlib import Path
import cv2
import numpy as np


def generate_synthetic_satellite_image(
    output_path: str | Path,
    size: int = 800,
    seed: int = 42,
) -> Path:
    """Generate a synthetic urban satellite image (0.25 m/px) with Indian road features.

    Includes:
    - Main East-West arterial road
    - North-South intersecting road (unsignalized 4-way junction)
    - Diagonal merging/curved connector road (creates sharp merge conflict)
    - Textured terrain, buildings, and trees
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # Base urban ground texture (earthy/concrete tones)
    img[:, :] = (88, 102, 92)  # BGR
    noise = rng.integers(-12, 13, size=(size, size, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Road color (dark asphalt)
    asphalt = (52, 54, 58)
    lane_mark = (210, 210, 200)

    # 1. East-West S-curve arterial road (width ~40 px = 10m at 0.25 m/px)
    ew_pts = np.array(
        [[0, 400], [180, 385], [320, 415], [480, 415], [620, 385], [size, 400]],
        dtype=np.int32,
    )
    cv2.polylines(img, [ew_pts], isClosed=False, color=asphalt, thickness=40)

    # 2. North-South road (width ~34 px = 8.5m)
    cv2.line(img, (400, 0), (400, size), asphalt, thickness=34)

    # 3. Central roundabout at (400, 408)
    cv2.circle(img, (400, 408), 58, asphalt, thickness=28)
    cv2.circle(img, (400, 408), 32, (65, 90, 62), -1)  # Green central island

    # 4. Diagonal curved merge road from bottom-left into East-West arterial
    merge_pts = np.array([[60, 740], [180, 590], [280, 465], [360, 415]], dtype=np.int32)
    cv2.polylines(img, [merge_pts], isClosed=False, color=asphalt, thickness=26)

    # 5. Narrower T-junction side street on top-right
    cv2.line(img, (620, 120), (620, 385), asphalt, thickness=24)

    # Dashed centerlines
    for x in range(20, size, 30):
        if abs(x - 400) > 35:
            cv2.line(img, (x, 400), (x + 14, 400), lane_mark, thickness=2)
    for y in range(20, size, 30):
        if abs(y - 400) > 35:
            cv2.line(img, (400, y), (400, y + 14), lane_mark, thickness=2)

    # Add buildings (rectangles away from roads)
    buildings = [
        (40, 40, 160, 140, (145, 135, 128)),
        (200, 60, 330, 180, (160, 150, 140)),
        (470, 50, 620, 190, (135, 130, 125)),
        (650, 80, 760, 220, (150, 145, 138)),
        (480, 470, 640, 620, (140, 132, 126)),
        (660, 480, 770, 650, (155, 148, 140)),
        (50, 460, 150, 580, (148, 140, 132)),
    ]
    for x1, y1, x2, y2, col in buildings:
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (100, 95, 90), 2)

    # Add trees (dark green circles)
    for _ in range(35):
        tx = int(rng.integers(20, size - 20))
        ty = int(rng.integers(20, size - 20))
        # Avoid placing trees on main roads
        if abs(ty - 400) < 40 or abs(tx - 400) < 40:
            continue
        if tx < 420 and ty > 380 and abs((ty - 400) + 1.06 * (tx - 400)) < 45:
            continue
        radius = int(rng.integers(8, 16))
        cv2.circle(img, (tx, ty), radius, (38, 82, 42), -1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out
