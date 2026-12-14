"""Render animated traffic simulation video with conflict highlights."""

from pathlib import Path
import cv2
import numpy as np

from src.simulator import ConflictEvent, Vehicle

VEHICLE_COLORS: dict[str, tuple[int, int, int]] = {
    "two_wheeler": (255, 255, 0),    # Cyan (BGR)
    "auto_rickshaw": (0, 220, 255),  # Yellow
    "car": (80, 230, 80),            # Green
    "bus_truck": (0, 140, 255),      # Orange
}


class SimulationRecorder:
    """Records simulation frames to an MP4 video file."""

    def __init__(self, base_image_bgr: np.ndarray, output_path: str | Path, fps: int = 15) -> None:
        self.base = base_image_bgr.copy()
        self.out_path = Path(output_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = self.base.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.out_path), fourcc, fps, (w, h))

    def record_step(self, _step: int, vehicles: list[Vehicle], step_conflicts: list[ConflictEvent]) -> None:
        frame = self.base.copy()
        for v in vehicles:
            color = VEHICLE_COLORS.get(v.profile.name, (255, 255, 255))
            cx, cy = int(round(v.pos_px[0])), int(round(v.pos_px[1]))
            cv2.circle(frame, (cx, cy), 4, color, -1)

        for ev in step_conflicts:
            cx, cy = int(round(ev.x_px)), int(round(ev.y_px))
            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), 2)

        self.writer.write(frame)

    def close(self) -> Path:
        self.writer.release()
        return self.out_path
