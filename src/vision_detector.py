"""
Step 3: Edge-Optimized UAV Object & Disaster Damage Detector
Uses YOLOv8n + HSV/Morphological segmentation heuristics to detect:
- person (COCO class 0)
- vehicle (COCO classes 2: car, 3: motorcycle, 5: bus, 7: truck)
- building (structural footprint proxy via rectangular roof/wall contours)
- flooded_zone & debris_damage (multi-band HSV color + texture heuristics)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Mapping COCO class IDs to disaster-response taxonomy
COCO_TO_DISASTER: Dict[int, str] = {
    0: "person",
    2: "vehicle",  # car
    3: "vehicle",  # motorcycle
    5: "vehicle",  # bus
    7: "vehicle",  # truck
}

# BGR color palette for clean HUD visualization
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (0, 69, 255),          # Bright Orange-Red (High priority)
    "vehicle": (255, 191, 0),        # Deep Sky Blue
    "building": (255, 255, 0),       # Cyan
    "flooded_zone": (235, 130, 30),  # Royal Blue
    "debris_damage": (0, 0, 220),    # Crimson Red
}


class VisionDetector:
    """Edge-ready UAV video inference and disaster heuristic detector."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        detect_buildings_proxy: bool = True,
    ) -> None:
        try:
            self.model = YOLO(model_path)
        except Exception as exc:
            logger.warning(f"YOLO model load failed ({exc}); using offline heuristic-only detection.")
            self.model = None
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.detect_buildings_proxy = detect_buildings_proxy

    def _detect_flood_and_debris(
        self, frame: np.ndarray, min_area_ratio: float = 0.015
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Heuristic HSV + morphological segmentation for muddy/silty floodwater
        and brown/grey structural debris zones.
        Returns region detections and a semi-transparent overlay mask.
        """
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        min_area = frame_area * min_area_ratio

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        overlay = frame.copy()
        region_detections: List[Dict[str, Any]] = []

        # 1. Floodwater heuristic (murky brown/tan silt water + dark reflective water)
        silt_water = cv2.inRange(hsv, np.array([10, 35, 45]), np.array([28, 175, 185]))
        dark_water = cv2.inRange(hsv, np.array([85, 25, 25]), np.array([130, 160, 130]))
        flood_mask = cv2.bitwise_or(silt_water, dark_water)

        # 2. Debris / damaged rubble heuristic (low-saturation concrete/rubble dust & scorched tones)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F)
        high_texture = (np.abs(laplacian_var) > 35).astype(np.uint8) * 255
        rubble_color = cv2.inRange(hsv, np.array([0, 10, 50]), np.array([25, 95, 175]))
        debris_mask = cv2.bitwise_and(rubble_color, high_texture)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        for label, mask in [("flooded_zone", flood_mask), ("debris_damage", debris_mask)]:
            cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = CLASS_COLORS[label]

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue

                x, y, bw, bh = cv2.boundingRect(cnt)
                coverage = min(area / (frame_area * 0.25), 1.0)
                conf = round(0.55 + 0.33 * coverage, 3)

                cv2.drawContours(overlay, [cnt], -1, color, thickness=cv2.FILLED)

                region_detections.append(
                    {
                        "object_class": label,
                        "confidence": conf,
                        "bbox_xyxy": [round(float(x), 2), round(float(y), 2), round(float(x + bw), 2), round(float(y + bh), 2)],
                        "center_px": [round(float(x + bw / 2.0), 2), round(float(y + bh / 2.0), 2)],
                    }
                )

        blended = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
        return region_detections, blended

    def _detect_building_footprints(
        self, frame: np.ndarray, existing_boxes: List[List[float]]
    ) -> List[Dict[str, Any]]:
        """
        Lightweight edge-contour proxy to detect rectangular rooftop/building structures
        from aerial nadir/oblique views when COCO doesn't provide a 'building' class.
        """
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 160)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        buildings: List[Dict[str, Any]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (0.008 * frame_area <= area <= 0.20 * frame_area):
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if 4 <= len(approx) <= 8:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect_ratio = bw / float(max(bh, 1))
                rectangularity = area / float(max(bw * bh, 1))

                if 0.35 <= aspect_ratio <= 2.8 and rectangularity > 0.65:
                    cx, cy = x + bw / 2.0, y + bh / 2.0
                    if any(bx1 <= cx <= bx2 and by1 <= cy <= by2 for bx1, by1, bx2, by2 in existing_boxes):
                        continue

                    buildings.append(
                        {
                            "object_class": "building",
                            "confidence": round(min(0.50 + 0.35 * rectangularity, 0.85), 3),
                            "bbox_xyxy": [round(float(x), 2), round(float(y), 2), round(float(x + bw), 2), round(float(y + bh), 2)],
                            "center_px": [round(float(cx), 2), round(float(cy), 2)],
                        }
                    )
        return buildings

    @staticmethod
    def _draw_annotations(
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        frame_id: int,
        timestamp: float,
        telemetry_row: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Draws crisp bounding boxes, confidence tags, center reticles, and a top HUD bar."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        counts = {"person": 0, "vehicle": 0, "building": 0, "flooded_zone": 0, "debris_damage": 0}

        for det in detections:
            cls = det["object_class"]
            conf = det["confidence"]
            x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
            cx, cy = map(int, det["center_px"])
            color = CLASS_COLORS.get(cls, (255, 255, 255))

            if cls in counts:
                counts[cls] += 1

            thickness = 1 if cls in ("flooded_zone", "debris_damage") else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            cv2.circle(annotated, (cx, cy), 3, color, -1)

            label_text = f"{cls.upper()} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tag_y1 = max(y1 - th - 6, 36)
            cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + 6, tag_y1 + th + 6), color, -1)
            cv2.putText(
                annotated,
                label_text,
                (x1 + 3, tag_y1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

        hud_overlay = annotated.copy()
        cv2.rectangle(hud_overlay, (0, 0), (w, 34), (18, 22, 28), -1)
        annotated = cv2.addWeighted(hud_overlay, 0.78, annotated, 0.22, 0)

        gps_str = ""
        if telemetry_row:
            lat = telemetry_row.get("lat", telemetry_row.get("latitude"))
            lon = telemetry_row.get("lon", telemetry_row.get("longitude"))
            alt = telemetry_row.get("alt", telemetry_row.get("altitude_m"))
            if lat is not None and lon is not None:
                gps_str = f" | GNSS: {float(lat):.5f}, {float(lon):.5f}"
                if alt is not None:
                    gps_str += f" ({float(alt):.1f}m)"

        hud_text = (
            f"FRM:{frame_id:04d} | T:{timestamp:06.2f}s | "
            f"P:{counts['person']} V:{counts['vehicle']} B:{counts['building']} "
            f"FLD:{counts['flooded_zone']} DBR:{counts['debris_damage']}{gps_str}"
        )
        cv2.putText(
            annotated,
            hud_text,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )

        return annotated

    def process_video(
        self,
        video_path: str | Path = "data/sample_uav/input.mp4",
        output_video_path: str | Path = "data/outputs/annotated_uav.mp4",
        telemetry_csv_path: Optional[str | Path] = "data/sample_uav/telemetry.csv",
        frame_stride: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Runs frame-by-frame inference on the UAV video, writes annotated MP4,
        and returns a list of detection dictionaries.
        """
        video_path = Path(video_path)
        output_video_path = Path(output_video_path)
        output_video_path.parent.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            raise FileNotFoundError(f"Input UAV video not found at: {video_path}")

        telemetry_map: Dict[int, Dict[str, Any]] = {}
        if telemetry_csv_path and Path(telemetry_csv_path).exists():
            df_tel = pd.read_csv(telemetry_csv_path)
            if "frame_id" in df_tel.columns:
                telemetry_map = df_tel.set_index("frame_id").to_dict(orient="index")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video stream: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        logger.info(f"Processing '{video_path}' ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)...")

        all_detections: List[Dict[str, Any]] = []
        last_frame_detections: List[Dict[str, Any]] = []
        frame_id = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp = round(frame_id / fps, 3)

                if frame_id % frame_stride == 0:
                    frame_dets: List[Dict[str, Any]] = []

                    # 1. Flood & Debris segmentation heuristic
                    region_dets, visual_frame = self._detect_flood_and_debris(frame)
                    frame_dets.extend(region_dets)

                    # 2. YOLOv8n edge object detection (people & vehicles)
                    results = (
                        self.model.predict(
                            source=frame,
                            conf=self.conf_threshold,
                            iou=self.iou_threshold,
                            imgsz=self.imgsz,
                            classes=list(COCO_TO_DISASTER.keys()),
                            verbose=False,
                        )
                        if self.model is not None
                        else []
                    )

                    yolo_boxes: List[List[float]] = []
                    for r in results:
                        if r.boxes is None:
                            continue
                        for box in r.boxes:
                            cls_id = int(box.cls.item())
                            disaster_cls = COCO_TO_DISASTER.get(cls_id)
                            if not disaster_cls:
                                continue

                            conf = round(float(box.conf.item()), 3)
                            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                            cx = round((x1 + x2) / 2.0, 2)
                            cy = round((y1 + y2) / 2.0, 2)
                            yolo_boxes.append([x1, y1, x2, y2])

                            frame_dets.append(
                                {
                                    "object_class": disaster_cls,
                                    "confidence": conf,
                                    "bbox_xyxy": [x1, y1, x2, y2],
                                    "center_px": [cx, cy],
                                }
                            )

                    # 3. Structural building footprint proxy
                    if self.detect_buildings_proxy:
                        building_dets = self._detect_building_footprints(frame, yolo_boxes)
                        frame_dets.extend(building_dets)

                    for det in frame_dets:
                        record = {
                            "frame_id": frame_id,
                            "timestamp": timestamp,
                            "object_class": det["object_class"],
                            "confidence": det["confidence"],
                            "bbox_xyxy": det["bbox_xyxy"],
                            "center_px": det["center_px"],
                        }
                        all_detections.append(record)

                    last_frame_detections = frame_dets
                else:
                    _, visual_frame = self._detect_flood_and_debris(frame)

                tel_row = telemetry_map.get(frame_id)
                annotated_frame = self._draw_annotations(
                    visual_frame, last_frame_detections, frame_id, timestamp, tel_row
                )
                writer.write(annotated_frame)
                frame_id += 1
        finally:
            cap.release()
            writer.release()

        logger.info(
            f"Completed video inference: {len(all_detections)} detections across {frame_id} frames. "
            f"Saved annotated video -> {output_video_path}"
        )
        return all_detections


def detect_objects_and_damage(
    video_path: str = "data/sample_uav/input.mp4",
    output_video_path: str = "data/outputs/annotated_uav.mp4",
    telemetry_csv_path: str = "data/sample_uav/telemetry.csv",
    model_path: str = "yolov8n.pt",
) -> list[dict]:
    """Run object and damage detection on a UAV video and export an annotated video."""
    detector = VisionDetector(model_path=model_path)
    return detector.process_video(
        video_path=video_path,
        output_video_path=output_video_path,
        telemetry_csv_path=telemetry_csv_path,
    )


if __name__ == "__main__":
    detections = detect_objects_and_damage()
    print(f"Sample output (first 3 records): {detections[:3]}")