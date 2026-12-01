"""
End-to-end pipeline running Steps 3 -> 6.
Coordinates:
- Step 3: Vision detection & annotated UAV video generation (vision_detector.py)
- Step 4: Photogrammetric georeferencing & <=10m GCP error check (georeferencer.py)
- Step 5: Satellite change detection & OSM road accessibility (spatial_analyzer.py)
- Step 6: 5-Agent decision-support & resource allocation (agent_orchestrator.py)
Saves unified pipeline artifacts to data/outputs/.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from src.agent_orchestrator import generate_sitrep, run_agent_orchestration
from src.georeferencer import (
    evaluate_positional_error,
    export_detections,
    generate_synthetic_telemetry,
    georeference_detections,
)
from src.spatial_analyzer import analyze_spatial_context
from src.vision_detector import VisionDetector

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _generate_synthetic_uav_video(
    video_path: Path, num_frames: int = 120, fps: float = 24.0
) -> None:
    """
    Generate a realistic synthetic aerial UAV disaster survey clip (1280x720)
    with floodwaters, rooftops, debris, vehicles, and moving stranded people
    when no external input.mp4 is provided.
    """
    video_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))

    rng = np.random.default_rng(77)
    base_bg = np.zeros((h, w, 3), dtype=np.uint8)
    base_bg[:, :] = (65, 92, 60)

    noise = rng.integers(-10, 11, size=(h, w, 3), dtype=np.int16)
    base_bg = np.clip(base_bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Road intersection
    cv2.rectangle(base_bg, (0, 310), (w, 390), (88, 88, 92), -1)
    cv2.rectangle(base_bg, (590, 0), (670, h), (88, 88, 92), -1)

    # Silty floodwater zones
    flood_poly = np.array([[80, 110], [520, 95], [560, 440], [110, 470]], dtype=np.int32)
    cv2.fillPoly(base_bg, [flood_poly], (115, 92, 64))

    # Rooftop structures
    cv2.rectangle(base_bg, (740, 110), (920, 240), (195, 200, 205), -1)
    cv2.rectangle(base_bg, (755, 125), (905, 225), (165, 175, 185), 2)
    cv2.rectangle(base_bg, (760, 440), (960, 580), (185, 190, 200), -1)

    for fid in range(num_frames):
        frame = base_bg.copy()
        shift_y = int(fid * 0.45)

        M = np.float32([[1, 0, 0], [0, 1, shift_y % 40]])
        frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Debris rubble patch
        cv2.rectangle(frame, (440, 290), (575, 410), (132, 136, 145), -1)
        for _ in range(35):
            rx = int(rng.integers(445, 570))
            ry = int(rng.integers(295, 405))
            cv2.circle(frame, (rx, ry), 3, (95, 95, 105), -1)

        # Stranded survivor markers
        px1 = 810 + int(6 * np.sin(fid * 0.1))
        py1 = 175 + int(4 * np.cos(fid * 0.1))
        cv2.circle(frame, (px1, py1 - 10), 6, (210, 180, 150), -1)
        cv2.rectangle(frame, (px1 - 7, py1 - 3), (px1 + 7, py1 + 16), (30, 80, 240), -1)

        px2 = 625 + int(8 * np.cos(fid * 0.08))
        py2 = 460
        cv2.circle(frame, (px2, py2 - 10), 6, (210, 180, 150), -1)
        cv2.rectangle(frame, (px2 - 7, py2 - 3), (px2 + 7, py2 + 16), (40, 210, 240), -1)

        writer.write(frame)

    writer.release()
    logger.info(f"Generated synthetic UAV disaster video ({num_frames} frames) -> {video_path}")


def _ensure_browser_playable_mp4(video_path: Path) -> None:
    """
    If ffmpeg is installed on the host, transcode mp4v to H.264 (avc1) so HTML5
    <video> players (Streamlit st.video) render it natively across all browsers.
    """
    if not video_path.exists():
        return
    temp_h264 = video_path.with_name(f"{video_path.stem}_h264.mp4")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(temp_h264),
        ]
        subprocess.run(cmd, check=True, timeout=30)
        if temp_h264.exists() and temp_h264.stat().st_size > 0:
            temp_h264.replace(video_path)
            logger.info(f"Transcoded annotated video to H.264 for browser playback -> {video_path}")
    except Exception:
        if temp_h264.exists():
            temp_h264.unlink(missing_ok=True)


def run_pipeline(
    video_path: str | Path = "data/sample_uav/input.mp4",
    telemetry_csv_path: str = "data/sample_uav/telemetry.csv",
    pre_image_path: str = "data/satellite/pre_disaster.png",
    post_image_path: str = "data/satellite/post_disaster.png",
    output_dir: str = "data/outputs",
) -> dict:
    """Execute the full disaster-response pipeline from UAV video to resource allocation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vid_in = Path(video_path)
    tel_in = Path(telemetry_csv_path)
    annotated_vid_out = out_dir / "annotated_uav.mp4"

    if not vid_in.exists():
        _generate_synthetic_uav_video(vid_in, num_frames=120)

    if not tel_in.exists():
        cap = cv2.VideoCapture(str(vid_in))
        n_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 120)
        cap.release()
        generate_synthetic_telemetry(num_frames=n_frames, output_dir=tel_in.parent)

    # STEP 3: Edge UAV Object & Disaster Damage Detection
    logger.info("=== STEP 3: Running Edge UAV Vision Detection ===")
    detector = VisionDetector(model_path="yolov8n.pt")
    raw_detections = detector.process_video(
        video_path=vid_in,
        output_video_path=annotated_vid_out,
        telemetry_csv_path=tel_in,
        frame_stride=2,
    )
    _ensure_browser_playable_mp4(annotated_vid_out)

    # STEP 4: Photogrammetric Georeferencing & <=10m GCP Verification
    logger.info("=== STEP 4: Running Photogrammetric Georeferencing ===")
    georef_detections = georeference_detections(
        detections=raw_detections,
        telemetry_csv_path=str(tel_in),
        max_error_m=10.0,
    )
    geojson_out, csv_out = export_detections(
        records=georef_detections,
        geojson_path=out_dir / "detections.geojson",
        csv_path=out_dir / "detections.csv",
    )
    gcp_eval = evaluate_positional_error(
        gcp_csv_path=tel_in.parent / "gcp_ground_truth.csv",
        max_allowed_error_m=10.0,
    )

    # STEP 5: Multi-Temporal Satellite Change & OSM Road Accessibility
    logger.info("=== STEP 5: Running Satellite & OSM Spatial Analysis ===")
    spatial_context = analyze_spatial_context(
        pre_image_path=pre_image_path,
        post_image_path=post_image_path,
        georeferenced_detections=georef_detections,
    )

    # STEP 6: 5-Agent Decision Support & Resource Allocation
    logger.info("=== STEP 6: Running 5-Agent Orchestration & Resource Planner ===")
    response_plan = run_agent_orchestration(
        spatial_context=spatial_context,
        output_json_path=out_dir / "response_plan.json",
    )

    kpis_dict = {
        "total_detections": len(georef_detections),
        "stranded_people": response_plan.get("raw_detection_counts", {}).get("person", 0),
        "damaged_structures": (
            response_plan.get("raw_detection_counts", {}).get("building", 0)
            + response_plan.get("raw_detection_counts", {}).get("debris_damage", 0)
        ),
        "mean_georef_error_m": gcp_eval["mean_positional_error_m"],
        "high_priority_zones": sum(
            1
            for z in response_plan.get("zone_assessments", [])
            if z.get("risk_tier") in ("CRITICAL", "HIGH")
        ),
    }

    sitrep = generate_sitrep(
        response_plan=response_plan,
        spatial_context=spatial_context,
        kpis=kpis_dict,
    )
    sitrep_md_path = out_dir / "sitrep.md"
    sitrep_md_path.write_text(sitrep["markdown"], encoding="utf-8")

    summary_bundle: Dict[str, Any] = {
        "artifacts": {
            "annotated_video": str(annotated_vid_out),
            "detections_geojson": str(geojson_out),
            "detections_csv": str(csv_out),
            "satellite_change_mask": spatial_context["satellite_analysis"]["change_mask_image"],
            "flood_zones_geojson": spatial_context["satellite_analysis"]["flood_geojson_path"],
            "response_plan_json": str(out_dir / "response_plan.json"),
            "sitrep_md": str(sitrep_md_path),
        },
        "kpis": kpis_dict,
        "georeferencing_eval": gcp_eval,
        "spatial_context": spatial_context,
        "response_plan": response_plan,
        "sitrep": sitrep,
    }

    summary_path = out_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary_bundle, indent=2), encoding="utf-8")
    logger.info(f"End-to-end pipeline complete! Master summary saved -> {summary_path}")

    return summary_bundle


if __name__ == "__main__":
    result = run_pipeline()
    print("Pipeline KPIs:", json.dumps(result["kpis"], indent=2))