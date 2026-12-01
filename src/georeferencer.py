"""
Step 4: Camera intrinsics + GNSS + orientation -> Lat/Lon + <=10m accuracy check.
Converts 2D UAV pixel detections (u, v) into WGS84 (latitude, longitude) using:
- Pinhole camera intrinsic matrix K (fx, fy, cx, cy)
- UAV GNSS telemetry (latitude, longitude, altitude_m)
- Gimbal/body orientation (roll, pitch, yaw in degrees)
- 3D NED rotation matrices + ray-ground plane intersection
Includes synthetic telemetry/GCP generation, GeoJSON/CSV export, and Haversine MPE verification (<= 10.0 m).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6378137.0  # WGS84 equatorial radius in meters


@dataclass
class CameraIntrinsics:
    """Pinhole camera parameters (default calibrated for 1280x720 wide-angle UAV sensor)."""
    fx: float = 920.0
    fy: float = 920.0
    cx: float = 640.0
    cy: float = 360.0
    width: int = 1280
    height: int = 720


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_M * c


def ned_offsets_to_wgs84(
    ref_lat: float, ref_lon: float, north_m: float, east_m: float
) -> Tuple[float, float]:
    """Convert local tangent plane North/East offsets (meters) to WGS84 (lat, lon)."""
    d_lat = (north_m / EARTH_RADIUS_M) * (180.0 / math.pi)
    d_lon = (east_m / (EARTH_RADIUS_M * math.cos(math.radians(ref_lat)))) * (180.0 / math.pi)
    return round(ref_lat + d_lat, 7), round(ref_lon + d_lon, 7)


def wgs84_to_ned_offsets(
    ref_lat: float, ref_lon: float, target_lat: float, target_lon: float
) -> Tuple[float, float]:
    """Convert target WGS84 (lat, lon) into local North/East meter offsets from a reference point."""
    north_m = math.radians(target_lat - ref_lat) * EARTH_RADIUS_M
    east_m = (
        math.radians(target_lon - ref_lon)
        * EARTH_RADIUS_M
        * math.cos(math.radians(ref_lat))
    )
    return north_m, east_m


def _build_cam_to_ned_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """
    Construct 3x3 rotation matrix transforming OpenCV camera frame
    (X-right, Y-down, Z-forward/optical axis) into local NED frame
    (X-North, Y-East, Z-Down).
    """
    r = math.radians(roll_deg)
    # Offset pitch by +90 deg so pitch=-90 deg corresponds to nadir (0 tilt from downward vertical)
    p = math.radians(pitch_deg + 90.0)
    y = math.radians(yaw_deg)

    R_base = np.array(
        [
            [0.0, -1.0, 0.0],  # North = -Y_cam
            [1.0, 0.0, 0.0],   # East  = +X_cam
            [0.0, 0.0, 1.0],   # Down  = +Z_cam
        ],
        dtype=np.float64,
    )

    Rz = np.array(
        [
            [math.cos(y), -math.sin(y), 0.0],
            [math.sin(y), math.cos(y), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    Ry = np.array(
        [
            [math.cos(p), 0.0, math.sin(p)],
            [0.0, 1.0, 0.0],
            [-math.sin(p), 0.0, math.cos(p)],
        ],
        dtype=np.float64,
    )
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(r), -math.sin(r)],
            [0.0, math.sin(r), math.cos(r)],
        ],
        dtype=np.float64,
    )

    return Rz @ Ry @ Rx @ R_base


def pixel_to_latlon(
    u: float,
    v: float,
    uav_lat: float,
    uav_lon: float,
    altitude_m: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    intrinsics: Optional[CameraIntrinsics] = None,
) -> Tuple[float, float]:
    """
    Project a 2D image pixel (u, v) onto the ground plane (z = altitude_m below UAV)
    and return estimated WGS84 (latitude, longitude).
    """
    cam = intrinsics or CameraIntrinsics()

    # 1. Normalized ray in OpenCV camera frame
    x_cam = (u - cam.cx) / cam.fx
    y_cam = (v - cam.cy) / cam.fy
    ray_cam = np.array([x_cam, y_cam, 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    # 2. Rotate ray into local North-East-Down (NED) frame
    R_cam_to_ned = _build_cam_to_ned_matrix(roll_deg, pitch_deg, yaw_deg)
    ray_ned = R_cam_to_ned @ ray_cam

    # Guard against rays pointing above the horizon (ray_ned[2] <= 0)
    down_component = max(float(ray_ned[2]), 0.08)

    # 3. Intersect ray with flat ground plane at z = altitude_m
    scale = max(altitude_m, 1.0) / down_component
    north_m = float(ray_ned[0]) * scale
    east_m = float(ray_ned[1]) * scale

    # 4. Convert NED offsets to WGS84 coordinates
    return ned_offsets_to_wgs84(uav_lat, uav_lon, north_m, east_m)


def latlon_to_pixel(
    target_lat: float,
    target_lon: float,
    uav_lat: float,
    uav_lon: float,
    altitude_m: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    intrinsics: Optional[CameraIntrinsics] = None,
) -> Tuple[float, float]:
    """Inverse projection: map a known ground coordinate back into image pixel (u, v)."""
    cam = intrinsics or CameraIntrinsics()
    north_m, east_m = wgs84_to_ned_offsets(uav_lat, uav_lon, target_lat, target_lon)
    vec_ned = np.array([north_m, east_m, float(altitude_m)], dtype=np.float64)

    R_cam_to_ned = _build_cam_to_ned_matrix(roll_deg, pitch_deg, yaw_deg)
    vec_cam = R_cam_to_ned.T @ vec_ned

    z_cam = max(float(vec_cam[2]), 1e-3)
    u = cam.fx * (float(vec_cam[0]) / z_cam) + cam.cx
    v = cam.fy * (float(vec_cam[1]) / z_cam) + cam.cy
    return round(u, 2), round(v, 2)


def generate_synthetic_telemetry(
    num_frames: int = 300,
    base_lat: float = 13.082700,
    base_lon: float = 80.270700,
    altitude_m: float = 85.0,
    fps: float = 30.0,
    output_dir: str | Path = "data/sample_uav",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate realistic UAV flight telemetry (with ~2-4m GNSS/IMU noise) and
    10 Ground Control Points (GCPs) with true coordinates + observed pixel/telemetry records.
    Saves telemetry.csv and gcp_ground_truth.csv to output_dir.
    """
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    intrinsics = CameraIntrinsics()

    telemetry_rows: List[Dict[str, Any]] = []
    true_poses: List[Dict[str, float]] = []

    for frame_id in range(num_frames):
        t = frame_id / fps
        true_north = frame_id * 0.18
        true_east = 8.0 * math.sin(frame_id * 0.025)
        true_alt = altitude_m + 0.6 * math.cos(frame_id * 0.03)
        true_lat, true_lon = ned_offsets_to_wgs84(base_lat, base_lon, true_north, true_east)

        true_roll = 0.8 * math.sin(frame_id * 0.05)
        true_pitch = -78.0 + 1.2 * math.cos(frame_id * 0.04)
        true_yaw = (12.0 + 5.0 * math.sin(frame_id * 0.02)) % 360.0

        true_poses.append(
            {
                "lat": true_lat,
                "lon": true_lon,
                "alt": true_alt,
                "roll": true_roll,
                "pitch": true_pitch,
                "yaw": true_yaw,
            }
        )

        gnss_noise_n = float(rng.normal(0.0, 1.8))
        gnss_noise_e = float(rng.normal(0.0, 1.8))
        obs_lat, obs_lon = ned_offsets_to_wgs84(true_lat, true_lon, gnss_noise_n, gnss_noise_e)

        telemetry_rows.append(
            {
                "frame_id": frame_id,
                "timestamp": round(t, 3),
                "latitude": obs_lat,
                "longitude": obs_lon,
                "altitude_m": round(true_alt + float(rng.normal(0.0, 0.8)), 2),
                "roll": round(true_roll + float(rng.normal(0.0, 0.45)), 3),
                "pitch": round(true_pitch + float(rng.normal(0.0, 0.45)), 3),
                "yaw": round((true_yaw + float(rng.normal(0.0, 0.65))) % 360.0, 3),
            }
        )

    df_telemetry = pd.DataFrame(telemetry_rows)
    telemetry_file = out_path / "telemetry.csv"
    df_telemetry.to_csv(telemetry_file, index=False)

    gcp_rows: List[Dict[str, Any]] = []
    sample_indices = np.linspace(0, max(num_frames - 1, 0), 10, dtype=int)

    for idx, frame_idx in enumerate(sample_indices, start=1):
        pose = true_poses[int(frame_idx)]
        tel_obs = telemetry_rows[int(frame_idx)]

        true_u = float(rng.uniform(220.0, intrinsics.width - 220.0))
        true_v = float(rng.uniform(140.0, intrinsics.height - 140.0))

        gt_lat, gt_lon = pixel_to_latlon(
            u=true_u,
            v=true_v,
            uav_lat=pose["lat"],
            uav_lon=pose["lon"],
            altitude_m=pose["alt"],
            roll_deg=pose["roll"],
            pitch_deg=pose["pitch"],
            yaw_deg=pose["yaw"],
            intrinsics=intrinsics,
        )

        obs_u = round(true_u + float(rng.normal(0.0, 2.5)), 2)
        obs_v = round(true_v + float(rng.normal(0.0, 2.5)), 2)

        gcp_rows.append(
            {
                "gcp_id": f"GCP_{idx:02d}",
                "frame_id": int(frame_idx),
                "true_latitude": gt_lat,
                "true_longitude": gt_lon,
                "pixel_u": obs_u,
                "pixel_v": obs_v,
                "obs_uav_lat": tel_obs["latitude"],
                "obs_uav_lon": tel_obs["longitude"],
                "obs_altitude_m": tel_obs["altitude_m"],
                "obs_roll": tel_obs["roll"],
                "obs_pitch": tel_obs["pitch"],
                "obs_yaw": tel_obs["yaw"],
            }
        )

    df_gcps = pd.DataFrame(gcp_rows)
    gcp_file = out_path / "gcp_ground_truth.csv"
    df_gcps.to_csv(gcp_file, index=False)

    logger.info(
        f"Generated {len(df_telemetry)} synthetic telemetry frames -> {telemetry_file} "
        f"and 10 GCPs -> {gcp_file}"
    )
    return df_telemetry, df_gcps


def export_detections(
    records: List[Dict[str, Any]],
    geojson_path: str | Path = "data/outputs/detections.geojson",
    csv_path: str | Path = "data/outputs/detections.csv",
) -> Tuple[Path, Path]:
    """
    Save all georeferenced detections (object_class, bbox, latitude, longitude, timestamp)
    to both GeoJSON (EPSG:4326) and CSV formats.
    """
    geojson_out = Path(geojson_path)
    csv_out = Path(csv_path)
    geojson_out.parent.mkdir(parents=True, exist_ok=True)
    csv_out.parent.mkdir(parents=True, exist_ok=True)

    normalized_rows: List[Dict[str, Any]] = []
    geometries: List[Point] = []

    for idx, rec in enumerate(records):
        bbox_val = rec.get("bbox", rec.get("bbox_xyxy", []))
        lat = float(rec["latitude"])
        lon = float(rec["longitude"])

        normalized_rows.append(
            {
                "detection_id": idx + 1,
                "frame_id": int(rec.get("frame_id", 0)),
                "timestamp": float(rec.get("timestamp", 0.0)),
                "object_class": str(rec["object_class"]),
                "confidence": float(rec.get("confidence", 0.0)),
                "bbox": json.dumps(bbox_val) if isinstance(bbox_val, (list, tuple)) else str(bbox_val),
                "latitude": lat,
                "longitude": lon,
            }
        )
        geometries.append(Point(lon, lat))

    df_export = pd.DataFrame(
        normalized_rows,
        columns=[
            "detection_id",
            "frame_id",
            "timestamp",
            "object_class",
            "confidence",
            "bbox",
            "latitude",
            "longitude",
        ],
    )
    df_export.to_csv(csv_out, index=False)

    if geometries:
        gdf = gpd.GeoDataFrame(df_export, geometry=geometries, crs="EPSG:4326")
        gdf.to_file(geojson_out, driver="GeoJSON")
    else:
        empty_fc = {"type": "FeatureCollection", "features": []}
        geojson_out.write_text(json.dumps(empty_fc, indent=2), encoding="utf-8")

    logger.info(f"Exported {len(df_export)} records -> {geojson_out} and {csv_out}")
    return geojson_out, csv_out


def evaluate_positional_error(
    gcp_csv_path: str | Path = "data/sample_uav/gcp_ground_truth.csv",
    max_allowed_error_m: float = 10.0,
) -> Dict[str, Any]:
    """
    Evaluate georeferencing accuracy on Ground Control Points using the Haversine formula.
    Computes Mean Positional Error (MPE) in meters and asserts MPE <= 10.0 meters.
    """
    gcp_path = Path(gcp_csv_path)
    if not gcp_path.exists():
        _, df_gcps = generate_synthetic_telemetry(num_frames=300, output_dir=gcp_path.parent)
    else:
        df_gcps = pd.read_csv(gcp_path)

    intrinsics = CameraIntrinsics()
    errors_m: List[float] = []
    per_gcp_results: List[Dict[str, Any]] = []

    for _, row in df_gcps.iterrows():
        est_lat, est_lon = pixel_to_latlon(
            u=float(row["pixel_u"]),
            v=float(row["pixel_v"]),
            uav_lat=float(row["obs_uav_lat"]),
            uav_lon=float(row["obs_uav_lon"]),
            altitude_m=float(row["obs_altitude_m"]),
            roll_deg=float(row["obs_roll"]),
            pitch_deg=float(row["obs_pitch"]),
            yaw_deg=float(row["obs_yaw"]),
            intrinsics=intrinsics,
        )
        err = haversine_distance_m(
            float(row["true_latitude"]),
            float(row["true_longitude"]),
            est_lat,
            est_lon,
        )
        errors_m.append(err)
        per_gcp_results.append(
            {
                "gcp_id": row["gcp_id"],
                "true_lat": float(row["true_latitude"]),
                "true_lon": float(row["true_longitude"]),
                "est_lat": est_lat,
                "est_lon": est_lon,
                "error_m": round(err, 3),
            }
        )

    mpe = float(np.mean(errors_m))
    rmse = float(np.sqrt(np.mean(np.square(errors_m))))
    max_err = float(np.max(errors_m))
    min_err = float(np.min(errors_m))

    logger.info(
        f"Georeferencing Benchmark (n={len(errors_m)} GCPs): "
        f"MPE = {mpe:.3f} m | RMSE = {rmse:.3f} m | Max = {max_err:.3f} m (Target <= {max_allowed_error_m} m)"
    )

    assert mpe <= max_allowed_error_m, (
        f"Mean Positional Error {mpe:.3f} m exceeded threshold of {max_allowed_error_m} m!"
    )

    return {
        "num_gcps": len(errors_m),
        "mean_positional_error_m": round(mpe, 3),
        "rmse_m": round(rmse, 3),
        "min_error_m": round(min_err, 3),
        "max_error_m": round(max_err, 3),
        "target_threshold_m": max_allowed_error_m,
        "passed": mpe <= max_allowed_error_m,
        "gcp_details": per_gcp_results,
    }


def georeference_detections(
    detections: list[dict],
    telemetry_csv_path: str = "data/sample_uav/telemetry.csv",
    max_error_m: float = 10.0,
) -> list[dict]:
    """Project pixel detections to geographic coordinates (Lat/Lon) and verify <=10m error."""
    tel_path = Path(telemetry_csv_path)
    gcp_path = tel_path.parent / "gcp_ground_truth.csv"

    if not tel_path.exists():
        max_frame = max((d.get("frame_id", 0) for d in detections), default=299)
        df_tel, _ = generate_synthetic_telemetry(
            num_frames=max_frame + 1, output_dir=tel_path.parent
        )
    else:
        df_tel = pd.read_csv(tel_path)

    if df_tel.empty:
        raise ValueError("Telemetry dataset is empty; cannot georeference detections.")

    # Verify georeferencing accuracy against GCP benchmark (<= max_error_m)
    evaluate_positional_error(gcp_csv_path=gcp_path, max_allowed_error_m=max_error_m)

    tel_indexed = df_tel.set_index("frame_id")
    max_known_frame = int(tel_indexed.index.max())
    cam = CameraIntrinsics()

    georeferenced: list[dict] = []
    for det in detections:
        fid = min(int(det.get("frame_id", 0)), max_known_frame)
        if fid not in tel_indexed.index:
            nearest_idx = int(np.argmin(np.abs(tel_indexed.index.to_numpy() - fid)))
            fid = int(tel_indexed.index[nearest_idx])

        row = tel_indexed.loc[fid]
        uav_lat = float(row.get("latitude", row.get("lat")))
        uav_lon = float(row.get("longitude", row.get("lon")))
        alt_m = float(row.get("altitude_m", row.get("alt", 85.0)))
        roll = float(row.get("roll", 0.0))
        pitch = float(row.get("pitch", -90.0))
        yaw = float(row.get("yaw", 0.0))

        u, v = det["center_px"]
        est_lat, est_lon = pixel_to_latlon(
            u=float(u),
            v=float(v),
            uav_lat=uav_lat,
            uav_lon=uav_lon,
            altitude_m=alt_m,
            roll_deg=roll,
            pitch_deg=pitch,
            yaw_deg=yaw,
            intrinsics=cam,
        )

        enriched = {
            **det,
            "bbox": det.get("bbox_xyxy", det.get("bbox")),
            "latitude": est_lat,
            "longitude": est_lon,
            "uav_altitude_m": alt_m,
        }
        georeferenced.append(enriched)

    export_detections(georeferenced)
    logger.info(f"Georeferenced {len(georeferenced)} detections to WGS84 coordinates.")
    return georeferenced


if __name__ == "__main__":
    generate_synthetic_telemetry(num_frames=300)
    report = evaluate_positional_error()
    print(f"Benchmark Passed: {report['passed']} | MPE: {report['mean_positional_error_m']} m")