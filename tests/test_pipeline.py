import json
from pathlib import Path

import pandas as pd
from shapely.geometry import Polygon

from src.agent_orchestrator import generate_sitrep, run_agent_orchestration
from src.georeferencer import evaluate_positional_error, generate_synthetic_telemetry
from src.pipeline import run_pipeline
from src.spatial_analyzer import analyze_accessibility


def test_georeferencing_accuracy_within_10m(tmp_path: Path):
    """Verify photogrammetric georeferencing meets the <= 10.0m mean positional error SLA."""
    generate_synthetic_telemetry(num_frames=30, output_dir=tmp_path)
    gcp_eval = evaluate_positional_error(
        gcp_csv_path=tmp_path / "gcp_ground_truth.csv",
        max_allowed_error_m=10.0,
    )
    assert gcp_eval["passed"] is True
    assert gcp_eval["mean_positional_error_m"] <= 10.0
    assert gcp_eval["num_gcps"] == 10


def test_flood_road_blockage_intersection_logic():
    """Verify road edges intersecting flood polygons are marked BLOCKED."""
    center_lat, center_lon = 13.0827, 80.2707
    flood_poly = Polygon(
        [
            (center_lon - 0.002, center_lat - 0.002),
            (center_lon + 0.002, center_lat - 0.002),
            (center_lon + 0.002, center_lat + 0.002),
            (center_lon - 0.002, center_lat + 0.002),
        ]
    )
    detections = [
        {"object_class": "person", "latitude": center_lat, "longitude": center_lon},
    ]
    result = analyze_accessibility(
        center_lat=center_lat,
        center_lon=center_lon,
        flood_polygons=[flood_poly],
        detections=detections,
        search_radius_m=500,
    )
    assert result["total_road_segments"] > 0
    assert result["blocked_road_count"] > 0
    assert len(result["routes"]) >= 1


def test_agent_priority_ordering_capacity_and_sitrep():
    """Verify 5-agent triage ordering, strict resource inventory caps, and SITREP output."""
    spatial_ctx = {
        "aoi_center": {"latitude": 13.0827, "longitude": 80.2707},
        "satellite_analysis": {
            "total_affected_zones": 2,
            "total_affected_area_m2": 25000.0,
            "zones": [{"severity": "CRITICAL"}],
        },
        "accessibility_analysis": {
            "osm_source": "Synthetic Local Grid Fallback",
            "total_road_segments": 40,
            "blocked_road_count": 10,
            "road_blockage_pct": 25.0,
            "facilities": [{"name": "Test Hospital"}],
            "clusters": [
                {
                    "cluster_id": "CLUSTER_LOW",
                    "center_lat": 13.081,
                    "center_lon": 80.269,
                    "class_counts": {"vehicle": 1},
                },
                {
                    "cluster_id": "CLUSTER_HIGH",
                    "center_lat": 13.083,
                    "center_lon": 80.271,
                    "class_counts": {"person": 5, "building": 2, "flooded_zone": 1},
                },
            ],
            "routes": [
                {
                    "cluster_id": "CLUSTER_HIGH",
                    "route_status": "ISOLATED_AIR_BOAT_ONLY",
                    "origin_facility": "Test Hospital",
                    "distance_m": None,
                    "eta_minutes": None,
                },
                {
                    "cluster_id": "CLUSTER_LOW",
                    "route_status": "ACCESSIBLE",
                    "origin_facility": "Test Hospital",
                    "distance_m": 250.0,
                    "eta_minutes": 0.6,
                },
            ],
        },
    }
    caps = {"rescue_boats": 1, "ambulances": 1, "medical_teams": 2}
    plan = run_agent_orchestration(spatial_ctx, available_resources=caps, save_to_disk=False)

    allocs = plan["allocations"]
    assert len(allocs) >= 1
    assert allocs[0]["zone_id"] == "CLUSTER_HIGH"
    assert allocs[0]["priority_rank"] == 1
    assert sum(a["assigned_rescue_boats"] for a in allocs) <= caps["rescue_boats"]
    assert sum(a["assigned_ambulances"] for a in allocs) <= caps["ambulances"]
    assert sum(a["assigned_medical_teams"] for a in allocs) <= caps["medical_teams"]

    sitrep = generate_sitrep(plan, spatial_ctx, {"total_detections": 9, "mean_georef_error_m": 2.5})
    assert "DISASTER RESPONSE SITUATION REPORT" in sitrep["markdown"]
    assert sitrep["json"]["dispatched_units"]["rescue_boats"] <= caps["rescue_boats"]


def test_end_to_end_deliverables():
    """Verify end-to-end pipeline outputs and deliverable schemas."""
    summary = run_pipeline()

    geojson_path = Path("data/outputs/detections.geojson")
    csv_path = Path("data/outputs/detections.csv")
    video_path = Path("data/outputs/annotated_uav.mp4")
    plan_path = Path("data/outputs/response_plan.json")
    summary_path = Path("data/outputs/pipeline_summary.json")
    sitrep_path = Path("data/outputs/sitrep.md")

    assert geojson_path.exists()
    assert csv_path.exists()
    assert video_path.exists()
    assert plan_path.exists()
    assert summary_path.exists()
    assert sitrep_path.exists()
    assert summary["kpis"]["mean_georef_error_m"] <= 10.0

    # Validate deliverable schemas
    geojson_data = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert geojson_data["type"] == "FeatureCollection"

    df_csv = pd.read_csv(csv_path)
    for col in ("object_class", "confidence", "latitude", "longitude"):
        assert col in df_csv.columns

    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    assert "agent_traces" in plan_data and len(plan_data["agent_traces"]) == 5


    # Validate deliverable schemas
    geojson_data = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert geojson_data["type"] == "FeatureCollection"

    df_csv = pd.read_csv(csv_path)
    for col in ("object_class", "confidence", "latitude", "longitude"):
        assert col in df_csv.columns

    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    assert "agent_traces" in plan_data and len(plan_data["agent_traces"]) == 5