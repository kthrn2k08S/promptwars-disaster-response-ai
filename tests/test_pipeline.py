import json
from pathlib import Path
from src.pipeline import run_pipeline

def test_end_to_end_deliverables():
    summary = run_pipeline()
    assert Path("data/outputs/detections.geojson").exists()
    assert Path("data/outputs/detections.csv").exists()
    assert Path("data/outputs/annotated_uav.mp4").exists()
    assert Path("data/outputs/response_plan.json").exists()
    assert summary["kpis"]["mean_georef_error_m"] <= 10.0