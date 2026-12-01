# promptwars-disaster-response-ai

End-to-end UAV & satellite disaster response AI system featuring object/damage detection, georeferencing (`<=10m` accuracy), spatial accessibility analysis, multi-agent resource allocation, and an interactive Streamlit command dashboard.

## Project Structure

```text
promptwars-disaster-response-ai/
├── data/
│   ├── sample_uav/          # Put a short drone video (.mp4) + telemetry.csv here
│   ├── satellite/           # Pre & post disaster images (.png/.tif)
│   └── outputs/             # Auto-generated GeoJSON, CSV, annotated video, evaluation report
├── src/
│   ├── __init__.py
│   ├── vision_detector.py   # Step 3: YOLOv8/v11 object & damage detection + annotated video
│   ├── georeferencer.py     # Step 4: Camera intrinsics + GNSS + orientation -> Lat/Lon + <=10m check
│   ├── spatial_analyzer.py  # Step 5: Satellite change detection + OSM road network & accessibility
│   ├── agent_orchestrator.py# Step 6: 5-Agent decision & resource allocation system
│   └── pipeline.py          # Runs Steps 3 -> 6 end-to-end
├── app.py                   # Step 7: Interactive Streamlit Command Dashboard
├── evaluate.py              # Step 8: Automated benchmark script (proves <=10m error & deliverables)
├── requirements.txt
└── README.md
```
