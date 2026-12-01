"""
Step 7: Interactive Streamlit Command Dashboard.
Displays:
- Top KPI cards: Total Detections, Stranded People, Damaged Structures,
  Mean Georeferencing Error (m), and High-Priority Zones.
- Left column: Interactive Folium map showing georeferenced detections,
  flood polygons, hospital/depot locations, blocked roads (red),
  and recommended rescue routes (green).
- Right column: Annotated UAV video player + step-by-step Agentic AI
  reasoning logs and Resource Deployment table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.pipeline import run_pipeline

OUTPUT_DIR = Path("data/outputs")
SUMMARY_PATH = OUTPUT_DIR / "pipeline_summary.json"


def _load_or_run_pipeline(force_rerun: bool = False) -> Dict[str, Any]:
    """Load cached pipeline summary or execute end-to-end pipeline if missing."""
    if force_rerun or not SUMMARY_PATH.exists():
        with st.spinner("Running End-to-End UAV + Satellite + 5-Agent Pipeline..."):
            return run_pipeline()
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _build_tactical_map(summary: Dict[str, Any]) -> folium.Map:
    """Build multi-layer Folium situational awareness & rescue routing map."""
    spatial = summary.get("spatial_context", {})
    aoi = spatial.get("aoi_center", {"latitude": 13.0827, "longitude": 80.2707})
    center_lat = float(aoi.get("latitude", 13.0827))
    center_lon = float(aoi.get("longitude", 80.2707))

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=15,
        tiles="CartoDB dark_matter",
        control_scale=True,
    )
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap Street View").add_to(m)

    # 1. Satellite Flood / Structural Damage Polygons
    flood_geojson_path = Path(
        summary.get("artifacts", {}).get("flood_zones_geojson", OUTPUT_DIR / "flood_zones.geojson")
    )
    flood_group = folium.FeatureGroup(name="Satellite Flood & Debris Zones", show=True)
    if flood_geojson_path.exists() and flood_geojson_path.stat().st_size > 10:
        try:
            gdf_flood = gpd.read_file(flood_geojson_path)
            for _, row in gdf_flood.iterrows():
                zone_type = row.get("zone_type", "flood_inundation")
                fill_col = "#1e90ff" if zone_type == "flood_inundation" else "#ff6b35"
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda _, col=fill_col: {
                        "fillColor": col,
                        "color": col,
                        "weight": 2,
                        "fillOpacity": 0.32,
                    },
                    tooltip=(
                        f"<b>{row.get('zone_id', 'Zone')}</b> ({zone_type})<br>"
                        f"Severity: {row.get('severity', 'HIGH')}<br>"
                        f"Area: {row.get('area_m2', 0)} m²"
                    ),
                ).add_to(flood_group)
        except Exception:
            pass
    flood_group.add_to(m)

    # 2. Road Network Status: Blocked Roads (Red)
    access = spatial.get("accessibility_analysis", {})
    blocked_group = folium.FeatureGroup(name="Blocked Roads (Impassable)", show=True)
    for edge in access.get("blocked_edges", []):
        coords = edge.get("coordinates", [])
        if len(coords) >= 2:
            folium.PolyLine(
                locations=coords,
                color="#ff2a2a",
                weight=4,
                opacity=0.85,
                tooltip=f"BLOCKED ROAD ({edge.get('length_m', 0)} m)",
            ).add_to(blocked_group)
    blocked_group.add_to(m)

    # 3. Recommended Rescue Routes (Green)
    routes_group = folium.FeatureGroup(name="Recommended Rescue Routes", show=True)
    for route in access.get("routes", []):
        waypoints = route.get("waypoints", [])
        status = route.get("route_status", "ACCESSIBLE")
        if len(waypoints) >= 2:
            is_ground_ok = status == "ACCESSIBLE"
            folium.PolyLine(
                locations=waypoints,
                color="#00e676" if is_ground_ok else "#ffab00",
                weight=5,
                opacity=0.95,
                dash_array=None if is_ground_ok else "8, 8",
                tooltip=(
                    f"<b>Route to {route.get('cluster_id')}</b><br>"
                    f"Status: {status}<br>"
                    f"Origin: {route.get('origin_facility')}<br>"
                    f"Distance: {route.get('distance_m') or 'N/A'} m | "
                    f"ETA: {route.get('eta_minutes') or 'Boat/Air'} min"
                ),
            ).add_to(routes_group)
    routes_group.add_to(m)

    # 4. Hospitals, Shelters & Emergency Depots
    fac_group = folium.FeatureGroup(name="Hospitals & Emergency Depots", show=True)
    for fac in access.get("facilities", []):
        folium.Marker(
            location=[fac["latitude"], fac["longitude"]],
            popup=f"<b>{fac['name']}</b><br>Type: {fac['type']}",
            tooltip=f"🏥 {fac['name']}",
            icon=folium.Icon(color="blue", icon="plus-sign", prefix="glyphicon"),
        ).add_to(fac_group)
    fac_group.add_to(m)

    # 5. Georeferenced UAV Detections
    det_csv_path = Path(
        summary.get("artifacts", {}).get("detections_csv", OUTPUT_DIR / "detections.csv")
    )
    det_group = folium.FeatureGroup(name="UAV Georeferenced Detections", show=True)
    class_palette = {
        "person": "#ff5722",
        "vehicle": "#00b0ff",
        "building": "#ffd600",
        "flooded_zone": "#2979ff",
        "debris_damage": "#d50000",
    }
    if det_csv_path.exists():
        df_det = pd.read_csv(det_csv_path)
        if len(df_det) > 250:
            df_det = df_det.sample(250, random_state=42)
        for _, row in df_det.iterrows():
            cls = str(row["object_class"])
            col = class_palette.get(cls, "#ffffff")
            folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=6 if cls == "person" else 4,
                color=col,
                fill=True,
                fill_color=col,
                fill_opacity=0.85,
                tooltip=(
                    f"<b>{cls.upper()}</b> (Conf: {row['confidence']:.2f})<br>"
                    f"Frame: {row['frame_id']} | T: {row['timestamp']}s<br>"
                    f"Lat/Lon: {row['latitude']:.6f}, {row['longitude']:.6f}"
                ),
            ).add_to(det_group)
    det_group.add_to(m)

    # 6. Priority Cluster Callouts
    plan = summary.get("response_plan", {})
    for alloc in plan.get("allocations", []):
        lat, lon = alloc["target_coords"]
        folium.Marker(
            location=[lat, lon],
            popup=(
                f"<b>Priority #{alloc['priority_rank']} — {alloc['zone_id']}</b><br>"
                f"Risk: {alloc['risk_tier']} (Score: {alloc['priority_score']})<br>"
                f"Boats: {alloc['assigned_rescue_boats']} | "
                f"Ambulances: {alloc['assigned_ambulances']} | "
                f"Med Teams: {alloc['assigned_medical_teams']}"
            ),
            tooltip=f"🚨 Priority #{alloc['priority_rank']}: {alloc['zone_id']} ({alloc['risk_tier']})",
            icon=folium.Icon(
                color="red" if alloc["risk_tier"] == "CRITICAL" else "orange",
                icon="exclamation-sign",
                prefix="glyphicon",
            ),
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def main() -> None:
    st.set_page_config(
        page_title="Disaster Response AI Command Dashboard",
        page_icon="🛰️",
        layout="wide",
    )

    # Sidebar Controls
    with st.sidebar:
        st.title("🛰️ Mission Control")
        st.caption("PromptWars × TechSpark | ISRO Disaster Management Support")
        if st.button("🔄 Re-Run Full Pipeline", use_container_width=True):
            summary_data = _load_or_run_pipeline(force_rerun=True)
            st.success("Pipeline completed!")
        else:
            summary_data = _load_or_run_pipeline(force_rerun=False)

        st.divider()
        georef_eval = summary_data.get("georeferencing_eval", {})
        st.subheader("📐 Georeferencing QA")
        st.write(f"**Mean Positional Error:** `{georef_eval.get('mean_positional_error_m', 'N/A')} m`")
        st.write(f"**Target Threshold:** `<= {georef_eval.get('target_threshold_m', 10.0)} m`")
        if georef_eval.get("passed", True):
            st.success("PASSED (<= 10.0 m ISRO Spec)")
        else:
            st.error("EXCEEDED 10.0 m TARGET")

        st.divider()
        st.subheader("📥 Export Deliverables")
        for label, key, mime in [
            ("Download Detections (GeoJSON)", "detections_geojson", "application/geo+json"),
            ("Download Detections (CSV)", "detections_csv", "text/csv"),
            ("Download Agent Plan (JSON)", "response_plan_json", "application/json"),
        ]:
            fpath = Path(summary_data.get("artifacts", {}).get(key, ""))
            if fpath.exists():
                st.download_button(
                    label=label,
                    data=fpath.read_bytes(),
                    file_name=fpath.name,
                    mime=mime,
                    use_container_width=True,
                )

    # Header & Top KPI Cards
    st.title("Disaster Response AI — Command Dashboard")
    st.markdown(
        "Multimodal fusion of **Edge UAV Video Analytics**, **Photogrammetric Georeferencing**, "
        "**Multi-Temporal Satellite Change Detection**, and **5-Agent Resource Orchestration**."
    )

    kpis = summary_data.get("kpis", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Detections", f"{kpis.get('total_detections', 0):,}")
    c2.metric("Stranded People", f"{kpis.get('stranded_people', 0):,}")
    c3.metric("Damaged Structures", f"{kpis.get('damaged_structures', 0):,}")
    c4.metric(
        "Mean Georef Error (m)",
        f"{kpis.get('mean_georef_error_m', 0.0):.2f} m",
        delta="Target <= 10.0 m",
        delta_color="normal",
    )
    c5.metric("High-Priority Zones", f"{kpis.get('high_priority_zones', 0)}")

    st.divider()

    # Main Two-Column Tactical Workspace
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.subheader("🗺️ Situational Awareness & Accessible Rescue Routing")
        tactical_map = _build_tactical_map(summary_data)
        st_folium(tactical_map, width=None, height=560, returned_objects=[])

        sat_mask_path = Path(
            summary_data.get("artifacts", {}).get(
                "satellite_change_mask", OUTPUT_DIR / "satellite_change_mask.png"
            )
        )
        if sat_mask_path.exists():
            with st.expander("🛰️ Multi-Temporal Satellite Change Mask", expanded=False):
                st.image(
                    str(sat_mask_path),
                    caption="Post-Disaster Satellite Flood Inundation & Debris Change Overlay",
                    use_container_width=True,
                )

    with right_col:
        st.subheader("🎥 Edge-Annotated UAV Telemetry Feed")
        video_file = Path(
            summary_data.get("artifacts", {}).get("annotated_video", OUTPUT_DIR / "annotated_uav.mp4")
        )
        if video_file.exists():
            st.video(str(video_file))
        else:
            st.warning("Annotated UAV video not found. Click 'Re-Run Full Pipeline' in the sidebar.")

        st.subheader("🚑 Emergency Resource Deployment Plan")
        plan = summary_data.get("response_plan", {})
        allocations = plan.get("allocations", [])
        if allocations:
            df_alloc = pd.DataFrame(
                [
                    {
                        "Rank": f"#{a['priority_rank']}",
                        "Zone": a["zone_id"],
                        "Tier": a["risk_tier"],
                        "Score": a["priority_score"],
                        "Route": a["route_status"],
                        "Boats": a["assigned_rescue_boats"],
                        "Ambulances": a["assigned_ambulances"],
                        "Med Teams": a["assigned_medical_teams"],
                    }
                    for a in allocations
                ]
            )
            st.dataframe(df_alloc, use_container_width=True, hide_index=True)

            with st.expander("📋 Explainable Deployment Justifications", expanded=True):
                for a in allocations:
                    st.markdown(f"**{a['allocation_id']} ({a['zone_id']}):** {a['justification']}")

        st.subheader("🤖 5-Agent Collaborative Reasoning Trace")
        traces = plan.get("agent_traces", [])
        for trace in traces:
            with st.expander(
                f"Step {trace['step_order']}: {trace['agent_name']}",
                expanded=(trace["step_order"] in (4, 5)),
            ):
                for step_txt in trace.get("reasoning_steps", []):
                    st.markdown(f"- {step_txt}")
                st.json(trace.get("decisions", {}))


if __name__ == "__main__":
    main()