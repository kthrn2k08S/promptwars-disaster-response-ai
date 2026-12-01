"""
Step 7: Interactive Streamlit Command Dashboard.
High-craft, accessible dark geospatial command-center UI for Disaster Response AI (PromptWars x TechSpark):
- High-contrast dark palette (#0b0f17 canvas, #121926 cards, #f8fafc primary, #cbd5e1 secondary)
- @st.cache_data artifact loaders keyed by file mtime for snappy tab/filter interactions
- Left Command Sidebar (#070b12) with 5 navigation views, Georeferencing QA, and deliverable exports
- Top Mission Bar with local input.mp4 availability badge & one-click Run Disaster Analysis
- Geospatial Transparency Banner, 5 KPI Cards, Folium Map (collapsed LayerControl + Tactical Legend)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from branca.element import Element
from streamlit_folium import st_folium

from src.pipeline import run_pipeline

SAMPLE_DIR = Path("data/sample_uav")
DEFAULT_VIDEO_PATH = SAMPLE_DIR / "input.mp4"
UPLOADED_VIDEO_PATH = SAMPLE_DIR / "uploaded_input.mp4"
OUTPUT_DIR = Path("data/outputs")
SUMMARY_PATH = OUTPUT_DIR / "pipeline_summary.json"

NAV_ITEMS = [
    "Overview Dashboard",
    "Mission & Video Input",
    "Geo-Intelligence Map",
    "AI Agent Control Center",
    "Resource & Route Plan",
]


def _inject_command_center_css() -> None:
    """Apply high-contrast dark geospatial command-center CSS."""
    st.markdown(
        """
        <style>
        /* Core App Canvas & High-Contrast Typography */
        [data-testid="stAppViewContainer"],
        .stApp {
            background-color: #0b0f17;
            color: #f8fafc;
        }
        [data-testid="stHeader"] {
            background-color: rgba(11, 15, 23, 0.88);
            backdrop-filter: blur(10px);
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1500px;
        }
        h1, h2, h3, h4, h5 {
            color: #f8fafc !important;
            letter-spacing: -0.015em;
        }
        p, span, label, .stCaption, [data-testid="stCaptionContainer"] {
            color: #cbd5e1 !important;
        }

        /* Keyboard Focus Ring for Accessibility */
        button:focus-visible,
        input:focus-visible,
        select:focus-visible,
        [tabindex]:focus-visible {
            outline: 2px solid #38bdf8 !important;
            outline-offset: 2px !important;
        }

        /* Left Command Sidebar (#070b12) */
        [data-testid="stSidebar"] {
            background-color: #070b12;
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.35rem;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            margin: 0;
            transition: all 0.18s ease;
            cursor: pointer;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            border-color: rgba(14, 165, 233, 0.55);
            background: rgba(14, 165, 233, 0.10);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.26), rgba(2, 132, 199, 0.18));
            border: 1px solid #38bdf8;
            box-shadow: 0 0 16px rgba(14, 165, 233, 0.28);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #f8fafc !important;
            font-weight: 600 !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none;
        }

        /* Top Mission Bar */
        .mission-bar {
            background: linear-gradient(135deg, rgba(18, 25, 38, 0.98), rgba(11, 17, 30, 0.96));
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1rem 1.35rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
        }
        .mission-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
            line-height: 1.25;
        }
        .mission-tagline {
            font-size: 0.88rem;
            color: #cbd5e1;
            margin-top: 0.25rem;
        }

        /* High-Contrast Status Pills */
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.55rem;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(15, 23, 42, 0.9);
            color: #f8fafc;
            white-space: nowrap;
        }
        .pill-ok {
            border-color: rgba(52, 211, 153, 0.5);
            background: rgba(16, 185, 129, 0.16);
            color: #6ee7b7;
        }
        .pill-cyan {
            border-color: rgba(56, 189, 248, 0.5);
            background: rgba(14, 165, 233, 0.16);
            color: #7dd3fc;
        }
        .pill-warn {
            border-color: rgba(251, 191, 36, 0.5);
            background: rgba(245, 158, 11, 0.16);
            color: #fde68a;
        }
        .pill-err {
            border-color: rgba(248, 113, 113, 0.55);
            background: rgba(239, 68, 68, 0.18);
            color: #fca5a5;
        }

        /* Geospatial Transparency Banner */
        .geo-banner {
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.12), rgba(18, 25, 38, 0.94));
            border: 1px solid rgba(56, 189, 248, 0.32);
            border-left: 4px solid #38bdf8;
            border-radius: 12px;
            padding: 0.75rem 1.05rem;
            margin-bottom: 1rem;
            font-size: 0.85rem;
            color: #e2e8f0;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }
        .geo-banner strong {
            color: #f8fafc;
        }

        /* Elevated Containers & KPI Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #121926;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 14px !important;
        }
        [data-testid="stMetric"] {
            background-color: #121926;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-top: 2px solid rgba(56, 189, 248, 0.65);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            min-height: 110px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #cbd5e1 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.7rem !important;
            font-weight: 700 !important;
            color: #f8fafc !important;
            line-height: 1.2;
        }

        /* Justification Cards */
        .just-card {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-left: 3px solid #38bdf8;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .just-card-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 0.25rem;
        }
        .just-card-body {
            font-size: 0.84rem;
            color: #cbd5e1;
            line-height: 1.48;
        }
        [data-testid="stExpander"] {
            background-color: #121926;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _file_mtime(path: Path) -> float:
    """Return file mtime if it exists, else 0.0 for cache keying."""
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str: str, mtime: float) -> Dict[str, Any]:
    """Cached JSON loader invalidated automatically when file mtime changes."""
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    """Cached CSV loader invalidated automatically when file mtime changes."""
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _read_geojson_cached(path_str: str, mtime: float) -> gpd.GeoDataFrame:
    """Cached GeoJSON loader invalidated automatically when file mtime changes."""
    return gpd.read_file(path_str)


@st.cache_data(show_spinner=False)
def _read_bytes_cached(path_str: str, mtime: float) -> bytes:
    """Cached binary file loader for download buttons."""
    return Path(path_str).read_bytes()


def _format_size(path: Path) -> str:
    """Return human-readable file size."""
    size_bytes = path.stat().st_size
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _load_cached_summary() -> Optional[Dict[str, Any]]:
    """Load cached pipeline summary from disk if present."""
    if SUMMARY_PATH.exists():
        return _read_json_cached(str(SUMMARY_PATH), _file_mtime(SUMMARY_PATH))
    return None


def _execute_pipeline(video_path: Path) -> Dict[str, Any]:
    """Execute end-to-end disaster response pipeline, clear artifact caches, and store state."""
    with st.spinner(f"Running End-to-End UAV + Satellite + 5-Agent Pipeline on `{video_path.name}`..."):
        summary = run_pipeline(video_path=video_path)
    st.cache_data.clear()
    st.session_state["summary_data"] = summary
    st.session_state["active_video_path"] = str(video_path)
    st.session_state["active_video_name"] = video_path.name
    return summary


def _build_tactical_map(
    summary: Dict[str, Any],
    allowed_classes: Optional[List[str]] = None,
    allowed_tiers: Optional[List[str]] = None,
) -> folium.Map:
    """Build Folium geospatial intelligence map with collapsed layer control & bottom-left Tactical Legend."""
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
            gdf_flood = _read_geojson_cached(str(flood_geojson_path), _file_mtime(flood_geojson_path))
            for _, row in gdf_flood.iterrows():
                zone_type = row.get("zone_type", "flood_inundation")
                fill_col = "#1e90ff" if zone_type == "flood_inundation" else "#ff6b35"
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda _, col=fill_col: {
                        "fillColor": col,
                        "color": col,
                        "weight": 2,
                        "fillOpacity": 0.30,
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
                color="#ef4444",
                weight=4,
                opacity=0.85,
                tooltip=f"BLOCKED ROAD ({edge.get('length_m', 0)} m)",
            ).add_to(blocked_group)
    blocked_group.add_to(m)

    # 3. Recommended Rescue Routes (Emerald / Amber)
    routes_group = folium.FeatureGroup(name="Recommended Rescue Routes", show=True)
    for route in access.get("routes", []):
        waypoints = route.get("waypoints", [])
        status = route.get("route_status", "ACCESSIBLE")
        if len(waypoints) >= 2:
            is_ground_ok = status == "ACCESSIBLE"
            folium.PolyLine(
                locations=waypoints,
                color="#10b981" if is_ground_ok else "#f59e0b",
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

    # 5. Georeferenced UAV Detections (with optional Object Class filter)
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
        df_det = _read_csv_cached(str(det_csv_path), _file_mtime(det_csv_path))
        if allowed_classes is not None:
            df_det = df_det[df_det["object_class"].isin(allowed_classes)]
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

    # 6. Priority Cluster Callouts (with optional Risk Tier filter)
    plan = summary.get("response_plan", {})
    for alloc in plan.get("allocations", []):
        if allowed_tiers is not None and alloc.get("risk_tier") not in allowed_tiers:
            continue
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

    folium.LayerControl(collapsed=True).add_to(m)

    # High-Contrast Bottom-Left Tactical Legend Overlay
    legend_html = """
    <div role="region" aria-label="Map Tactical Legend" style="
        position: fixed;
        bottom: 18px;
        left: 18px;
        z-index: 999;
        background: rgba(7, 11, 18, 0.92);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 10px 12px;
        color: #f8fafc;
        font-family: Inter, system-ui, sans-serif;
        font-size: 11.5px;
        line-height: 1.55;
        box-shadow: 0 8px 20px rgba(0,0,0,0.45);
        min-width: 175px;
    ">
        <div style="font-weight:700; font-size:11px; letter-spacing:0.06em; color:#7dd3fc; margin-bottom:5px; text-transform:uppercase;">
            Tactical Legend
        </div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#1e90ff;margin-right:6px;"></span>Flood Inundation</div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ff6b35;margin-right:6px;"></span>Structural Debris</div>
        <div><span style="display:inline-block;width:12px;height:3px;background:#ef4444;margin-right:6px;vertical-align:middle;"></span>Blocked Road</div>
        <div><span style="display:inline-block;width:12px;height:3px;background:#10b981;margin-right:6px;vertical-align:middle;"></span>Rescue Route</div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ff5722;margin-right:6px;"></span>Stranded Person</div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#00b0ff;margin-right:6px;"></span>Vehicle / Facility</div>
    </div>
    """
    m.get_root().html.add_child(Element(legend_html))
    return m


def _render_kpi_row(summary_data: Dict[str, Any]) -> None:
    """Render 5 equal-width tactical KPI cards."""
    kpis = summary_data.get("kpis", {})
    georef_eval = summary_data.get("georeferencing_eval", {})
    sla_passed = georef_eval.get("passed", True)

    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    c1.metric(
        "Total Detections",
        f"{kpis.get('total_detections', 0):,}",
        help="Total georeferenced objects and hazard regions detected across UAV frames.",
    )
    c2.metric(
        "Stranded People",
        f"{kpis.get('stranded_people', 0):,}",
        help="Count of person detections requiring rescue prioritization.",
    )
    c3.metric(
        "Damaged Structures",
        f"{kpis.get('damaged_structures', 0):,}",
        help="Combined count of building and debris_damage detections.",
    )
    c4.metric(
        "Mean Georef Error (m)",
        f"{kpis.get('mean_georef_error_m', 0.0):.2f} m",
        delta="SLA <= 10.0 m" if sla_passed else "Exceeded 10.0 m",
        delta_color="normal" if sla_passed else "inverse",
        help="Mean Haversine positional error across Ground Control Points (ISRO target <= 10.0 m).",
    )
    c5.metric(
        "High-Priority Zones",
        f"{kpis.get('high_priority_zones', 0)}",
        help="Number of disaster zones classified as CRITICAL or HIGH risk tier.",
    )


def _render_video_and_exports(summary_data: Dict[str, Any]) -> None:
    """Render annotated UAV video player and deliverable export buttons."""
    with st.container(border=True):
        st.markdown("#### 🎥 Edge-Annotated UAV Telemetry Feed")
        st.caption(
            "YOLOv8n + HSV hazard segmentation overlay showing detected persons, vehicles, buildings, floodwater, and debris."
        )
        video_file = Path(
            summary_data.get("artifacts", {}).get("annotated_video", OUTPUT_DIR / "annotated_uav.mp4")
        )
        if video_file.exists():
            st.video(str(video_file))
            kpis = summary_data.get("kpis", {})
            st.caption(
                f"Output file: `{video_file}` ({_format_size(video_file)}) | "
                f"Detections: **{kpis.get('total_detections', 0):,}** | "
                f"Damaged Structures: **{kpis.get('damaged_structures', 0):,}**"
            )
        else:
            st.warning("Annotated UAV video not found. Click **Run Disaster Analysis** above.")

        st.divider()
        st.caption("Download Pipeline Deliverables (GeoJSON, CSV, JSON)")
        e1, e2, e3 = st.columns(3)
        for col, lbl, key, mime, tip in [
            (e1, "⬇️ GeoJSON", "detections_geojson", "application/geo+json", "Download georeferenced detections as GeoJSON."),
            (e2, "⬇️ CSV", "detections_csv", "text/csv", "Download georeferenced detections table as CSV."),
            (e3, "⬇️ JSON Plan", "response_plan_json", "application/json", "Download 5-agent mission response plan as JSON."),
        ]:
            fpath = Path(summary_data.get("artifacts", {}).get(key, ""))
            if fpath.exists():
                col.download_button(
                    label=lbl,
                    data=_read_bytes_cached(str(fpath), _file_mtime(fpath)),
                    file_name=fpath.name,
                    mime=mime,
                    use_container_width=True,
                    help=tip,
                    key=f"card_export_{key}",
                )
            else:
                col.button(lbl, disabled=True, use_container_width=True, help=tip, key=f"card_dis_{key}")


def _render_deployment_section(summary_data: Dict[str, Any]) -> None:
    """Render Emergency Resource Deployment table and justification cards."""
    plan = summary_data.get("response_plan", {})
    allocations = plan.get("allocations", [])
    with st.container(border=True):
        st.markdown("#### 🚑 Emergency Resource Deployment Plan")
        st.caption(
            "Priority-ranked dispatch table generated by the 5-agent orchestrator, balancing stranded population, structural damage, and road blockage."
        )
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

            st.markdown("##### 📋 Explainable Dispatch Justifications")
            j_cols = st.columns(2, gap="medium")
            for idx, a in enumerate(allocations):
                with j_cols[idx % 2]:
                    st.markdown(
                        f"""
                        <div class="just-card">
                            <div class="just-card-title">
                                {a['allocation_id']} — {a['zone_id']} ({a['risk_tier']} | Score: {a['priority_score']})
                            </div>
                            <div class="just-card-body">{a['justification']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No resource allocations generated yet. Run the pipeline to populate dispatch recommendations.")


def _render_agent_trace_section(summary_data: Dict[str, Any]) -> None:
    """Render 5-Agent Collaborative Reasoning Trace."""
    plan = summary_data.get("response_plan", {})
    traces = plan.get("agent_traces", [])
    with st.container(border=True):
        st.markdown("#### 🤖 5-Agent Collaborative Reasoning Trace")
        st.caption(
            "Step-by-step audit trail across ImageInterpretation, DamageAssessment, SpatialReasoning, Prioritisation, and ResourcePlanning agents."
        )
        if traces:
            for trace in traces:
                with st.expander(
                    f"Step {trace['step_order']}: {trace['agent_name']}",
                    expanded=(trace["step_order"] in (4, 5)),
                ):
                    for step_txt in trace.get("reasoning_steps", []):
                        st.markdown(f"- {step_txt}")
                    st.json(trace.get("decisions", {}))
        else:
            st.info("No 5-agent reasoning trace available.")


def _render_video_input_studio() -> Path:
    """Render video source selector and return the active video Path."""
    default_exists = DEFAULT_VIDEO_PATH.exists()
    with st.container(border=True):
        st.markdown("#### 🎥 Mission Video Source & Upload Controls")
        if default_exists:
            st.markdown(
                f'<span class="status-pill pill-ok">✅ Already available: data/sample_uav/input.mp4 '
                f'({_format_size(DEFAULT_VIDEO_PATH)})</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill pill-warn">⚠️ data/sample_uav/input.mp4 not found (synthetic fallback enabled)</span>',
                unsafe_allow_html=True,
            )

        st.write("")
        source_choice = st.radio(
            "Select UAV Video Source",
            options=[
                "Use Existing Sample Video (data/sample_uav/input.mp4)",
                "Upload Custom UAV Video (.mp4 / .mov / .avi)",
            ],
            index=0 if default_exists else 1,
            horizontal=True,
            help="Choose the pre-loaded local UAV clip or upload your own drone video for analysis.",
        )

        selected_path = DEFAULT_VIDEO_PATH
        if source_choice.startswith("Upload"):
            uploaded = st.file_uploader(
                "Upload Custom UAV Video (.mp4, .mov, .avi)",
                type=["mp4", "mov", "avi"],
                help="Uploaded video bytes are saved to data/sample_uav/uploaded_input.mp4 before running the pipeline.",
            )
            if uploaded is not None:
                SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
                UPLOADED_VIDEO_PATH.write_bytes(uploaded.getbuffer())
                selected_path = UPLOADED_VIDEO_PATH
                st.success(
                    f"Saved uploaded video `{uploaded.name}` → `{UPLOADED_VIDEO_PATH}` "
                    f"({_format_size(UPLOADED_VIDEO_PATH)})"
                )
            elif UPLOADED_VIDEO_PATH.exists():
                selected_path = UPLOADED_VIDEO_PATH
                st.info(f"Using previously uploaded video: `{UPLOADED_VIDEO_PATH}` ({_format_size(UPLOADED_VIDEO_PATH)})")
            else:
                st.warning("Upload a video file above, or switch to the existing sample video.")

        st.session_state["selected_video_path"] = str(selected_path)
        return selected_path


def main() -> None:
    st.set_page_config(
        page_title="Disaster Response AI — Command Center",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_command_center_css()

    # Initialize session state from cached disk summary
    if "summary_data" not in st.session_state:
        cached = _load_cached_summary()
        if cached is not None:
            st.session_state["summary_data"] = cached
        else:
            _execute_pipeline(DEFAULT_VIDEO_PATH)

    if "selected_video_path" not in st.session_state:
        st.session_state["selected_video_path"] = str(DEFAULT_VIDEO_PATH)

    summary_data: Dict[str, Any] = st.session_state["summary_data"]
    georef_eval = summary_data.get("georeferencing_eval", {})
    sla_passed = georef_eval.get("passed", True)
    mean_err = float(georef_eval.get("mean_positional_error_m", 0.0))

    # 1. Left Command Sidebar
    with st.sidebar:
        st.markdown("### 🛰️ TACTICAL DISPATCH")
        st.caption("PromptWars × TechSpark | ISRO Disaster Support")
        st.divider()

        active_nav = st.radio(
            "Command Navigation",
            options=NAV_ITEMS,
            index=0,
            label_visibility="collapsed",
            help="Navigate between Overview, Video Input, Geo-Intelligence Map, AI Agents, and Resource Plan.",
        )

        st.divider()
        st.markdown("#### 📐 Georeferencing QA")
        st.write(f"**Mean Error:** `{mean_err:.2f} m`")
        st.write(f"**Target SLA:** `<= {georef_eval.get('target_threshold_m', 10.0)} m`")
        if sla_passed:
            st.success("PASSED (<= 10.0 m Target)")
        else:
            st.error("EXCEEDED 10.0 m TARGET")

        st.divider()
        st.markdown("#### 📥 Export Deliverables")
        for label, key, mime, tip in [
            ("Detections (GeoJSON)", "detections_geojson", "application/geo+json", "Download GeoJSON detections."),
            ("Detections (CSV)", "detections_csv", "text/csv", "Download CSV detections."),
            ("Response Plan (JSON)", "response_plan_json", "application/json", "Download 5-agent response plan JSON."),
        ]:
            fpath = Path(summary_data.get("artifacts", {}).get(key, ""))
            if fpath.exists():
                st.download_button(
                    label=label,
                    data=_read_bytes_cached(str(fpath), _file_mtime(fpath)),
                    file_name=fpath.name,
                    mime=mime,
                    use_container_width=True,
                    help=tip,
                )

    # 2. Top Mission Bar
    default_exists = DEFAULT_VIDEO_PATH.exists()
    active_vid = Path(st.session_state["selected_video_path"])
    with st.container():
        top_left, top_right = st.columns([3.0, 1.0], vertical_alignment="center")
        with top_left:
            avail_pill = (
                f'<span class="status-pill pill-ok">✅ Already available: data/sample_uav/input.mp4 ({_format_size(DEFAULT_VIDEO_PATH)})</span>'
                if default_exists
                else '<span class="status-pill pill-warn">⚠️ Local input.mp4 missing (synthetic fallback)</span>'
            )
            sla_pill = (
                f'<span class="status-pill pill-ok">📐 Georef SLA: {mean_err:.2f}m <= 10.0m</span>'
                if sla_passed
                else f'<span class="status-pill pill-err">📐 Georef SLA: {mean_err:.2f}m > 10.0m</span>'
            )
            st.markdown(
                f"""
                <div class="mission-bar">
                    <div class="mission-title">🛰️ Disaster Response AI — Command Center</div>
                    <div class="mission-tagline">
                        Multimodal UAV Vision, Photogrammetric Georeferencing, Satellite Change Detection & 5-Agent Dispatch
                    </div>
                    <div class="pill-row">
                        {avail_pill}
                        <span class="status-pill pill-cyan">🎥 Active Source: {active_vid.name}</span>
                        {sla_pill}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_right:
            if st.button(
                "🚀 Run Disaster Analysis",
                type="primary",
                use_container_width=True,
                help="Run the end-to-end disaster pipeline on the active UAV video and refresh all outputs.",
            ):
                _execute_pipeline(active_vid)
                st.rerun()

    # 3. Geospatial Transparency Banner
    access = summary_data.get("spatial_context", {}).get("accessibility_analysis", {})
    sat = summary_data.get("spatial_context", {}).get("satellite_analysis", {})
    osm_src = access.get("osm_source", "OpenStreetMap / Local Grid")
    st.markdown(
        f"""
        <div class="geo-banner" role="status">
            <div>
                <strong>🌐 Geospatial Transparency:</strong> Basemap <code>CartoDB Dark / OpenStreetMap</code> &nbsp;|&nbsp;
                Road Network: <code>{osm_src}</code> &nbsp;|&nbsp;
                Blocked Roads: <strong>{access.get('blocked_road_count', 0)}/{access.get('total_road_segments', 0)}</strong>
                ({access.get('road_blockage_pct', 0)}%) &nbsp;|&nbsp;
                Satellite Zones: <strong>{sat.get('total_affected_zones', 0)}</strong>
            </div>
            <div>
                <strong>ISRO Positional Accuracy:</strong> <code>{mean_err:.2f} m</code> (RMSE: <code>{georef_eval.get('rmse_m', 0.0):.2f} m</code>, Target <code>&lt;= 10.0 m</code>)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. 5 KPI Metric Cards
    _render_kpi_row(summary_data)
    st.write("")

    # 5. View Routing
    if active_nav == "Overview Dashboard":
        left_col, right_col = st.columns([1.15, 1.0], gap="large")
        with left_col:
            with st.container(border=True):
                st.markdown("#### 🗺️ Geo-Intelligence & Rescue Routing")
                st.caption(
                    f"Interactive WGS84 map showing {sat.get('total_affected_zones', 0)} satellite hazard zones, "
                    f"{access.get('blocked_road_count', 0)} blocked road segments, and {len(access.get('routes', []))} computed rescue routes."
                )
                tactical_map = _build_tactical_map(summary_data)
                st_folium(tactical_map, width=None, height=500, returned_objects=[])
        with right_col:
            _render_video_and_exports(summary_data)

        st.write("")
        _render_deployment_section(summary_data)

    elif active_nav == "Mission & Video Input":
        selected_vid = _render_video_input_studio()
        c_run, c_info = st.columns([1.0, 2.0], vertical_alignment="center")
        with c_run:
            if st.button(
                "▶️ Execute Pipeline on Selected Video",
                type="primary",
                use_container_width=True,
                help="Run Steps 3-6 on the selected video file and save all outputs to data/outputs/.",
            ):
                _execute_pipeline(selected_vid)
                st.rerun()
        with c_info:
            st.caption(
                f"Active target: `{selected_vid}` → outputs saved to `data/outputs/` "
                "(`detections.geojson`, `detections.csv`, `annotated_uav.mp4`, `response_plan.json`)."
            )
        st.write("")
        _render_video_and_exports(summary_data)

    elif active_nav == "Geo-Intelligence Map":
        with st.container(border=True):
            st.markdown("#### 🗺️ Geo-Intelligence Map & Tactical Filters")
            st.caption(
                "Filter georeferenced UAV detections by object class or priority clusters by risk tier. "
                "Use the top-right layer button to toggle map overlays."
            )
            f1, f2 = st.columns(2)
            all_classes = ["person", "vehicle", "building", "flooded_zone", "debris_damage"]
            all_tiers = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
            sel_classes = f1.multiselect(
                "Filter Object Class",
                options=all_classes,
                default=all_classes,
                help="Select which UAV detection classes to display on the map.",
            )
            sel_tiers = f2.multiselect(
                "Filter Risk Tier",
                options=all_tiers,
                default=all_tiers,
                help="Select which priority cluster risk tiers to display as callout markers.",
            )

            tactical_map = _build_tactical_map(
                summary_data,
                allowed_classes=sel_classes,
                allowed_tiers=sel_tiers,
            )
            st_folium(tactical_map, width=None, height=600, returned_objects=[])

    elif active_nav == "AI Agent Control Center":
        _render_agent_trace_section(summary_data)
        st.write("")
        qa_left, qa_right = st.columns([1.0, 1.1], gap="large")
        with qa_left:
            with st.container(border=True):
                st.markdown("#### 🛰️ Multi-Temporal Satellite Change Mask")
                st.caption(
                    f"Affected zones: **{sat.get('total_affected_zones', 0)}** | "
                    f"Total affected area: **{sat.get('total_affected_area_m2', 0.0):,.1f} m²**"
                )
                sat_mask_path = Path(
                    summary_data.get("artifacts", {}).get(
                        "satellite_change_mask", OUTPUT_DIR / "satellite_change_mask.png"
                    )
                )
                if sat_mask_path.exists():
                    st.image(
                        str(sat_mask_path),
                        caption="Red-orange overlay highlights pre/post-disaster flood inundation and structural debris changes.",
                        use_container_width=True,
                    )
                else:
                    st.info("Satellite change mask not found.")
        with qa_right:
            with st.container(border=True):
                st.markdown("#### 📐 Ground Control Point (GCP) Accuracy")
                st.caption(
                    f"Positional error across {georef_eval.get('num_gcps', 0)} GCPs "
                    f"(Mean: {mean_err:.2f} m, RMSE: {georef_eval.get('rmse_m', 0.0):.2f} m, Target <= 10.0 m)."
                )
                gcp_details = georef_eval.get("gcp_details", [])
                if gcp_details:
                    st.dataframe(pd.DataFrame(gcp_details), use_container_width=True, hide_index=True)
                else:
                    st.info("No GCP records available.")

    elif active_nav == "Resource & Route Plan":
        _render_deployment_section(summary_data)
        st.write("")
        routes = access.get("routes", [])
        with st.container(border=True):
            st.markdown("#### 🛣️ Computed Rescue Corridors")
            st.caption("Shortest accessible paths from emergency facilities to priority disaster clusters.")
            if routes:
                df_routes = pd.DataFrame(
                    [
                        {
                            "Cluster": r.get("cluster_id"),
                            "Urgency": r.get("urgency_score"),
                            "Origin Facility": r.get("origin_facility"),
                            "Status": r.get("route_status"),
                            "Distance (m)": r.get("distance_m") or "Air/Boat",
                            "ETA (min)": r.get("eta_minutes") or "Air/Boat",
                        }
                        for r in routes
                    ]
                )
                st.dataframe(df_routes, use_container_width=True, hide_index=True)
            else:
                st.info("No rescue routes computed yet.")


if __name__ == "__main__":
    main()
