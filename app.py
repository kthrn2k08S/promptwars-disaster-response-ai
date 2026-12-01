"""
Step 7: Interactive Streamlit Command Dashboard.
Executive Emergency Command Center for Disaster Response AI (PromptWars x TechSpark):
- High-contrast WCAG-accessible dark tactical palette (#070b12 sidebar, #0f172a panels, #f8fafc / #cbd5e1 text)
- Top Mission Bar with Sample UAV Telemetry Ready badge, video source selector/uploader, and Run Disaster Analysis
- 4 Focused Workspace Tabs:
  1. Live Tactical Map & Video Feed
  2. Resource Dispatch & Route Intelligence
  3. 5-Agent Reasoning & What-If Simulator
  4. Satellite Change, Georeferencing QA & Exports (with Automated SITREP Generator)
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

from src.agent_orchestrator import generate_sitrep, run_agent_orchestration
from src.pipeline import run_pipeline

SAMPLE_DIR = Path("data/sample_uav")
DEFAULT_VIDEO_PATH = SAMPLE_DIR / "input.mp4"
UPLOADED_VIDEO_PATH = SAMPLE_DIR / "uploaded_input.mp4"
OUTPUT_DIR = Path("data/outputs")
SUMMARY_PATH = OUTPUT_DIR / "pipeline_summary.json"


def _inject_command_css() -> None:
    """Apply high-contrast dark tactical command design system CSS."""
    st.markdown(
        """
        <style>
        /* Core Canvas & WCAG-Compliant Contrast */
        [data-testid="stAppViewContainer"],
        .stApp {
            background-color: #070b12;
            color: #f8fafc;
        }
        [data-testid="stHeader"] {
            background-color: rgba(7, 11, 18, 0.9);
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

        /* Accessible Keyboard Focus Ring */
        button:focus-visible,
        input:focus-visible,
        select:focus-visible,
        [tabindex]:focus-visible {
            outline: 2px solid #38bdf8 !important;
            outline-offset: 2px !important;
        }

        /* Obsidian Sidebar (#070b12) */
        [data-testid="stSidebar"] {
            background-color: #070b12;
            border-right: 1px solid rgba(148, 163, 184, 0.2);
        }

        /* Top Mission Header Bar */
        .mission-bar {
            background: linear-gradient(135deg, #0f172a, #121c30);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1rem 1.35rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
        }
        .mission-title {
            font-size: 1.48rem;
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
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.6rem;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15, 23, 42, 0.92);
            color: #f8fafc;
            white-space: nowrap;
        }
        .pill-ok {
            border-color: rgba(52, 211, 153, 0.55);
            background: rgba(16, 185, 129, 0.16);
            color: #6ee7b7;
        }
        .pill-cyan {
            border-color: rgba(56, 189, 248, 0.55);
            background: rgba(14, 165, 233, 0.16);
            color: #7dd3fc;
        }
        .pill-warn {
            border-color: rgba(251, 191, 36, 0.55);
            background: rgba(245, 158, 11, 0.16);
            color: #fde68a;
        }
        .pill-err {
            border-color: rgba(248, 113, 113, 0.55);
            background: rgba(239, 68, 68, 0.18);
            color: #fca5a5;
        }

        /* Elevated Panels (#0f172a) */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #0f172a;
            border: 1px solid rgba(148, 163, 184, 0.2) !important;
            border-radius: 14px !important;
        }

        /* KPI Cards */
        [data-testid="stMetric"] {
            background-color: #0f172a;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-top: 2px solid #38bdf8;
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

        /* Workspace Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background-color: #0f172a;
            padding: 0.4rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #cbd5e1;
            font-weight: 600;
            padding: 0.5rem 1rem;
        }
        .stTabs [aria-selected="true"] {
            background-color: rgba(14, 165, 233, 0.2) !important;
            color: #7dd3fc !important;
            border: 1px solid rgba(56, 189, 248, 0.45);
        }

        /* Tactical Legend & Justification Cards */
        .legend-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.65rem;
        }
        .legend-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.76rem;
            color: #f8fafc;
            background: rgba(15, 23, 42, 0.95);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 8px;
            padding: 0.25rem 0.6rem;
        }
        .dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
        }
        .just-card {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.22);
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
            background-color: #0f172a;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _file_mtime(path: Path) -> float:
    """Return file modification timestamp for cache invalidation."""
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str: str, mtime: float) -> Dict[str, Any]:
    """Cached JSON artifact loader."""
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    """Cached CSV artifact loader."""
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _read_geojson_cached(path_str: str, mtime: float) -> gpd.GeoDataFrame:
    """Cached GeoJSON artifact loader."""
    return gpd.read_file(path_str)


@st.cache_data(show_spinner=False)
def _read_bytes_cached(path_str: str, mtime: float) -> bytes:
    """Cached binary artifact loader for download buttons."""
    return Path(path_str).read_bytes()


def _format_size(path: Path) -> str:
    """Return human-readable file size."""
    size_bytes = path.stat().st_size
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _load_cached_summary() -> Optional[Dict[str, Any]]:
    """Load cached pipeline summary from disk if available."""
    if SUMMARY_PATH.exists():
        return _read_json_cached(str(SUMMARY_PATH), _file_mtime(SUMMARY_PATH))
    return None


def _execute_pipeline(video_path: Path) -> Dict[str, Any]:
    """Execute Steps 3-6 with real-time status feedback and refresh caches."""
    with st.status(f"Executing Disaster Response Pipeline on `{video_path.name}`...", expanded=True) as status:
        st.write("Step 3: Running YOLOv8n + HSV hazard detection & annotating UAV video...")
        st.write("Step 4: Photogrammetric georeferencing & <=10.0m GCP validation...")
        st.write("Step 5: Multi-temporal satellite change & OSM road accessibility analysis...")
        st.write("Step 6: 5-Agent decision orchestration & SITREP generation...")
        summary = run_pipeline(video_path=video_path)
        status.update(label="Pipeline execution complete — all deliverables updated!", state="complete", expanded=False)
    st.cache_data.clear()
    st.session_state["summary_data"] = summary
    st.session_state["active_video_path"] = str(video_path)
    st.session_state["active_video_name"] = video_path.name
    return summary


def _build_tactical_map(
    summary: Dict[str, Any],
    allowed_classes: Optional[List[str]] = None,
    risk_tier_filter: str = "ALL",
) -> folium.Map:
    """Build Folium geospatial intelligence map with collapsed layer control & Tactical Legend."""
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

    # 2. Blocked Roads (Red)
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

    # 4. Hospitals & Emergency Depots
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

    # 6. Priority Cluster Callouts
    plan = summary.get("response_plan", {})
    for alloc in plan.get("allocations", []):
        if risk_tier_filter != "ALL" and alloc.get("risk_tier") != risk_tier_filter:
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

    legend_html = """
    <div role="region" aria-label="Tactical Map Legend" style="
        position: fixed; bottom: 16px; left: 16px; z-index: 999;
        background: rgba(7, 11, 18, 0.92); backdrop-filter: blur(8px);
        border: 1px solid rgba(148, 163, 184, 0.28); border-radius: 10px;
        padding: 9px 12px; color: #f8fafc; font-family: Inter, system-ui, sans-serif;
        font-size: 11.5px; line-height: 1.5; box-shadow: 0 8px 20px rgba(0,0,0,0.45);
    ">
        <div style="font-weight:700; font-size:10.5px; letter-spacing:0.06em; color:#7dd3fc; margin-bottom:4px; text-transform:uppercase;">
            Tactical Legend
        </div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#1e90ff;margin-right:6px;"></span>Flood Zone</div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ff6b35;margin-right:6px;"></span>Debris Zone</div>
        <div><span style="display:inline-block;width:12px;height:3px;background:#ef4444;margin-right:6px;vertical-align:middle;"></span>Blocked Road</div>
        <div><span style="display:inline-block;width:12px;height:3px;background:#10b981;margin-right:6px;vertical-align:middle;"></span>Rescue Route</div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ff5722;margin-right:6px;"></span>Person</div>
        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#00b0ff;margin-right:6px;"></span>Vehicle / Facility</div>
    </div>
    """
    m.get_root().html.add_child(Element(legend_html))
    return m


def main() -> None:
    st.set_page_config(
        page_title="Disaster Response AI — Emergency Command Center",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_command_css()

    if "summary_data" not in st.session_state:
        cached = _load_cached_summary()
        if cached is not None:
            st.session_state["summary_data"] = cached
        else:
            _execute_pipeline(DEFAULT_VIDEO_PATH)

    if "selected_video_path" not in st.session_state:
        st.session_state["selected_video_path"] = str(DEFAULT_VIDEO_PATH)

    summary_data: Dict[str, Any] = st.session_state["summary_data"]
    kpis = summary_data.get("kpis", {})
    georef_eval = summary_data.get("georeferencing_eval", {})
    spatial = summary_data.get("spatial_context", {})
    access = spatial.get("accessibility_analysis", {})
    sat = spatial.get("satellite_analysis", {})
    plan = summary_data.get("response_plan", {})

    sla_passed = georef_eval.get("passed", True)
    mean_err = float(georef_eval.get("mean_positional_error_m", 0.0))
    default_exists = DEFAULT_VIDEO_PATH.exists()

    # ------------------------------------------------------------------
    # Left Obsidian Sidebar: Video Input Workflow & Quick QA/Exports
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🛰️ COMMAND CONTROL")
        st.caption("PromptWars × TechSpark | Emergency Response AI")
        st.divider()

        st.markdown("#### 🎥 UAV Video Input")
        if default_exists:
            st.success(f"Sample UAV Telemetry Ready: `{DEFAULT_VIDEO_PATH}` ({_format_size(DEFAULT_VIDEO_PATH)})")
        else:
            st.warning("Local `data/sample_uav/input.mp4` missing — synthetic UAV fallback enabled.")

        source_mode = st.radio(
            "Select UAV Video Source",
            options=[
                "Use Sample Video (data/sample_uav/input.mp4)",
                "Upload Custom UAV Video",
            ],
            index=0 if default_exists else 1,
            help="Choose the local sample UAV video or upload your own .mp4/.mov/.avi drone recording.",
        )

        selected_video: Optional[Path] = DEFAULT_VIDEO_PATH
        if source_mode == "Upload Custom UAV Video":
            uploaded_file = st.file_uploader(
                "Upload Custom UAV Video (.mp4, .mov, .avi)",
                type=["mp4", "mov", "avi"],
                help="Uploaded video bytes are saved to data/sample_uav/uploaded_input.mp4.",
            )
            if uploaded_file is not None:
                SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
                UPLOADED_VIDEO_PATH.write_bytes(uploaded_file.getbuffer())
                selected_video = UPLOADED_VIDEO_PATH
                st.info(f"Uploaded `{uploaded_file.name}` ({_format_size(UPLOADED_VIDEO_PATH)})")
            elif UPLOADED_VIDEO_PATH.exists():
                selected_video = UPLOADED_VIDEO_PATH
                st.caption(f"Using saved upload: `{UPLOADED_VIDEO_PATH}`")
            else:
                selected_video = None

        if selected_video is not None:
            st.session_state["selected_video_path"] = str(selected_video)

        if st.button(
            "🚀 Run Disaster Analysis",
            type="primary",
            use_container_width=True,
            help="Run Steps 3-6 on the selected UAV video and refresh all dashboard outputs.",
            key="sidebar_run_btn",
        ):
            if selected_video is None:
                st.warning("Please upload a video file first.")
            else:
                _execute_pipeline(selected_video)
                st.rerun()

        st.divider()
        st.markdown("#### 📐 Georeferencing SLA")
        st.write(f"**Mean Error:** `{mean_err:.2f} m`")
        st.write(f"**Target Spec:** `<= {georef_eval.get('target_threshold_m', 10.0)} m`")
        if sla_passed:
            st.success("PASSED (<= 10.0 m ISRO Spec)")
        else:
            st.error("EXCEEDED 10.0 m TARGET")

        st.divider()
        st.markdown("#### 📥 Quick Deliverable Exports")
        for label, key, mime, tip in [
            ("GeoJSON Detections", "detections_geojson", "application/geo+json", "Download georeferenced detections in GeoJSON format."),
            ("CSV Detections", "detections_csv", "text/csv", "Download georeferenced detections table as CSV."),
            ("Agent Plan (JSON)", "response_plan_json", "application/json", "Download 5-agent dispatch plan JSON."),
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
                    key=f"sb_dl_{key}",
                )

    # ------------------------------------------------------------------
    # Top Mission Header Bar
    # ------------------------------------------------------------------
    active_vid = Path(st.session_state["selected_video_path"])
    top_left, top_right = st.columns([3.2, 1.0], vertical_alignment="center")
    with top_left:
        avail_badge = (
            f'<span class="status-pill pill-ok">✅ Sample UAV Telemetry Ready: data/sample_uav/input.mp4 ({_format_size(DEFAULT_VIDEO_PATH)})</span>'
            if default_exists
            else '<span class="status-pill pill-warn">⚠️ Synthetic UAV Telemetry Mode</span>'
        )
        sla_badge = (
            f'<span class="status-pill pill-ok">📐 Georef SLA: {mean_err:.2f}m <= 10.0m</span>'
            if sla_passed
            else f'<span class="status-pill pill-err">📐 Georef SLA: {mean_err:.2f}m > 10.0m</span>'
        )
        st.markdown(
            f"""
            <div class="mission-bar">
                <div class="mission-title">🛰️ Disaster Response AI — Emergency Command Center</div>
                <div class="mission-tagline">
                    Edge UAV Vision · Photogrammetric Georeferencing · Satellite Change & OSM Routing · 5-Agent Dispatch
                </div>
                <div class="pill-row">
                    {avail_badge}
                    <span class="status-pill pill-cyan">🎥 Active Video: {active_vid.name}</span>
                    {sla_badge}
                    <span class="status-pill pill-cyan">🛣️ Road Blockage: {access.get('road_blockage_pct', 0)}%</span>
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
            help="Execute full disaster analysis pipeline on the active UAV video source.",
            key="top_run_btn",
        ):
            _execute_pipeline(active_vid)
            st.rerun()

    # ------------------------------------------------------------------
    # 5 Equal-Width KPI Cards
    # ------------------------------------------------------------------
    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    c1.metric("Total Detections", f"{kpis.get('total_detections', 0):,}", help="Total UAV object & hazard detections.")
    c2.metric("Stranded People", f"{kpis.get('stranded_people', 0):,}", help="Total person detections requiring rescue.")
    c3.metric("Damaged Structures", f"{kpis.get('damaged_structures', 0):,}", help="Buildings and debris damage detections.")
    c4.metric(
        "Mean Georef Error (m)",
        f"{mean_err:.2f} m",
        delta="SLA <= 10.0 m" if sla_passed else "SLA Exceeded",
        delta_color="normal" if sla_passed else "inverse",
        help="Mean Haversine positional error across Ground Control Points.",
    )
    c5.metric("High-Priority Zones", f"{kpis.get('high_priority_zones', 0)}", help="CRITICAL and HIGH risk tier zones.")

    st.write("")

    # ------------------------------------------------------------------
    # 4 Focused Workspace Tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Live Tactical Map & Video Feed",
            "🚑 Resource Dispatch & Route Intelligence",
            "🤖 5-Agent Reasoning & What-If Simulator",
            "🛰️ Satellite Change, Georeferencing QA & Exports",
        ]
    )

    # TAB 1: Live Tactical Map & Video Feed
    with tab1:
        with st.container(border=True):
            st.markdown("#### 🎛️ Tactical Map Filters")
            mf1, mf2 = st.columns([2.0, 1.0])
            all_classes = ["person", "vehicle", "building", "flooded_zone", "debris_damage"]
            selected_classes = mf1.multiselect(
                "Filter Map Markers by Object Class",
                options=all_classes,
                default=all_classes,
                help="Show or hide specific UAV object and hazard detection classes on the map.",
            )
            selected_tier = mf2.selectbox(
                "Filter Priority Zones by Risk Tier",
                options=["ALL", "CRITICAL", "HIGH", "MEDIUM"],
                index=0,
                help="Filter priority disaster cluster callouts by risk tier.",
            )

        map_col, vid_col = st.columns([1.15, 1.0], gap="large")
        with map_col:
            with st.container(border=True):
                st.markdown("#### 🗺️ Geo-Intelligence & Rescue Routing Map")
                st.caption(
                    f"Basemap: CartoDB Dark / OpenStreetMap ({access.get('osm_source', 'Local Grid')}) | "
                    f"{sat.get('total_affected_zones', 0)} hazard zones | "
                    f"{access.get('blocked_road_count', 0)}/{access.get('total_road_segments', 0)} blocked roads."
                )
                tactical_map = _build_tactical_map(
                    summary_data,
                    allowed_classes=selected_classes,
                    risk_tier_filter=selected_tier,
                )
                st_folium(tactical_map, width=None, height=500, returned_objects=[])
                st.markdown(
                    """
                    <div class="legend-bar">
                        <span class="legend-pill"><span class="dot" style="background:#1e90ff;"></span>Flood Zone</span>
                        <span class="legend-pill"><span class="dot" style="background:#ff6b35;"></span>Debris Zone</span>
                        <span class="legend-pill"><span class="dot" style="background:#ef4444;"></span>Blocked Road</span>
                        <span class="legend-pill"><span class="dot" style="background:#10b981;"></span>Rescue Route</span>
                        <span class="legend-pill"><span class="dot" style="background:#ff5722;"></span>Person</span>
                        <span class="legend-pill"><span class="dot" style="background:#00b0ff;"></span>Vehicle / Facility</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with vid_col:
            with st.container(border=True):
                st.markdown("#### 🎥 Edge-Annotated UAV Telemetry Feed")
                st.caption(
                    "Annotated UAV video showing YOLOv8n person/vehicle detections alongside floodwater and debris segmentation."
                )
                video_file = Path(
                    summary_data.get("artifacts", {}).get("annotated_video", OUTPUT_DIR / "annotated_uav.mp4")
                )
                if video_file.exists():
                    st.video(str(video_file))
                    st.caption(f"Artifact: `{video_file}` ({_format_size(video_file)})")
                else:
                    st.warning("Annotated UAV video not found. Click **Run Disaster Analysis** to generate it.")

    # TAB 2: Resource Dispatch & Route Intelligence
    with tab2:
        allocations = plan.get("allocations", [])
        with st.container(border=True):
            st.markdown("#### 🚑 Emergency Resource Deployment Table")
            st.caption("Filter and sort priority-ranked emergency dispatches across affected disaster zones.")
            if allocations:
                df_alloc = pd.DataFrame(
                    [
                        {
                            "Rank": int(a["priority_rank"]),
                            "Zone": a["zone_id"],
                            "Tier": a["risk_tier"],
                            "Score": float(a["priority_score"]),
                            "Route": a["route_status"],
                            "Origin": a["dispatch_origin"],
                            "ETA (min)": a["eta_minutes"] if a["eta_minutes"] is not None else "Boat/Air",
                            "Boats": int(a["assigned_rescue_boats"]),
                            "Ambulances": int(a["assigned_ambulances"]),
                            "Med Teams": int(a["assigned_medical_teams"]),
                        }
                        for a in allocations
                    ]
                )
                df1, df2, df3 = st.columns(3)
                tier_filter = df1.selectbox(
                    "Filter Table by Risk Tier",
                    options=["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"],
                    index=0,
                    help="Filter deployment orders by zone risk tier.",
                )
                route_filter = df2.selectbox(
                    "Filter Table by Route Status",
                    options=["ALL", "ACCESSIBLE", "ISOLATED_AIR_BOAT_ONLY"],
                    index=0,
                    help="Filter by road accessibility status.",
                )
                sort_col = df3.selectbox(
                    "Sort Dispatches By",
                    options=["Rank", "Score", "Boats", "Ambulances", "Med Teams"],
                    index=0,
                    help="Choose the column used to sort deployment rows.",
                )

                filtered_df = df_alloc.copy()
                if tier_filter != "ALL":
                    filtered_df = filtered_df[filtered_df["Tier"] == tier_filter]
                if route_filter != "ALL":
                    filtered_df = filtered_df[filtered_df["Route"] == route_filter]
                filtered_df = filtered_df.sort_values(
                    by=sort_col,
                    ascending=(sort_col == "Rank"),
                )
                st.dataframe(filtered_df, use_container_width=True, hide_index=True)

                st.markdown("##### 📋 Plain-Language Tactical Justifications")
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
                st.info("No resource allocations generated yet.")

        routes = access.get("routes", [])
        with st.container(border=True):
            st.markdown("#### 🛣️ Route ETA & Distance Breakdown")
            st.caption("Shortest accessible ground paths computed over the OSM/grid network, or air/boat corridors when roads are blocked.")
            if routes:
                df_routes = pd.DataFrame(
                    [
                        {
                            "Cluster": r.get("cluster_id"),
                            "Urgency": r.get("urgency_score"),
                            "Origin Facility": r.get("origin_facility"),
                            "Status": r.get("route_status"),
                            "Distance (m)": r.get("distance_m") if r.get("distance_m") is not None else "N/A (Air/Boat)",
                            "ETA (min)": r.get("eta_minutes") if r.get("eta_minutes") is not None else "N/A (Air/Boat)",
                        }
                        for r in routes
                    ]
                )
                st.dataframe(df_routes, use_container_width=True, hide_index=True)
            else:
                st.info("No rescue routes computed yet.")

    # TAB 3: 5-Agent Reasoning & What-If Simulator
    with tab3:
        with st.container(border=True):
            st.markdown("#### 🎛️ What-If Resource Capacity Simulator")
            st.caption(
                "Adjust available emergency inventory below to dynamically simulate how the 5-agent planner reallocates units across priority zones."
            )
            base_inv = plan.get("available_resources", {"rescue_boats": 6, "ambulances": 8, "medical_teams": 10})
            s1, s2, s3 = st.columns(3)
            sim_boats = s1.slider(
                "Available Rescue Boats",
                min_value=0,
                max_value=20,
                value=int(base_inv.get("rescue_boats", 6)),
                help="Simulate total rescue boats available for flooded/isolated zones.",
            )
            sim_amb = s2.slider(
                "Available Ambulances",
                min_value=0,
                max_value=20,
                value=int(base_inv.get("ambulances", 8)),
                help="Simulate total wheeled ambulances available for accessible road corridors.",
            )
            sim_med = s3.slider(
                "Available Medical Teams",
                min_value=0,
                max_value=25,
                value=int(base_inv.get("medical_teams", 10)),
                help="Simulate total medical triage teams available for deployment.",
            )

            sim_plan = run_agent_orchestration(
                spatial_context=spatial,
                available_resources={
                    "rescue_boats": sim_boats,
                    "ambulances": sim_amb,
                    "medical_teams": sim_med,
                },
                save_to_disk=False,
            )
            sim_allocs = sim_plan.get("allocations", [])
            rem = sim_plan.get("remaining_resources", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Simulated Dispatches", len(sim_allocs), help="Zones receiving at least one unit.")
            m2.metric("Boats Deployed / Left", f"{sim_boats - rem.get('rescue_boats', 0)} / {rem.get('rescue_boats', 0)}")
            m3.metric("Ambulances Deployed / Left", f"{sim_amb - rem.get('ambulances', 0)} / {rem.get('ambulances', 0)}")
            m4.metric("Med Teams Deployed / Left", f"{sim_med - rem.get('medical_teams', 0)} / {rem.get('medical_teams', 0)}")

            if sim_allocs:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Rank": f"#{a['priority_rank']}",
                                "Zone": a["zone_id"],
                                "Tier": a["risk_tier"],
                                "Route": a["route_status"],
                                "Boats": a["assigned_rescue_boats"],
                                "Ambulances": a["assigned_ambulances"],
                                "Med Teams": a["assigned_medical_teams"],
                            }
                            for a in sim_allocs
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        st.write("")
        with st.container(border=True):
            st.markdown("#### 🤖 5-Agent Collaborative Reasoning Trace")
            st.caption("Structured audit log across all 5 specialized agents from the active mission run.")
            traces = plan.get("agent_traces", [])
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

    # TAB 4: Satellite Change, Georeferencing QA & Exports
    with tab4:
        qa_left, qa_right = st.columns([1.0, 1.1], gap="large")
        with qa_left:
            with st.container(border=True):
                st.markdown("#### 🛰️ Pre/Post Satellite Change Overlay")
                st.caption(
                    f"Affected zones: **{sat.get('total_affected_zones', 0)}** | "
                    f"Total area: **{sat.get('total_affected_area_m2', 0.0):,.1f} m²**"
                )
                sat_mask_path = Path(
                    summary_data.get("artifacts", {}).get(
                        "satellite_change_mask", OUTPUT_DIR / "satellite_change_mask.png"
                    )
                )
                if sat_mask_path.exists():
                    st.image(
                        str(sat_mask_path),
                        caption="Detected flood inundation and structural debris change mask overlaid on post-disaster imagery.",
                        use_container_width=True,
                    )
                else:
                    st.info("Satellite change mask not found.")

        with qa_right:
            with st.container(border=True):
                st.markdown("#### 📐 GCP Georeferencing Benchmark (<= 10.0m SLA)")
                st.caption("Haversine positional error comparing projected UAV pixels against Ground Control Points.")
                g1, g2, g3, g4 = st.columns(4)
                g1.metric("GCPs", f"{georef_eval.get('num_gcps', 0)}")
                g2.metric("Mean Error", f"{mean_err:.2f} m")
                g3.metric("RMSE", f"{georef_eval.get('rmse_m', 0.0):.2f} m")
                g4.metric("Max Error", f"{georef_eval.get('max_error_m', 0.0):.2f} m")
                gcp_details = georef_eval.get("gcp_details", [])
                if gcp_details:
                    st.dataframe(pd.DataFrame(gcp_details), use_container_width=True, hide_index=True)

        st.write("")
        with st.container(border=True):
            st.markdown("#### 📝 Automated Incident Situation Report (SITREP) & Deliverables")
            st.caption("Executive disaster briefing summarizing victims, hazard zones, road blockage, and dispatched units.")
            sitrep_bundle = summary_data.get("sitrep") or generate_sitrep(plan, spatial, kpis)
            st.markdown(sitrep_bundle["markdown"])

            st.divider()
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.download_button(
                "⬇️ SITREP (.md)",
                data=sitrep_bundle["markdown"].encode("utf-8"),
                file_name="sitrep.md",
                mime="text/markdown",
                use_container_width=True,
                help="Download executive Situation Report in Markdown format.",
            )
            d2.download_button(
                "⬇️ SITREP (.json)",
                data=json.dumps(sitrep_bundle["json"], indent=2).encode("utf-8"),
                file_name="sitrep.json",
                mime="application/json",
                use_container_width=True,
                help="Download structured Situation Report in JSON format.",
            )
            for col_btn, lbl, key, mime, tip in [
                (d3, "⬇️ GeoJSON", "detections_geojson", "application/geo+json", "Download georeferenced detections GeoJSON."),
                (d4, "⬇️ CSV", "detections_csv", "text/csv", "Download georeferenced detections CSV."),
                (d5, "⬇️ Plan JSON", "response_plan_json", "application/json", "Download 5-agent response plan JSON."),
            ]:
                fpath = Path(summary_data.get("artifacts", {}).get(key, ""))
                if fpath.exists():
                    col_btn.download_button(
                        lbl,
                        data=_read_bytes_cached(str(fpath), _file_mtime(fpath)),
                        file_name=fpath.name,
                        mime=mime,
                        use_container_width=True,
                        help=tip,
                        key=f"tab4_dl_{key}",
                    )
                else:
                    col_btn.button(lbl, disabled=True, use_container_width=True, help=tip, key=f"tab4_dis_{key}")


if __name__ == "__main__":
    main()
