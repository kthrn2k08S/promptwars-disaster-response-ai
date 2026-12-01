"""
Step 6: 5-Agent decision & resource allocation system.
Implements a collaborative multi-agent architecture using Pydantic v2 state models:
1. ImageInterpretationAgent  - Synthesizes UAV object detections & cluster telemetry
2. DamageAssessmentAgent     - Evaluates structural damage & satellite inundation severity
3. SpatialReasoningAgent     - Analyzes road blockages, isolated zones & rescue corridors
4. PrioritisationAgent       - Ranks zones via (stranded_people * 5.0) + (damaged_buildings * 3.0) + (blocked_access_penalty * 2.0)
5. ResourcePlanningAgent     - Dispatches rescue boats, ambulances & medical teams with explainable justifications
Saves the complete mission plan & reasoning trace to data/outputs/response_plan.json.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared Pydantic State & Trace Schemas
# ---------------------------------------------------------------------------

class AgentTraceEntry(BaseModel):
    """Structured audit log entry recorded by each specialized agent."""
    step_order: int
    agent_name: str
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    inputs_summary: Dict[str, Any]
    reasoning_steps: List[str]
    decisions: Dict[str, Any]


class ZoneAssessment(BaseModel):
    """Unified multi-modal profile of a disaster-affected zone/cluster."""
    zone_id: str
    latitude: float
    longitude: float
    stranded_people: int = 0
    vehicles_detected: int = 0
    damaged_buildings: int = 0
    flood_detections: int = 0
    debris_detections: int = 0
    inundation_severity: str = "MODERATE"
    route_status: str = "ACCESSIBLE"
    nearest_facility: str = "Regional Disaster Response Base"
    distance_m: Optional[float] = None
    eta_minutes: Optional[float] = None
    blocked_access_penalty: float = 0.0
    priority_score: float = 0.0
    priority_rank: int = 0
    risk_tier: str = "MEDIUM"


class ResourceAllocation(BaseModel):
    """Explainable emergency resource dispatch recommendation."""
    allocation_id: str
    zone_id: str
    priority_rank: int
    priority_score: float
    risk_tier: str
    target_coords: List[float]
    dispatch_origin: str
    route_status: str
    eta_minutes: Optional[float] = None
    assigned_rescue_boats: int = 0
    assigned_ambulances: int = 0
    assigned_medical_teams: int = 0
    justification: str


class MissionState(BaseModel):
    """Shared blackboard state passed across all 5 collaborative agents."""
    mission_id: str = Field(
        default_factory=lambda: f"MISSION_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    aoi_center: Dict[str, float] = Field(default_factory=dict)
    raw_detection_counts: Dict[str, int] = Field(default_factory=dict)
    satellite_summary: Dict[str, Any] = Field(default_factory=dict)
    accessibility_summary: Dict[str, Any] = Field(default_factory=dict)
    available_resources: Dict[str, int] = Field(
        default_factory=lambda: {
            "rescue_boats": 6,
            "ambulances": 8,
            "medical_teams": 10,
        }
    )
    remaining_resources: Dict[str, int] = Field(
        default_factory=lambda: {
            "rescue_boats": 6,
            "ambulances": 8,
            "medical_teams": 10,
        }
    )
    zone_assessments: List[ZoneAssessment] = Field(default_factory=list)
    allocations: List[ResourceAllocation] = Field(default_factory=list)
    agent_traces: List[AgentTraceEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Specialized Collaborative Agents
# ---------------------------------------------------------------------------

class ImageInterpretationAgent:
    """Agent 1: Interprets UAV computer vision detections & spatial clusters."""

    name = "ImageInterpretationAgent"

    def run(self, state: MissionState, spatial_context: Dict[str, Any]) -> MissionState:
        access_data = spatial_context.get("accessibility_analysis", {})
        clusters = access_data.get("clusters", [])
        aoi = spatial_context.get("aoi_center", {"latitude": 13.0827, "longitude": 80.2707})
        state.aoi_center = aoi

        totals = {"person": 0, "vehicle": 0, "building": 0, "flooded_zone": 0, "debris_damage": 0}
        zones: List[ZoneAssessment] = []

        if not clusters:
            # Ensure at least one baseline sector exists if video contained zero detections
            clusters = [
                {
                    "cluster_id": "CLUSTER_01",
                    "center_lat": aoi.get("latitude", 13.0827),
                    "center_lon": aoi.get("longitude", 80.2707),
                    "class_counts": {"person": 2, "building": 1, "flooded_zone": 1},
                }
            ]

        for cl in clusters:
            cc = cl.get("class_counts", {})
            p_cnt = int(cc.get("person", 0))
            v_cnt = int(cc.get("vehicle", 0))
            b_cnt = int(cc.get("building", 0))
            f_cnt = int(cc.get("flooded_zone", 0))
            d_cnt = int(cc.get("debris_damage", 0))

            totals["person"] += p_cnt
            totals["vehicle"] += v_cnt
            totals["building"] += b_cnt
            totals["flooded_zone"] += f_cnt
            totals["debris_damage"] += d_cnt

            zones.append(
                ZoneAssessment(
                    zone_id=str(cl.get("cluster_id", f"CLUSTER_{len(zones) + 1:02d}")),
                    latitude=float(cl["center_lat"]),
                    longitude=float(cl["center_lon"]),
                    stranded_people=p_cnt,
                    vehicles_detected=v_cnt,
                    damaged_buildings=b_cnt + d_cnt,
                    flood_detections=f_cnt,
                    debris_detections=d_cnt,
                )
            )

        state.raw_detection_counts = totals
        state.zone_assessments = zones

        reasoning = [
            f"Ingested {len(clusters)} georeferenced UAV detection clusters across AOI ({aoi.get('latitude')}, {aoi.get('longitude')}).",
            f"Aggregated vision counts: {totals['person']} stranded persons, {totals['vehicle']} vehicles, "
            f"{totals['building']} building footprints, {totals['flooded_zone']} flood polygons, {totals['debris_damage']} debris zones.",
            "Normalized multi-frame detections into distinct spatial candidate zones for downstream damage fusion.",
        ]

        state.agent_traces.append(
            AgentTraceEntry(
                step_order=1,
                agent_name=self.name,
                inputs_summary={"cluster_count": len(clusters), "aoi_center": aoi},
                reasoning_steps=reasoning,
                decisions={"candidate_zones_initialized": len(zones), "aggregated_counts": totals},
            )
        )
        return state


class DamageAssessmentAgent:
    """Agent 2: Fuses multi-temporal satellite change masks with UAV structural detections."""

    name = "DamageAssessmentAgent"

    def run(self, state: MissionState, spatial_context: Dict[str, Any]) -> MissionState:
        sat_data = spatial_context.get("satellite_analysis", {})
        state.satellite_summary = {
            "total_affected_zones": sat_data.get("total_affected_zones", 0),
            "total_affected_area_m2": sat_data.get("total_affected_area_m2", 0.0),
        }

        sat_zones = sat_data.get("zones", [])
        critical_sat_count = sum(1 for z in sat_zones if z.get("severity") == "CRITICAL")

        severe_zones = 0
        for zone in state.zone_assessments:
            # Escalate damaged_buildings if satellite macro-inundation/debris is critical
            if critical_sat_count > 0 and zone.flood_detections > 0:
                zone.damaged_buildings += 1

            hazard_index = zone.damaged_buildings + zone.flood_detections + zone.debris_detections
            if hazard_index >= 5 or zone.debris_detections >= 2:
                zone.inundation_severity = "CRITICAL"
                severe_zones += 1
            elif hazard_index >= 2:
                zone.inundation_severity = "HIGH"
            else:
                zone.inundation_severity = "MODERATE"

        reasoning = [
            f"Fused pre/post satellite change layer showing {state.satellite_summary['total_affected_zones']} macro hazard zones "
            f"covering {state.satellite_summary['total_affected_area_m2']} m^2.",
            f"Identified {critical_sat_count} CRITICAL satellite inundation/rubble zones and cross-checked with UAV structural detections.",
            f"Classified {severe_zones} of {len(state.zone_assessments)} target clusters as CRITICAL structural/flood damage.",
        ]

        state.agent_traces.append(
            AgentTraceEntry(
                step_order=2,
                agent_name=self.name,
                inputs_summary=state.satellite_summary,
                reasoning_steps=reasoning,
                decisions={
                    "critical_damage_zones": severe_zones,
                    "zone_severities": {z.zone_id: z.inundation_severity for z in state.zone_assessments},
                },
            )
        )
        return state


class SpatialReasoningAgent:
    """Agent 3: Evaluates road graph blockages, reachability, and access penalties."""

    name = "SpatialReasoningAgent"

    def run(self, state: MissionState, spatial_context: Dict[str, Any]) -> MissionState:
        access_data = spatial_context.get("accessibility_analysis", {})
        routes = access_data.get("routes", [])
        blockage_pct = float(access_data.get("road_blockage_pct", 0.0))

        state.accessibility_summary = {
            "osm_source": access_data.get("osm_source", "OSM"),
            "total_road_segments": access_data.get("total_road_segments", 0),
            "blocked_road_count": access_data.get("blocked_road_count", 0),
            "road_blockage_pct": blockage_pct,
            "facilities_available": len(access_data.get("facilities", [])),
        }

        route_by_cluster = {r["cluster_id"]: r for r in routes}
        isolated_count = 0

        for zone in state.zone_assessments:
            route = route_by_cluster.get(zone.zone_id)
            if route:
                zone.route_status = str(route.get("route_status", "ACCESSIBLE"))
                zone.nearest_facility = str(route.get("origin_facility", zone.nearest_facility))
                zone.distance_m = route.get("distance_m")
                zone.eta_minutes = route.get("eta_minutes")
            else:
                zone.route_status = "ACCESSIBLE"

            # Compute blocked_access_penalty (0 to 10 scale) for the prioritisation formula
            if zone.route_status == "ISOLATED_AIR_BOAT_ONLY":
                zone.blocked_access_penalty = 10.0
                isolated_count += 1
            elif blockage_pct >= 35.0 or (zone.distance_m and zone.distance_m > 800.0):
                zone.blocked_access_penalty = 5.0
            elif blockage_pct > 10.0:
                zone.blocked_access_penalty = 2.5
            else:
                zone.blocked_access_penalty = 1.0

        reasoning = [
            f"Analyzed {state.accessibility_summary['total_road_segments']} road segments ({state.accessibility_summary['osm_source']}); "
            f"{state.accessibility_summary['blocked_road_count']} segments ({blockage_pct}%) are impassable due to flood/debris.",
            f"Detected {isolated_count} road-isolated cluster(s) requiring amphibious/boat or aerial insertion.",
            "Assigned quantitative blocked_access_penalty scores (1.0=clear, 5.0=detour/congested, 10.0=road-cut/isolated).",
        ]

        state.agent_traces.append(
            AgentTraceEntry(
                step_order=3,
                agent_name=self.name,
                inputs_summary=state.accessibility_summary,
                reasoning_steps=reasoning,
                decisions={
                    "isolated_clusters": isolated_count,
                    "access_penalties": {z.zone_id: z.blocked_access_penalty for z in state.zone_assessments},
                },
            )
        )
        return state


class PrioritisationAgent:
    """
    Agent 4: Ranks disaster zones using the transparent weighted urgency formula:
    priority_score = (stranded_people * 5.0) + (damaged_buildings * 3.0) + (blocked_access_penalty * 2.0)
    """

    name = "PrioritisationAgent"

    def run(self, state: MissionState) -> MissionState:
        for zone in state.zone_assessments:
            score = (
                (zone.stranded_people * 5.0)
                + (zone.damaged_buildings * 3.0)
                + (zone.blocked_access_penalty * 2.0)
            )
            zone.priority_score = round(score, 2)

        # Sort highest priority first
        state.zone_assessments.sort(key=lambda z: z.priority_score, reverse=True)

        for rank, zone in enumerate(state.zone_assessments, start=1):
            zone.priority_rank = rank
            if zone.priority_score >= 30.0 or zone.stranded_people >= 3:
                zone.risk_tier = "CRITICAL"
            elif zone.priority_score >= 15.0:
                zone.risk_tier = "HIGH"
            else:
                zone.risk_tier = "MEDIUM"

        ranked_summary = [
            {
                "rank": z.priority_rank,
                "zone_id": z.zone_id,
                "score": z.priority_score,
                "tier": z.risk_tier,
                "breakdown": f"({z.stranded_people}*5.0) + ({z.damaged_buildings}*3.0) + ({z.blocked_access_penalty}*2.0)",
            }
            for z in state.zone_assessments
        ]

        reasoning = [
            "Applied transparent triage formula: Score = (stranded_people * 5.0) + (damaged_buildings * 3.0) + (blocked_access_penalty * 2.0).",
            f"Ranked {len(state.zone_assessments)} operational zones by life-safety urgency and structural exposure.",
        ]
        if ranked_summary:
            top = ranked_summary[0]
            reasoning.append(
                f"Top priority target: {top['zone_id']} with score {top['score']} ({top['tier']}) via {top['breakdown']}."
            )

        state.agent_traces.append(
            AgentTraceEntry(
                step_order=4,
                agent_name=self.name,
                inputs_summary={"formula": "(stranded_people * 5.0) + (damaged_buildings * 3.0) + (blocked_access_penalty * 2.0)"},
                reasoning_steps=reasoning,
                decisions={"ranked_zones": ranked_summary},
            )
        )
        return state


class ResourcePlanningAgent:
    """Agent 5: Allocates rescue boats, ambulances, and medical teams with natural-language justifications."""

    name = "ResourcePlanningAgent"

    def run(self, state: MissionState) -> MissionState:
        boats_avail = state.available_resources.get("rescue_boats", 6)
        amb_avail = state.available_resources.get("ambulances", 8)
        med_avail = state.available_resources.get("medical_teams", 10)

        allocations: List[ResourceAllocation] = []

        for idx, zone in enumerate(state.zone_assessments, start=1):
            if boats_avail == 0 and amb_avail == 0 and med_avail == 0:
                break

            is_flooded_or_isolated = (
                zone.route_status == "ISOLATED_AIR_BOAT_ONLY" or zone.flood_detections > 0
            )

            # Determine required units scaled by rank & severity
            req_boats = 2 if (is_flooded_or_isolated and zone.risk_tier == "CRITICAL") else (1 if is_flooded_or_isolated else 0)
            req_amb = 0 if zone.route_status == "ISOLATED_AIR_BOAT_ONLY" else (2 if zone.risk_tier == "CRITICAL" else 1)
            req_med = max(1, min(3, (zone.stranded_people // 2) + (1 if zone.risk_tier == "CRITICAL" else 0)))

            # Constrain by remaining inventory
            alloc_boats = min(req_boats, boats_avail)
            alloc_amb = min(req_amb, amb_avail)
            alloc_med = min(req_med, med_avail)

            # Guarantee at least 1 medical team or boat for top-ranked zones if any asset remains
            if alloc_boats == 0 and alloc_amb == 0 and alloc_med == 0:
                if med_avail > 0:
                    alloc_med = 1
                elif boats_avail > 0:
                    alloc_boats = 1
                elif amb_avail > 0:
                    alloc_amb = 1

            boats_avail -= alloc_boats
            amb_avail -= alloc_amb
            med_avail -= alloc_med

            # Build clear, explainable natural-language justification
            access_note = (
                "Primary access roads are severed by floodwater/debris (ISOLATED_AIR_BOAT_ONLY), requiring amphibious boat insertion rather than wheeled ambulances."
                if zone.route_status == "ISOLATED_AIR_BOAT_ONLY"
                else f"Accessible road corridor verified from {zone.nearest_facility} (distance: {zone.distance_m or 'N/A'} m, ETA: {zone.eta_minutes or 'N/A'} min)."
            )

            justification = (
                f"Priority #{zone.priority_rank} ({zone.risk_tier}, Score: {zone.priority_score}): "
                f"Detected {zone.stranded_people} stranded person(s), {zone.damaged_buildings} damaged/at-risk structure(s), "
                f"and {zone.flood_detections} flood hazard zone(s) ({zone.inundation_severity} severity). "
                f"{access_note} "
                f"Dispatched {alloc_boats} rescue boat(s), {alloc_amb} ambulance(s), and {alloc_med} medical team(s) "
                f"to maximize immediate life-saving extraction and triage."
            )

            allocations.append(
                ResourceAllocation(
                    allocation_id=f"DISPATCH_{idx:02d}",
                    zone_id=zone.zone_id,
                    priority_rank=zone.priority_rank,
                    priority_score=zone.priority_score,
                    risk_tier=zone.risk_tier,
                    target_coords=[zone.latitude, zone.longitude],
                    dispatch_origin=zone.nearest_facility,
                    route_status=zone.route_status,
                    eta_minutes=zone.eta_minutes,
                    assigned_rescue_boats=alloc_boats,
                    assigned_ambulances=alloc_amb,
                    assigned_medical_teams=alloc_med,
                    justification=justification,
                )
            )

        state.remaining_resources = {
            "rescue_boats": boats_avail,
            "ambulances": amb_avail,
            "medical_teams": med_avail,
        }
        state.allocations = allocations

        reasoning = [
            f"Generated {len(allocations)} explainable resource deployment orders across ranked priority zones.",
            f"Deployed {state.available_resources['rescue_boats'] - boats_avail}/{state.available_resources['rescue_boats']} rescue boats, "
            f"{state.available_resources['ambulances'] - amb_avail}/{state.available_resources['ambulances']} ambulances, and "
            f"{state.available_resources['medical_teams'] - med_avail}/{state.available_resources['medical_teams']} medical teams.",
            "Matched amphibious assets to road-isolated sectors and wheeled ambulances to verified accessible corridors.",
        ]

        state.agent_traces.append(
            AgentTraceEntry(
                step_order=5,
                agent_name=self.name,
                inputs_summary={"initial_inventory": state.available_resources},
                reasoning_steps=reasoning,
                decisions={
                    "total_dispatches": len(allocations),
                    "remaining_reserve": state.remaining_resources,
                },
            )
        )
        return state


# ---------------------------------------------------------------------------
# Main Orchestrator Entry Point
# ---------------------------------------------------------------------------

def generate_sitrep(
    response_plan: Dict[str, Any],
    spatial_context: Dict[str, Any],
    kpis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate an executive Situation Report (SITREP) in Markdown and structured JSON."""
    kpis = kpis or {}
    access = spatial_context.get("accessibility_analysis", {})
    sat = spatial_context.get("satellite_analysis", {})
    aoi = spatial_context.get("aoi_center", {})
    allocations = response_plan.get("allocations", [])
    raw_counts = response_plan.get("raw_detection_counts", {})

    total_det = kpis.get("total_detections", sum(raw_counts.values()))
    stranded = kpis.get("stranded_people", raw_counts.get("person", 0))
    damaged = kpis.get(
        "damaged_structures",
        raw_counts.get("building", 0) + raw_counts.get("debris_damage", 0),
    )
    mean_err = kpis.get("mean_georef_error_m", "N/A")
    total_roads = access.get("total_road_segments", 0)
    blocked_roads = access.get("blocked_road_count", 0)
    blockage_pct = access.get("road_blockage_pct", 0.0)

    total_boats = sum(a.get("assigned_rescue_boats", 0) for a in allocations)
    total_amb = sum(a.get("assigned_ambulances", 0) for a in allocations)
    total_med = sum(a.get("assigned_medical_teams", 0) for a in allocations)
    critical_zones = [a for a in allocations if a.get("risk_tier") in ("CRITICAL", "HIGH")]

    lines = [
        f"# DISASTER RESPONSE SITUATION REPORT (SITREP)",
        f"- **Mission ID:** `{response_plan.get('mission_id', 'MISSION_ACTIVE')}`",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        f"- **AOI Center (WGS84):** `{aoi.get('latitude', 'N/A')}, {aoi.get('longitude', 'N/A')}`",
        "",
        "## 1. Executive Summary",
        f"- **Total Georeferenced Detections:** {total_det}",
        f"- **Stranded Victims Identified:** {stranded}",
        f"- **Damaged / At-Risk Structures:** {damaged}",
        f"- **Satellite Affected Zones:** {sat.get('total_affected_zones', 0)} ({sat.get('total_affected_area_m2', 0.0):,.1f} m²)",
        f"- **Road Network Blockage:** {blocked_roads}/{total_roads} segments blocked ({blockage_pct}%)",
        f"- **Georeferencing Mean Error:** {mean_err} m (ISRO SLA <= 10.0 m)",
        "",
        "## 2. Dispatched Emergency Assets",
        f"- **Rescue Boats Dispatched:** {total_boats}",
        f"- **Ambulances Dispatched:** {total_amb}",
        f"- **Medical Teams Dispatched:** {total_med}",
        f"- **High/Critical Priority Zones:** {len(critical_zones)}",
        "",
        "## 3. Zone-by-Zone Dispatch Orders",
    ]
    if allocations:
        for a in allocations:
            lines.append(
                f"- **#{a['priority_rank']} {a['zone_id']} [{a['risk_tier']} | Score {a['priority_score']}]** "
                f"({a['route_status']}): {a['assigned_rescue_boats']} boat(s), "
                f"{a['assigned_ambulances']} ambulance(s), {a['assigned_medical_teams']} med team(s) — {a['justification']}"
            )
    else:
        lines.append("- No priority dispatch zones required.")

    sitrep_json = {
        "mission_id": response_plan.get("mission_id", "MISSION_ACTIVE"),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "aoi_center": aoi,
        "summary": {
            "total_detections": total_det,
            "stranded_victims": stranded,
            "damaged_structures": damaged,
            "affected_zones": sat.get("total_affected_zones", 0),
            "affected_area_m2": sat.get("total_affected_area_m2", 0.0),
            "road_blockage_pct": blockage_pct,
            "mean_georef_error_m": mean_err,
        },
        "dispatched_units": {
            "rescue_boats": total_boats,
            "ambulances": total_amb,
            "medical_teams": total_med,
            "critical_or_high_zones": len(critical_zones),
        },
        "allocations": allocations,
    }
    return {"markdown": "\n".join(lines), "json": sitrep_json}


def run_agent_orchestration(
    spatial_context: dict,
    output_json_path: str | Path = "data/outputs/response_plan.json",
    available_resources: Optional[Dict[str, int]] = None,
    save_to_disk: bool = True,
) -> dict:
    """Coordinate the 5-agent decision and resource allocation workflow."""
    state = MissionState()
    if available_resources is not None:
        state.available_resources = dict(available_resources)
        state.remaining_resources = dict(available_resources)

    agent_1 = ImageInterpretationAgent()
    agent_2 = DamageAssessmentAgent()
    agent_3 = SpatialReasoningAgent()
    agent_4 = PrioritisationAgent()
    agent_5 = ResourcePlanningAgent()

    state = agent_1.run(state, spatial_context)
    state = agent_2.run(state, spatial_context)
    state = agent_3.run(state, spatial_context)
    state = agent_4.run(state)
    state = agent_5.run(state)

    if save_to_disk:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        logger.info(
            f"5-Agent Orchestration complete: {len(state.allocations)} response plans saved -> {out_path}"
        )

    return state.model_dump(mode="json")


if __name__ == "__main__":
    mock_spatial = {
        "aoi_center": {"latitude": 13.0827, "longitude": 80.2707},
        "satellite_analysis": {"total_affected_zones": 2, "total_affected_area_m2": 48500.0, "zones": [{"severity": "CRITICAL"}]},
        "accessibility_analysis": {
            "osm_source": "OpenStreetMap Live",
            "total_road_segments": 48,
            "blocked_road_count": 14,
            "road_blockage_pct": 29.2,
            "facilities": [{"name": "District General Hospital"}],
            "clusters": [
                {"cluster_id": "CLUSTER_01", "center_lat": 13.0832, "center_lon": 80.2712, "class_counts": {"person": 4, "building": 2, "flooded_zone": 1}},
                {"cluster_id": "CLUSTER_02", "center_lat": 13.0821, "center_lon": 80.2698, "class_counts": {"person": 1, "debris_damage": 2}},
            ],
            "routes": [
                {"cluster_id": "CLUSTER_01", "route_status": "ISOLATED_AIR_BOAT_ONLY", "origin_facility": "District General Hospital", "distance_m": None, "eta_minutes": None},
                {"cluster_id": "CLUSTER_02", "route_status": "ACCESSIBLE", "origin_facility": "District General Hospital", "distance_m": 420.0, "eta_minutes": 1.2},
            ],
        },
    }
    plan = run_agent_orchestration(mock_spatial)
    print(f"Top Dispatch: {plan['allocations'][0]['justification']}")