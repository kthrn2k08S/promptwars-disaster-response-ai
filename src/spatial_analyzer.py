"""
Step 5: Satellite change detection + OSM road network & accessibility analysis.
Uses OpenCV, OSMnx, NetworkX, Shapely, and GeoPandas to:
1. Compute multi-temporal pre/post satellite change & flood inundation masks,
   converting changed areas into WGS84 polygons (auto-generating realistic
   synthetic pre/post imagery if missing).
2. Download the local OpenStreetMap road graph and critical facilities
   (hospitals, shelters, fire/police depots), mark edges intersecting flood
   zones or damaged buildings as BLOCKED, and compute shortest accessible
   rescue routes to high-density detection clusters.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
from shapely.geometry import LineString, Point, Polygon, box

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6378137.0
ox.settings.requests_timeout = 10
if hasattr(ox.settings, "timeout"):
    ox.settings.timeout = 10
if hasattr(ox.settings, "overpass_rate_limit"):
    ox.settings.overpass_rate_limit = False
ox.settings.use_cache = True

def _meters_to_deg(lat: float, north_m: float, east_m: float) -> Tuple[float, float]:
    """Convert meter offsets to (d_lat, d_lon) at a given reference latitude."""
    d_lat = (north_m / EARTH_RADIUS_M) * (180.0 / math.pi)
    d_lon = (east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat)))) * (180.0 / math.pi)
    return d_lat, d_lon


def _generate_synthetic_satellite_pair(
    pre_path: Path, post_path: Path, size: Tuple[int, int] = (640, 640)
) -> None:
    """
    Create realistic synthetic pre- and post-disaster satellite RGB tiles
    showing urban blocks, road grid, vegetation, and post-disaster flood inundation + debris.
    """
    pre_path.parent.mkdir(parents=True, exist_ok=True)
    post_path.parent.mkdir(parents=True, exist_ok=True)

    w, h = size
    rng = np.random.default_rng(108)

    # Pre-disaster: urban terrain + vegetation patches + road grid + rooftops
    pre = np.zeros((h, w, 3), dtype=np.uint8)
    pre[:, :] = (68, 102, 62)  # Vegetation/ground base (BGR)

    # Subtle terrain texture
    noise = rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16)
    pre = np.clip(pre.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Arterial roads (asphalt grey)
    for y in range(90, h, 140):
        cv2.rectangle(pre, (0, y - 8), (w, y + 8), (95, 95, 100), -1)
    for x in range(100, w, 150):
        cv2.rectangle(pre, (x - 8, 0), (x + 8, h), (95, 95, 100), -1)

    # City building blocks
    for by in range(115, h - 60, 140):
        for bx in range(125, w - 60, 150):
            cv2.rectangle(pre, (bx, by), (bx + 42, by + 35), (175, 180, 185), -1)
            cv2.rectangle(pre, (bx + 55, by + 10), (bx + 98, by + 48), (150, 165, 190), -1)

    # Post-disaster: heavy silty flood plume + structural debris zones
    post = pre.copy()

    # Large diagonal flood inundation zone (silty brown-blue water)
    flood_pts_1 = np.array(
        [[60, 180], [260, 130], [430, 270], [390, 460], [180, 510], [45, 360]],
        dtype=np.int32,
    )
    flood_pts_2 = np.array(
        [[370, 60], [580, 90], [600, 260], [450, 230]],
        dtype=np.int32,
    )
    cv2.fillPoly(post, [flood_pts_1], (115, 92, 64))
    cv2.fillPoly(post, [flood_pts_2], (110, 88, 60))

    # Add water ripple texture inside flooded zones
    flood_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(flood_mask, [flood_pts_1, flood_pts_2], 255)
    water_tex = rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)
    post = np.where(
        flood_mask[:, :, None] > 0,
        np.clip(post.astype(np.int16) + water_tex, 0, 255).astype(np.uint8),
        post,
    )

    # Collapsed building debris zones (bright rubble/dust speckle)
    cv2.rectangle(post, (275, 255), (335, 310), (140, 145, 165), -1)
    cv2.rectangle(post, (425, 395), (490, 450), (135, 142, 160), -1)

    cv2.imwrite(str(pre_path), pre)
    cv2.imwrite(str(post_path), post)
    logger.info(f"Generated synthetic satellite pair -> {pre_path} & {post_path}")


def analyze_satellite_change(
    pre_img_path: str | Path = "data/satellite/pre_disaster.png",
    post_img_path: str | Path = "data/satellite/post_disaster.png",
    center_lat: float = 13.082700,
    center_lon: float = 80.270700,
    scene_span_m: float = 1200.0,
    output_dir: str | Path = "data/outputs",
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Computes normalized difference and structural change masks between pre- and
    post-disaster satellite images to extract flooded/damaged zone polygons in WGS84.
    Auto-generates realistic synthetic pre/post sample images if none exist.
    """
    pre_path = Path(pre_img_path)
    post_path = Path(post_img_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pre_path.exists() or not post_path.exists():
        _generate_synthetic_satellite_pair(pre_path, post_path)

    pre_img = cv2.imread(str(pre_path))
    post_img = cv2.imread(str(post_path))
    if pre_img is None or post_img is None:
        raise RuntimeError(f"Failed to load satellite imagery from {pre_path} / {post_path}")

    if pre_img.shape[:2] != post_img.shape[:2]:
        post_img = cv2.resize(post_img, (pre_img.shape[1], pre_img.shape[0]))

    h, w = pre_img.shape[:2]

    # 1. Normalized Radiometric Difference across RGB/BGR channels
    pre_f = pre_img.astype(np.float32) + 1.0
    post_f = post_img.astype(np.float32) + 1.0
    norm_diff = np.mean(np.abs(post_f - pre_f) / (post_f + pre_f), axis=2)

    # 2. Structural / Luminance Change (SSIM-inspired local gradient & intensity delta)
    pre_gray = cv2.cvtColor(pre_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    post_gray = cv2.cvtColor(post_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    abs_diff = cv2.absdiff(pre_gray, post_gray) / 255.0

    # 3. Spectral Water / Silt Inundation Index (Blue/Green dominance over Red in post-image)
    b, g, r = cv2.split(post_f)
    ndwi_proxy = (b - r) / (b + r)

    # Combined change score
    change_score = 0.55 * norm_diff + 0.45 * abs_diff
    change_uint8 = np.clip(change_score * 255.0, 0, 255).astype(np.uint8)
    _, change_mask = cv2.threshold(change_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological cleanup to remove sensor salt-and-pepper noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)

    # Save visual overlay of detected satellite change
    vis = post_img.copy()
    vis[cleaned_mask > 0] = (0, 65, 255)
    blended_vis = cv2.addWeighted(vis, 0.42, post_img, 0.58, 0)
    mask_vis_path = out_dir / "satellite_change_mask.png"
    cv2.imwrite(str(mask_vis_path), blended_vis)

    # Extract contours and project image pixels into WGS84 polygons centered on (center_lat, center_lon)
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_contour_area = (w * h) * 0.004

    zone_records: List[Dict[str, Any]] = []
    zone_polys: List[Polygon] = []

    half_span_m = scene_span_m / 2.0
    m_per_px_x = scene_span_m / float(w)
    m_per_px_y = scene_span_m / float(h)

    for idx, cnt in enumerate(contours, start=1):
        area_px = cv2.contourArea(cnt)
        if area_px < min_contour_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.015 * peri, True)
        if len(approx) < 3:
            continue

        # Classify zone as flood_inundation vs structural_debris using NDWI proxy inside contour
        single_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(single_mask, [cnt], -1, 255, -1)
        mean_ndwi = float(np.mean(ndwi_proxy[single_mask > 0]))
        mean_change = float(np.mean(change_score[single_mask > 0]))

        zone_type = "flood_inundation" if mean_ndwi > -0.05 else "structural_debris"
        severity = "CRITICAL" if (area_px / (w * h) > 0.05 or mean_change > 0.28) else "HIGH"

        coords_lonlat: List[Tuple[float, float]] = []
        for pt in approx[:, 0, :]:
            px_x, px_y = float(pt[0]), float(pt[1])
            east_m = (px_x * m_per_px_x) - half_span_m
            north_m = half_span_m - (px_y * m_per_px_y)
            d_lat, d_lon = _meters_to_deg(center_lat, north_m, east_m)
            coords_lonlat.append((round(center_lon + d_lon, 7), round(center_lat + d_lat, 7)))

        poly = Polygon(coords_lonlat).buffer(0)
        if poly.is_empty or not poly.is_valid:
            continue

        area_m2 = round(area_px * m_per_px_x * m_per_px_y, 1)
        zone_polys.append(poly)
        zone_records.append(
            {
                "zone_id": f"SAT_ZONE_{idx:02d}",
                "zone_type": zone_type,
                "severity": severity,
                "area_m2": area_m2,
                "change_intensity": round(mean_change, 3),
                "centroid_lat": round(poly.centroid.y, 7),
                "centroid_lon": round(poly.centroid.x, 7),
            }
        )

    if zone_polys:
        flood_gdf = gpd.GeoDataFrame(zone_records, geometry=zone_polys, crs="EPSG:4326")
    else:
        flood_gdf = gpd.GeoDataFrame(
            columns=[
                "zone_id",
                "zone_type",
                "severity",
                "area_m2",
                "change_intensity",
                "centroid_lat",
                "centroid_lon",
                "geometry",
            ],
            geometry=[],
            crs="EPSG:4326",
        )

    geojson_out = out_dir / "flood_zones.geojson"
    if not flood_gdf.empty:
        flood_gdf.to_file(geojson_out, driver="GeoJSON")

    summary = {
        "total_affected_zones": len(flood_gdf),
        "total_affected_area_m2": round(float(flood_gdf["area_m2"].sum()), 1) if not flood_gdf.empty else 0.0,
        "change_mask_image": str(mask_vis_path),
        "flood_geojson_path": str(geojson_out),
        "zones": zone_records,
    }
    logger.info(
        f"Satellite change analysis complete: {summary['total_affected_zones']} zones "
        f"({summary['total_affected_area_m2']} m^2 affected)."
    )
    return flood_gdf, summary


def _build_fallback_road_graph(center_lat: float, center_lon: float, span_m: float = 1100.0) -> nx.MultiDiGraph:
    """
    Build a local 6x6 Manhattan-style MultiDiGraph around (center_lat, center_lon)
    if OpenStreetMap Overpass API is offline or rate-limited.
    """
    G = nx.MultiDiGraph(crs="EPSG:4326")
    grid_n = 6
    offsets = np.linspace(-span_m / 2.0, span_m / 2.0, grid_n)

    node_ids: Dict[Tuple[int, int], int] = {}
    nid = 1
    for i, north_m in enumerate(offsets):
        for j, east_m in enumerate(offsets):
            d_lat, d_lon = _meters_to_deg(center_lat, float(north_m), float(east_m))
            lat = round(center_lat + d_lat, 7)
            lon = round(center_lon + d_lon, 7)
            G.add_node(nid, y=lat, x=lon)
            node_ids[(i, j)] = nid
            nid += 1

    step_len = span_m / (grid_n - 1)
    for i in range(grid_n):
        for j in range(grid_n):
            u = node_ids[(i, j)]
            u_pt = (G.nodes[u]["x"], G.nodes[u]["y"])
            for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < grid_n and 0 <= nj < grid_n:
                    v = node_ids[(ni, nj)]
                    v_pt = (G.nodes[v]["x"], G.nodes[v]["y"])
                    geom = LineString([u_pt, v_pt])
                    G.add_edge(u, v, key=0, length=step_len, highway="secondary", geometry=geom)

    return G


def _cluster_detections(detections: List[Dict[str, Any]], cluster_radius_m: float = 65.0) -> List[Dict[str, Any]]:
    """Group spatially close georeferenced detections into high-density emergency clusters."""
    if not detections:
        return []

    clusters: List[Dict[str, Any]] = []
    for det in detections:
        lat = float(det["latitude"])
        lon = float(det["longitude"])
        cls = str(det.get("object_class", "unknown"))

        assigned = False
        for cl in clusters:
            d_lat, d_lon = _meters_to_deg(cl["center_lat"], cluster_radius_m, cluster_radius_m)
            if abs(lat - cl["center_lat"]) <= abs(d_lat) and abs(lon - cl["center_lon"]) <= abs(d_lon):
                n = cl["count"]
                cl["center_lat"] = round((cl["center_lat"] * n + lat) / (n + 1), 7)
                cl["center_lon"] = round((cl["center_lon"] * n + lon) / (n + 1), 7)
                cl["count"] += 1
                cl["class_counts"][cls] = cl["class_counts"].get(cls, 0) + 1
                assigned = True
                break

        if not assigned:
            clusters.append(
                {
                    "cluster_id": f"CLUSTER_{len(clusters) + 1:02d}",
                    "center_lat": lat,
                    "center_lon": lon,
                    "count": 1,
                    "class_counts": {cls: 1},
                }
            )

    # Sort clusters by urgency weight (people weighted highest, then debris/flood, then vehicles/buildings)
    for cl in clusters:
        cc = cl["class_counts"]
        cl["urgency_score"] = round(
            cc.get("person", 0) * 10.0
            + cc.get("debris_damage", 0) * 5.0
            + cc.get("flooded_zone", 0) * 4.0
            + cc.get("building", 0) * 3.0
            + cc.get("vehicle", 0) * 2.0,
            2,
        )

    clusters.sort(key=lambda c: c["urgency_score"], reverse=True)
    return clusters


def analyze_accessibility(
    center_lat: float,
    center_lon: float,
    flood_polygons: gpd.GeoDataFrame | List[Polygon],
    detections: List[Dict[str, Any]],
    search_radius_m: int = 900,
) -> Dict[str, Any]:
    """
    Downloads the local road network and nearby hospitals/shelters via OpenStreetMap (osmnx),
    marks road edges intersecting flood zones or collapsed buildings as BLOCKED,
    and calculates shortest accessible routes from emergency depots to high-density detection clusters.
    """
    # Normalize flood polygons into a list of Shapely geometries
    hazard_polys: List[Polygon] = []
    if isinstance(flood_polygons, gpd.GeoDataFrame):
        hazard_polys = [g for g in flood_polygons.geometry if g is not None and not g.is_empty]
    elif isinstance(flood_polygons, list):
        hazard_polys = [g for g in flood_polygons if g is not None and not g.is_empty]

    # Add small buffer (~12m) around debris/collapsed building detections to block adjacent street segments
    d_lat_buf, d_lon_buf = _meters_to_deg(center_lat, 12.0, 12.0)
    deg_buf = max(abs(d_lat_buf), abs(d_lon_buf))
    for det in detections:
        if det.get("object_class") in ("debris_damage", "flooded_zone"):
            pt = Point(float(det["longitude"]), float(det["latitude"]))
            hazard_polys.append(pt.buffer(deg_buf))

    # 1. Fetch OSM road network (strict 10s wall-clock timeout + resilient synthetic fallback)
    try:
        def _fetch_osm_graph() -> nx.MultiDiGraph:
            g_live = ox.graph_from_point((center_lat, center_lon), dist=search_radius_m, network_type="drive")
            return ox.distance.add_edge_lengths(g_live)

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_fetch_osm_graph)
        try:
            G = future.result(timeout=10.0)
            osm_source = "OpenStreetMap Live"
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    except Exception as exc:
        logger.warning(f"OSMnx live graph download unavailable ({exc}); using local grid fallback.")
        G = _build_fallback_road_graph(center_lat, center_lon, span_m=search_radius_m * 1.4)
        osm_source = "Synthetic Local Grid Fallback"

    # 2. Fetch nearby hospitals, shelters, and emergency depots via OSMnx (only when live OSM is reachable)
    facilities: List[Dict[str, Any]] = []
    if osm_source == "OpenStreetMap Live":
        try:
            tags = {"amenity": ["hospital", "clinic", "shelter", "fire_station", "police"]}
            pois = ox.features_from_point((center_lat, center_lon), tags=tags, dist=search_radius_m)
            for idx, row in pois.iterrows():
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                pt = geom.centroid
                amenity = str(row.get("amenity", "facility"))
                name = str(row.get("name", f"{amenity.title()} Hub"))
                if name == "nan":
                    name = f"{amenity.title()} Hub"
                facilities.append(
                    {
                        "facility_id": f"FAC_{len(facilities) + 1:02d}",
                        "name": name,
                        "type": amenity,
                        "latitude": round(pt.y, 7),
                        "longitude": round(pt.x, 7),
                    }
                )
        except Exception as exc:
            logger.warning(f"OSMnx POI lookup skipped ({exc}); seeding default emergency depots.")

    # Ensure at least two emergency response depots exist on the periphery of the AOI
    if len(facilities) < 2:
        d_lat_n, d_lon_e = _meters_to_deg(center_lat, search_radius_m * 0.55, search_radius_m * 0.55)
        facilities.extend(
            [
                {
                    "facility_id": "DEPOT_NORTH_EAST",
                    "name": "Regional Disaster Response Base (NE)",
                    "type": "emergency_depot",
                    "latitude": round(center_lat + d_lat_n, 7),
                    "longitude": round(center_lon + d_lon_e, 7),
                },
                {
                    "facility_id": "HOSP_SOUTH_WEST",
                    "name": "District General Hospital & Relief Camp (SW)",
                    "type": "hospital",
                    "latitude": round(center_lat - d_lat_n, 7),
                    "longitude": round(center_lon - d_lon_e, 7),
                },
            ]
        )

    # 3. Inspect every road edge and mark edges intersecting hazard polygons as BLOCKED
    blocked_edges: List[Dict[str, Any]] = []
    accessible_edges: List[Dict[str, Any]] = []
    G_accessible = G.copy()

    for u, v, k, data in G.edges(keys=True, data=True):
        if "geometry" in data and data["geometry"] is not None:
            edge_geom = data["geometry"]
        else:
            edge_geom = LineString(
                [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
            )

        is_blocked = any(edge_geom.intersects(poly) for poly in hazard_polys)
        coords_latlon = [[round(lat, 7), round(lon, 7)] for lon, lat in edge_geom.coords]
        length_m = round(float(data.get("length", 50.0)), 1)

        edge_info = {
            "u": u,
            "v": v,
            "length_m": length_m,
            "status": "BLOCKED" if is_blocked else "ACCESSIBLE",
            "coordinates": coords_latlon,
        }

        if is_blocked:
            blocked_edges.append(edge_info)
            if G_accessible.has_edge(u, v, k):
                G_accessible.remove_edge(u, v, k)
        else:
            accessible_edges.append(edge_info)

    # 4. Cluster detections & compute shortest accessible routes from nearest emergency depot
    clusters = _cluster_detections(detections)
    routes: List[Dict[str, Any]] = []

    # Use undirected view of accessible road graph for resilient disaster routing
    G_undirected = G_accessible.to_undirected()

    for cluster in clusters[:5]:  # Top 5 priority clusters
        best_route: Optional[Dict[str, Any]] = None
        target_node = ox.distance.nearest_nodes(G, cluster["center_lon"], cluster["center_lat"])

        for fac in facilities:
            origin_node = ox.distance.nearest_nodes(G, fac["longitude"], fac["latitude"])
            try:
                node_path = nx.shortest_path(G_undirected, origin_node, target_node, weight="length")
                path_coords = [
                    [round(float(G.nodes[n]["y"]), 7), round(float(G.nodes[n]["x"]), 7)]
                    for n in node_path
                ]
                total_dist = 0.0
                for n1, n2 in zip(node_path[:-1], node_path[1:]):
                    edge_dict = G_undirected.get_edge_data(n1, n2)
                    first_edge = next(iter(edge_dict.values()))
                    total_dist += float(first_edge.get("length", 40.0))

                candidate = {
                    "cluster_id": cluster["cluster_id"],
                    "urgency_score": cluster["urgency_score"],
                    "origin_facility": fac["name"],
                    "origin_type": fac["type"],
                    "origin_coords": [fac["latitude"], fac["longitude"]],
                    "destination_coords": [cluster["center_lat"], cluster["center_lon"]],
                    "route_status": "ACCESSIBLE",
                    "distance_m": round(total_dist, 1),
                    "eta_minutes": round((total_dist / 1000.0) / 25.0 * 60.0, 1),  # ~25 km/h disaster speed
                    "waypoints": path_coords,
                }
                if best_route is None or candidate["distance_m"] < best_route["distance_m"]:
                    best_route = candidate
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

        if best_route is None:
            # All ground roads blocked -> flag for UAV airdrop / boat rescue
            nearest_fac = facilities[0]
            best_route = {
                "cluster_id": cluster["cluster_id"],
                "urgency_score": cluster["urgency_score"],
                "origin_facility": nearest_fac["name"],
                "origin_type": nearest_fac["type"],
                "origin_coords": [nearest_fac["latitude"], nearest_fac["longitude"]],
                "destination_coords": [cluster["center_lat"], cluster["center_lon"]],
                "route_status": "ISOLATED_AIR_BOAT_ONLY",
                "distance_m": None,
                "eta_minutes": None,
                "waypoints": [
                    [nearest_fac["latitude"], nearest_fac["longitude"]],
                    [cluster["center_lat"], cluster["center_lon"]],
                ],
            }

        routes.append(best_route)

    total_edges = len(blocked_edges) + len(accessible_edges)
    blockage_pct = round((len(blocked_edges) / max(total_edges, 1)) * 100.0, 1)

    logger.info(
        f"Accessibility analysis ({osm_source}): {len(blocked_edges)}/{total_edges} road segments BLOCKED "
        f"({blockage_pct}%), {len(routes)} cluster routes planned."
    )

    return {
        "osm_source": osm_source,
        "total_road_segments": total_edges,
        "blocked_road_count": len(blocked_edges),
        "accessible_road_count": len(accessible_edges),
        "road_blockage_pct": blockage_pct,
        "facilities": facilities,
        "clusters": clusters,
        "routes": routes,
        "blocked_edges": blocked_edges[:150],       # Capped for lightweight JSON/UI rendering
        "accessible_edges": accessible_edges[:250],
    }


def analyze_spatial_context(
    pre_image_path: str = "data/satellite/pre_disaster.png",
    post_image_path: str = "data/satellite/post_disaster.png",
    georeferenced_detections: Optional[List[Dict[str, Any]]] = None,
) -> dict:
    """Perform pre/post disaster change detection and OSM road accessibility analysis."""
    detections = georeferenced_detections or []

    if detections:
        center_lat = float(np.mean([d["latitude"] for d in detections]))
        center_lon = float(np.mean([d["longitude"] for d in detections]))
    else:
        center_lat, center_lon = 13.082700, 80.270700

    flood_gdf, sat_summary = analyze_satellite_change(
        pre_img_path=pre_image_path,
        post_img_path=post_image_path,
        center_lat=center_lat,
        center_lon=center_lon,
    )

    access_summary = analyze_accessibility(
        center_lat=center_lat,
        center_lon=center_lon,
        flood_polygons=flood_gdf,
        detections=detections,
    )

    return {
        "aoi_center": {"latitude": round(center_lat, 7), "longitude": round(center_lon, 7)},
        "satellite_analysis": sat_summary,
        "accessibility_analysis": access_summary,
    }


if __name__ == "__main__":
    sample_dets = [
        {"object_class": "person", "latitude": 13.0831, "longitude": 80.2712},
        {"object_class": "person", "latitude": 13.0832, "longitude": 80.2713},
        {"object_class": "building", "latitude": 13.0825, "longitude": 80.2704},
    ]
    result = analyze_spatial_context(georeferenced_detections=sample_dets)
    print(
        f"Affected zones: {result['satellite_analysis']['total_affected_zones']} | "
        f"Blocked roads: {result['accessibility_analysis']['blocked_road_count']}"
    )