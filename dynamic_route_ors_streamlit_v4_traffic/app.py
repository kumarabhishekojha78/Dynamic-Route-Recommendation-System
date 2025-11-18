"""
Dynamic Route Recommendation System — DL prototype
Run with: streamlit run app.py
If you don't have an ORS API key, leave it blank — demo synthetic routes will be used.
"""

import streamlit as st
import openrouteservice
import folium
from streamlit.components.v1 import html
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from folium.plugins import HeatMap
from datetime import datetime
import random
import math
from math import radians, sin, cos, sqrt, atan2

# -----------------------------
# Helper functions
# -----------------------------
def perturb_midpoint(lat1, lon1, lat2, lon2, radius_m=500):
    """Create a perturbed midpoint between start and end to generate alternative route."""
    mid_lat = (lat1 + lat2) / 2.0
    mid_lon = (lon1 + lon2) / 2.0
    # rough conversion: 1 deg lat ~111 km
    delta_deg = radius_m / 111000.0
    angle = random.random() * 2 * math.pi
    return mid_lat + delta_deg * math.sin(angle), mid_lon + delta_deg * math.cos(angle)

def coords_to_ors_format(coord_list):
    """Convert [(lat, lon), ...] -> [(lon, lat), ...] for ORS"""
    return [(c[1], c[0]) for c in coord_list]

def extract_summary(route_geojson):
    """Extract distance (m) and duration (s) from ORS response geojson (defensive)."""
    try:
        summary = route_geojson["features"][0]["properties"]["summary"]
        return summary["distance"], summary["duration"]
    except Exception:
        # fallback if provided differently or synthetic format
        try:
            props = route_geojson["features"][0].get("properties", {})
            s = props.get("summary", {})
            return s.get("distance"), s.get("duration")
        except Exception:
            return None, None

def route_geometry_to_latlon_list(route_geojson):
    """Extract coordinate list (lat, lon) from ORS geojson geometry (defensive)."""
    try:
        coords = route_geojson["features"][0]["geometry"]["coordinates"]
        return [(c[1], c[0]) for c in coords]
    except Exception:
        return []

def simulate_accident_density_along_route(route_coords, n_hotspots=10):
    """Simulate accident hotspots (lat, lon, intensity) around route bounding box"""
    # route_coords is list of (lon, lat) or (lat, lon); ensure we read lats/lons defensively
    if not route_coords:
        return []
    # try treat as sequence of coordinate pairs
    try:
        lats = [c[1] if len(c) >= 2 else c[0] for c in route_coords]
        lons = [c[0] if len(c) >= 2 else c[1] for c in route_coords]
    except Exception:
        # last-resort
        lats = [pair[0] for pair in route_coords]
        lons = [pair[1] for pair in route_coords]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)
    hotspots = []
    for _ in range(n_hotspots):
        hotspots.append((
            random.uniform(min_lat, max_lat),
            random.uniform(min_lon, max_lon),
            random.uniform(0.08, 1.0)
        ))
    return hotspots

def folium_route_color(score):
    """Map a normalized route score [0..1] -> color (lower better)"""
    if score < 0.4:
        return "green"
    elif score < 0.7:
        return "orange"
    else:
        return "red"

def step_risk_estimate(route_risk, step_distance_m):
    """
    Derive a simple step-level risk estimate from route-level risk and step distance.
    """
    scale = 1.0 + min(0.5, step_distance_m / 10000.0)
    return float(np.clip(route_risk * scale, 0.0, 1.0))

def risk_to_html_color(risk):
    if risk < 0.33:
        return "#1a7f1a"  # green-ish
    elif risk < 0.66:
        return "#ff8c00"  # orange
    else:
        return "#e03131"  # red

# Haversine distance (meters)
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = radians(lat1)
    phi2 = radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi/2.0)**2 + cos(phi1)*cos(phi2)*sin(dlambda/2.0)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

# Synthetic route generator (for demo mode)
def generate_synthetic_route(coord_start, coord_end, n_points=25, speed_kmph=40.0):
    """
    Build a geojson-like route with:
    - features[0].properties.summary.distance (meters) and duration (seconds)
    - geometry.coordinates -> list of [lon, lat]
    - segments[0].steps -> steps list with distance, duration, instruction
    """
    lat1, lon1 = coord_start
    lat2, lon2 = coord_end
    coords = []
    for i in range(n_points):
        t = i / (n_points - 1)
        lat = lat1 + t * (lat2 - lat1)
        lon = lon1 + t * (lon2 - lon1)
        coords.append([lon, lat])
    # compute total distance using haversine over points
    total_m = 0.0
    for i in range(1, len(coords)):
        a_lat, a_lon = coords[i-1][1], coords[i-1][0]
        b_lat, b_lon = coords[i][1], coords[i][0]
        d = haversine_m(a_lat, a_lon, b_lat, b_lon)
        total_m += d
    # estimate duration (seconds) from speed
    speed_m_s = (speed_kmph * 1000.0) / 3600.0
    total_s = total_m / (speed_m_s + 1e-6)
    # Make some simple steps by grouping coordinates
    steps = []
    step_count = min(8, len(coords)-1)
    pts_per_step = max(1, len(coords)//step_count)
    for si in range(step_count):
        idx0 = si * pts_per_step
        idx1 = min(len(coords)-1, (si+1) * pts_per_step)
        a_lat, a_lon = coords[idx0][1], coords[idx0][0]
        b_lat, b_lon = coords[idx1][1], coords[idx1][0]
        d = haversine_m(a_lat, a_lon, b_lat, b_lon)
        # simple duration proportional
        dur = d / (speed_m_s + 1e-6)
        instr = f"Follow road for {d/1000.0:.2f} km towards point {si+1}"
        steps.append({"distance": d, "duration": dur, "instruction": instr})
    # Compose geojson-like structure
    feature = {
        "type": "Feature",
        "properties": {
            "summary": {"distance": total_m, "duration": total_s},
            # segments with steps to mimic ORS structure
            "segments": [{"steps": steps}]
        },
        "geometry": {"type": "LineString", "coordinates": coords}
    }
    return {"type": "FeatureCollection", "features": [feature]}

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Dynamic Route Recommendation (DL prototype)", layout="wide")
st.title("🚗 Dynamic Route Recommendation System — DL Prototype")

# Sidebar inputs
st.sidebar.header("Inputs & Settings")
api_key = st.sidebar.text_input("OpenRouteService API Key (optional - demo works without)", type="password")

start_lat = st.sidebar.number_input("Start Latitude", value=12.9716, format="%.6f")
start_lon = st.sidebar.number_input("Start Longitude", value=77.5946, format="%.6f")
end_lat = st.sidebar.number_input("End Latitude", value=12.9352, format="%.6f")
end_lon = st.sidebar.number_input("End Longitude", value=77.6245, format="%.6f")

mode = st.sidebar.selectbox("Travel Mode", ["driving-car", "cycling-regular", "foot-walking"])
weather = st.sidebar.selectbox("Current Weather (simulated)", ["clear", "rain", "heavy_rain", "fog", "snow"])
n_alternatives = st.sidebar.slider("Number of alternative routes", 0, 3, 1)
run_btn = st.sidebar.button("Get Routes & Recommend")

st.sidebar.markdown("---")
st.sidebar.markdown("Upload historical CSV (optional) to train models (columns: distance_m, duration_min, hour, weather_f, risk)")
hist_file = st.sidebar.file_uploader("Historical data CSV", type=["csv"])

st.markdown("""
This demo uses synthetic data to train small MLP models (time/risk/ranking) so the UI shows ML outputs immediately.
If you want real routes, provide an OpenRouteService API key in the sidebar.
""")

# -----------------------------
# Prepare (or train) small ML models on synthetic data
# -----------------------------
@st.cache_resource
def prepare_models(random_seed=42):
    rng = np.random.RandomState(random_seed)

    # Synthetic dataset
    N = 2000
    distances = rng.uniform(500, 50000, size=N)         # meters
    hours = rng.randint(0, 24, size=N)
    weather_f = rng.choice([1.0, 1.3, 1.7, 1.5, 2.0], size=N)  # clear, rain, heavy_rain, fog, snow
    base_time = distances / 1500.0 * 60.0  # baseline minutes
    tod_factor = 1.0 + 0.7 * (np.exp(-0.5*((hours-8)/2.5)**2) + np.exp(-0.5*((hours-18)/2.5)**2))
    durations = base_time * tod_factor * weather_f * rng.uniform(0.8, 1.3, size=N)  # minutes
    risk = np.clip(0.1 + (distances / 50000.0) * 0.3 + (weather_f - 1.0) * 0.4 + rng.normal(0, 0.05, size=N), 0, 1)

    df = pd.DataFrame({
        "distance_m": distances,
        "hour": hours,
        "weather_f": weather_f,
        "duration_min": durations,
        "risk": risk
    })

    # Time regressor
    X = df[["distance_m", "hour", "weather_f"]].values
    y = df["duration_min"].values
    scaler_X = StandardScaler().fit(X)
    Xs = scaler_X.transform(X)
    reg = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, random_state=random_seed)
    reg.fit(Xs, y)

    # Risk regressor
    Xr = df[["distance_m", "hour", "weather_f"]].values
    yr = df["risk"].values
    scaler_r = StandardScaler().fit(Xr)
    Xrs = scaler_r.transform(Xr)
    risk_model = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=400, random_state=random_seed+1)
    risk_model.fit(Xrs, yr)

    # Ranking model
    combos = []
    scores = []
    for _ in range(1500):
        d = rng.uniform(500, 50000)
        h = rng.randint(0, 24)
        w = rng.choice([1.0, 1.3, 1.7, 1.5, 2.0])
        pred_time = reg.predict(scaler_X.transform([[d, h, w]]))[0]
        r = risk_model.predict(scaler_r.transform([[d, h, w]]))[0]
        s = 0.6 * (pred_time / 200.0) + 0.4 * r
        combos.append([d, pred_time, r])
        scores.append(s)
    Xrank = np.array(combos)
    scaler_rank = StandardScaler().fit(Xrank)
    Xrank_s = scaler_rank.transform(Xrank)
    rank_model = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=400, random_state=random_seed+2)
    rank_model.fit(Xrank_s, scores)

    return {
        "time_reg": reg,
        "time_scaler": scaler_X,
        "risk_reg": risk_model,
        "risk_scaler": scaler_r,
        "rank_reg": rank_model,
        "rank_scaler": scaler_rank
    }

models = prepare_models()

# -----------------------------
# Main: get routes and compute analytics
# -----------------------------
if run_btn:
    route_candidates = []
    coord_start = (start_lat, start_lon)
    coord_end = (end_lat, end_lon)

    use_demo = False
    client = None
    if api_key:
        try:
            client = openrouteservice.Client(key=api_key)
        except Exception as e:
            st.warning(f"OpenRouteService client init failed — falling back to demo mode. ({e})")
            client = None

    # Primary route: try ORS if available, else synthetic
    try:
        if client:
            coords_ors = coords_to_ors_format([coord_start, coord_end])
            route_main = client.directions(coords_ors, profile=mode, format="geojson")
            route_candidates.append(("primary", route_main))
        else:
            use_demo = True
            route_main = generate_synthetic_route(coord_start, coord_end)
            route_candidates.append(("primary_demo", route_main))
    except Exception as e:
        st.warning(f"Primary route failed: {e}. Using demo synthetic route.")
        route_candidates.append(("primary_demo", generate_synthetic_route(coord_start, coord_end)))

    # Alternatives
    for i in range(n_alternatives):
        mid = perturb_midpoint(start_lat, start_lon, end_lat, end_lon, radius_m=350 + i * 300)
        try:
            if client:
                coords_alt = coords_to_ors_format([coord_start, mid, coord_end])
                route_alt = client.directions(coords_alt, profile=mode, format="geojson")
                route_candidates.append((f"alt_{i+1}", route_alt))
            else:
                route_alt = generate_synthetic_route(coord_start, coord_end, n_points=30)
                route_candidates.append((f"alt_demo_{i+1}", route_alt))
        except Exception as e:
            st.warning(f"Alternative route {i+1} failed: {e}")

    if len(route_candidates) == 0:
        st.error("No routes available.")
    else:
        now = datetime.now()
        hour = now.hour
        weather_factor_map = {"clear":1.0, "rain":1.3, "heavy_rain":1.7, "fog":1.5, "snow":2.0}
        w_factor = weather_factor_map.get(weather, 1.0)

        candidate_infos = []
        for name, route in route_candidates:
            dist_m, dur_s = extract_summary(route)
            if dist_m is None:
                st.warning(f"Route {name} missing summary; attempting fallback geometry extraction.")
                # fallback: compute distance from geometry
                coords = route_geometry_to_latlon_list(route)
                total_m = 0.0
                for i in range(1, len(coords)):
                    total_m += haversine_m(coords[i-1][0], coords[i-1][1], coords[i][0], coords[i][1])
                dist_m = total_m
                dur_s = (dist_m / (40.0 * 1000.0 / 3600.0)) if dist_m > 0 else 0.0

            dur_min = dur_s / 60.0
            X_feat = np.array([[dist_m, hour, w_factor]])
            pred_min = float(models["time_reg"].predict(models["time_scaler"].transform(X_feat))[0])
            risk_val = float(models["risk_reg"].predict(models["risk_scaler"].transform(X_feat))[0])
            risk_val = float(np.clip(risk_val, 0.0, 1.0))
            rank_input = np.array([[dist_m, pred_min, risk_val]])
            rank_score = float(models["rank_reg"].predict(models["rank_scaler"].transform(rank_input))[0])
            route_coords = route_geometry_to_latlon_list(route)
            hotspots = simulate_accident_density_along_route(route.get("features", [{}])[0].get("geometry", {}).get("coordinates", []), n_hotspots=12)
            candidate_infos.append({
                "name": name,
                "route": route,
                "distance_m": dist_m,
                "ors_duration_min": dur_min,
                "pred_duration_min": pred_min,
                "risk": risk_val,
                "rank_score": rank_score,
                "route_coords": route_coords,
                "hotspots": hotspots
            })

        # Build Folium map
        avg_lat = (start_lat + end_lat) / 2.0
        avg_lon = (start_lon + end_lon) / 2.0
        m = folium.Map(location=[avg_lat, avg_lon], zoom_start=13)
        folium.Marker([start_lat, start_lon], tooltip="Start", icon=folium.Icon(color="green")).add_to(m)
        folium.Marker([end_lat, end_lon], tooltip="End", icon=folium.Icon(color="red")).add_to(m)

        heat_points = []
        scores_list = [c["rank_score"] for c in candidate_infos] or [0.0]
        min_score = min(scores_list)
        max_score = max(scores_list)

        for info in candidate_infos:
            denom = (max_score - min_score) if (max_score - min_score) > 1e-9 else 1.0
            score_norm = (info["rank_score"] - min_score) / denom
            color = folium_route_color(score_norm)
            # Create style function closure
            def _style_func_factory(color_value):
                return lambda feat: {"color": color_value, "weight": 5, "opacity": 0.8}
            try:
                folium.GeoJson(
                    info["route"],
                    name=info["name"],
                    tooltip=f"{info['name']} | ORS:{info['ors_duration_min']:.1f}m | Pred:{info['pred_duration_min']:.1f}m | Risk:{info['risk']:.2f}",
                    style_function=_style_func_factory(color)
                ).add_to(m)
            except Exception:
                # fallback: if route geometry present as coordinates, draw PolyLine
                try:
                    coords = info["route_coords"]
                    if coords:
                        folium.PolyLine(coords, color=color, weight=5, opacity=0.8, tooltip=info["name"]).add_to(m)
                except Exception:
                    pass

            for (hlat, hlon, intensity) in info["hotspots"]:
                heat_points.append([hlat, hlon, intensity * (0.5 + info["risk"])])

        if len(heat_points) > 0:
            HeatMap(heat_points, radius=18, blur=25, max_zoom=13).add_to(m)

        folium.LayerControl().add_to(m)
        # Ensure width is numeric or omitted. Passing None lets streamlit choose layout responsively.
        try:
            map_html = m._repr_html_()
            html(map_html, height=650)   # width omitted (must not be a string like "100%")
        except Exception as e:
            st.warning(f"Failed to render folium HTML directly: {e}. Attempting to save to iframe fallback.")
            tmp_html = "temp_map.html"
            m.save(tmp_html)
            with open(tmp_html, "r", encoding="utf-8") as f:
                html(f.read(), height=650)

        # -----------------------------
        # Route comparison & charts
        # -----------------------------
        st.subheader("Route Comparison & ML Outputs")
        comp_df = pd.DataFrame([
            {
                "route": info["name"],
                "distance_km": info["distance_m"] / 1000.0,
                "ors_duration_min": info["ors_duration_min"],
                "pred_duration_min": info["pred_duration_min"],
                "risk": info["risk"],
                "rank_score": info["rank_score"]
            } for info in candidate_infos
        ]).sort_values("rank_score")  # lower is better

        st.dataframe(comp_df.reset_index(drop=True))

        st.markdown("### Predicted vs ORS durations (minutes)")
        try:
            st.bar_chart(comp_df.set_index("route")[["ors_duration_min", "pred_duration_min"]])
        except Exception:
            st.write("Unable to draw duration chart (not enough data).")

        st.markdown("### Risk & Rank Score")
        try:
            st.bar_chart(comp_df.set_index("route")[["risk", "rank_score"]])
        except Exception:
            st.write("Unable to draw risk chart (not enough data).")

        # -----------------------------
        # RL-style agent (simulated)
        # -----------------------------
        st.subheader("RL-style Agent Simulation (Epsilon-Greedy)")
        epsilon = st.slider("RL exploration epsilon", 0.0, 1.0, 0.2)
        agent_scores = []
        for info in candidate_infos:
            util = info["pred_duration_min"] * 0.7 + info["risk"] * 50.0
            agent_scores.append(util)
        if random.random() < epsilon:
            chosen_idx = random.randrange(len(candidate_infos))
            exploration = True
        else:
            chosen_idx = int(np.argmin(agent_scores))
            exploration = False
        chosen_route = candidate_infos[chosen_idx]
        st.markdown(f"Agent selected route **{chosen_route['name']}** (exploration={exploration}) — Predicted {chosen_route['pred_duration_min']:.1f} min, Risk {chosen_route['risk']:.2f}")

        # -----------------------------
        # GNN placeholder
        # -----------------------------
        st.subheader("Simple Graph Embedding (GNN placeholder)")
        st.markdown("Placeholder: averages node-level features to produce a route embedding. Replace with a proper GNN for production.")
        embeddings = []
        for info in candidate_infos:
            coords = info["route_coords"]
            node_features = []
            for i in range(len(coords)):
                lat, lon = coords[i]
                if i == 0 or i == len(coords)-1:
                    curv = 0.0
                else:
                    a = coords[i-1]; b = coords[i]; c = coords[i+1]
                    v1 = (a[0]-b[0], a[1]-b[1]); v2 = (c[0]-b[0], c[1]-b[1])
                    dot = v1[0]*v2[0] + v1[1]*v2[1]
                    mag1 = math.hypot(v1[0], v1[1]) + 1e-6
                    mag2 = math.hypot(v2[0], v2[1]) + 1e-6
                    angle = math.acos(max(-1,min(1, dot/(mag1*mag2))))
                    curv = angle
                node_features.append([lat, lon, curv])
            if len(node_features) == 0:
                embeddings.append([0.0, 0.0, 0.0])
            else:
                node_features = np.array(node_features)
                embed = node_features.mean(axis=0)
                embeddings.append(embed)
        emb_df = pd.DataFrame(embeddings, columns=["avg_lat", "avg_lon", "avg_curvature"])
        emb_df["route"] = [c["name"] for c in candidate_infos]
        st.table(emb_df)

        # -----------------------------
        # NEW: Step-by-step instructions for each route (with colorized risk)
        # -----------------------------
        st.subheader("📌 Detailed Route Instructions (per-step risk highlighted)")
        st.markdown("Each step's color reflects a simple risk estimate (demo). Replace with a step-level risk model for production.")

        for info in candidate_infos:
            # collect steps safely
            steps = []
            try:
                steps = info["route"]["features"][0]["properties"]["segments"][0]["steps"]
            except Exception:
                steps = []

            header = f"Route {info['name']} — {info['distance_m']/1000:.2f} km | ORS {info['ors_duration_min']:.1f} min | Pred {info['pred_duration_min']:.1f} min | Risk {info['risk']:.2f}"
            with st.expander(header, expanded=False):
                if len(steps) == 0:
                    st.write("No step-by-step instructions available for this route.")
                else:
                    # render each step with colored risk
                    for si, step in enumerate(steps):
                        instr = step.get("instruction", "Proceed")
                        step_dist = float(step.get("distance", 0.0))  # meters
                        step_dur = float(step.get("duration", 0.0))   # seconds
                        step_dur_min = step_dur / 60.0
                        s_risk = step_risk_estimate(info["risk"], step_dist)
                        color = risk_to_html_color(s_risk)
                        html_line = f"""
                        <div style="margin:6px 0px;">
                            <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{color};margin-right:8px;vertical-align:middle;"></span>
                            <strong style="vertical-align:middle">{si+1}. {instr}</strong>
                            <div style="color:#555;margin-left:22px;">
                                <small>Distance: {step_dist/1000:.3f} km &nbsp;|&nbsp; Duration: {step_dur_min:.2f} min &nbsp;|&nbsp; Risk: <span style='color:{color};font-weight:600'>{s_risk:.2f}</span></small>
                            </div>
                        </div>
                        """
                        st.markdown(html_line, unsafe_allow_html=True)

        # -----------------------------
        # Export / Save option
        # -----------------------------
        st.subheader("Export Recommendation")
        export = st.button("Export top recommendation as JSON")
        if export:
            top = comp_df.sort_values("rank_score").iloc[0]
            top_name = top["route"]
            top_info = next((c for c in candidate_infos if c["name"] == top_name), candidate_infos[0])
            out = {
                "selected_route_name": top_info["name"],
                "distance_km": float(top_info["distance_m"] / 1000.0),
                "pred_duration_min": float(top_info["pred_duration_min"]),
                "risk": float(top_info["risk"]),
                "geojson_feature": top_info["route"]["features"][0]
            }
            st.json(out)

        st.success("Done — per-step risk highlighting is a demo. Replace step_risk_estimate with a trained step-level model for real use.")
