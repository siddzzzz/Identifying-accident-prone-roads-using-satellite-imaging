"""Interactive Streamlit dashboard for satellite-based accident-prone road analysis."""

from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from src.risk_analyzer import analyze_risk, save_risk_overlay
from src.road_extractor import build_road_network
from src.sample_data import generate_synthetic_satellite_image
from src.scale import resolve_scale
from src.simulator import run_india_traffic_simulation
from src.tile_fetcher import fetch_satellite_patch

st.set_page_config(page_title="Accident-Prone Road Identifier (India)", layout="wide")
st.title("Satellite-Based Accident-Prone Road Identifier (India)")

with st.sidebar:
    st.header("1. Satellite Input")
    mode = st.radio("Source", ["Synthetic Sample", "Upload Image", "Live Lat/Lon (Esri)"])
    uploaded = st.file_uploader("Upload PNG/JPG", type=["png", "jpg", "jpeg"]) if mode == "Upload Image" else None
    lat = st.number_input("Latitude", value=12.9177, format="%.4f") if mode == "Live Lat/Lon (Esri)" else 28.6139
    lon = st.number_input("Longitude", value=77.6238, format="%.4f") if mode == "Live Lat/Lon (Esri)" else 77.2090
    zoom = st.slider("Zoom", 16, 19, 18)

    st.header("2. India Traffic Simulation")
    vehicles = st.slider("Concurrent Vehicles", 15, 100, 45)
    steps = st.slider("Simulation Steps", 60, 500, 250)
    run_btn = st.button("Run Analysis", type="primary")

if run_btn:
    out_dir = Path("outputs/ui")
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "Upload Image" and uploaded is not None:
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        scale = resolve_scale(zoom=zoom, latitude_deg=lat)
    elif mode == "Live Lat/Lon (Esri)":
        img_path = fetch_satellite_patch(lat, lon, zoom=zoom, output_path=out_dir / "fetched.png")
        image_bgr = cv2.imread(str(img_path))
        scale = resolve_scale(zoom=zoom, latitude_deg=lat)
    else:
        img_path = generate_synthetic_satellite_image(out_dir / "sample.png")
        image_bgr = cv2.imread(str(img_path))
        scale = resolve_scale(meters_per_pixel=0.25)

    with st.spinner("Extracting roads & running India-tuned simulation..."):
        network = build_road_network(image_bgr, scale)
        conflicts = run_india_traffic_simulation(network, scale, steps=steps, target_vehicles=vehicles)
        report = analyze_risk(image_bgr.shape[:2], conflicts, scale, road_mask=network.mask)
        overlay_path = save_risk_overlay(image_bgr, report, out_dir / "risk_overlay.png")
        overlay_rgb = cv2.cvtColor(cv2.imread(str(overlay_path)), cv2.COLOR_BGR2RGB)

    col1, col2, col3 = st.columns(3)
    col1.metric("Accident-Prone?", "YES" if report.is_accident_prone else "NO")
    col2.metric("Total Conflicts", report.total_conflicts)
    col3.metric("Scale (m/px)", f"{scale.meters_per_pixel:.3f}")

    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Input Satellite Image", use_container_width=True)
    c2.image(overlay_rgb, caption="Risk Heatmap & Hotspots", use_container_width=True)

    st.subheader("Conflict Breakdown & Top Hotspots")
    st.json(report.counts_by_kind)
    st.table([{"Rank": i + 1, "X (px)": h.x_px, "Y (px)": h.y_px, "Risk": round(h.risk_score, 2)} for i, h in enumerate(report.hotspots)])
