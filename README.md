# Identifying Accident-Prone Roads Using Satellite Imaging

Predicts accident-prone road segments and junctions from satellite imagery by combining **scale calibration**, **road network extraction**, **India-tuned heterogeneous traffic simulation**, and **Surrogate Safety Measures (SSMs)**.

## Pipeline

1. **Scale Calibration** (`src/scale.py`) — Computes Ground Sample Distance (meters/pixel) from Web Mercator zoom + latitude, explicit GSD, or reference road width.
2. **Road Extraction & Directed Graph** (`src/road_extractor.py`) — Segments roads using shadow-robust LAB+CLAHE filtering (or optional SegFormer DL), builds a directed `NetworkX` graph, and samples endpoint-to-endpoint routes.
3. **India-Tuned Traffic Simulation** (`src/simulator.py`) — Simulates heterogeneous Indian traffic (two-wheelers, auto-rickshaws, cars, buses/trucks) with lateral gap-filtering, roadside friction, blind-corner sight distance, and wrong-side two-wheeler behavior.
4. **Risk Heatmap & Hotspots** (`src/risk_analyzer.py`) — Aggregates Time-to-Collision (TTC), Post-Encroachment Time (PET), near-miss, and harsh-braking events into a road-constrained risk heatmap.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Run on synthetic sample:**
```bash
python main.py
```

**Fetch a live Indian junction by coordinates & export simulation video:**
```bash
python main.py --lat 12.9177 --lon 77.6238 --zoom 18 --save-video
```

**Run on a local satellite image:**
```bash
python main.py --image your_image.png --zoom 19 --lat 28.6139 --vehicles 60
```

**Launch interactive Streamlit dashboard:**
```bash
streamlit run app.py
```

## Tests

```bash
python -m pytest -q
```
