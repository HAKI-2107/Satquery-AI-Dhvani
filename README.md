---
title: SATQUERY-AI by DHVANI
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.38.0
app_file: app.py
pinned: false
---

# SATQUERY-AI by DHVANI

[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://satquery-ai-dhvani-2026.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

**Multimodal Remote Sensing Observation, Change Intelligence & Visual Geolocalization**

SATQUERY-AI is an independent, full-stack remote sensing intelligence tool built by **Team DHVANI** (Vasavi College of Engineering, Hyderabad) for **Smart India Hackathon (SIH) 2026 – Problem Statement 26167**. Instead of relying on hosted AI Studio wrappers, the system combines local spectral feature extraction, SAR-optical cross-modal analysis, OCR text cues, and visual geolocalization into both an interactive web interface and a command-line workflow.

👉 **Try the Live App:** [https://satquery-ai-dhvani-2026.streamlit.app/](https://satquery-ai-dhvani-2026.streamlit.app/)

---

## Core Capabilities

* **Observe Image & Find Place:** Analyzes single optical satellite or aerial frames to extract land-cover composition, structural footprints, embedded text/map annotations, and estimated geographic coordinates.
* **Compare Two Dates (Bi-Temporal Change Detection):** Aligns and compares pre-event and post-event imagery to highlight surface changes, urban expansion, vegetation shifts, or flood/disaster impact.
* **Cross-Modal SAR + Optical Fusion:** Pairs Synthetic Aperture Radar (SAR) backscatter texture with optical imagery to maintain structural visibility under cloud cover or low-light conditions.
* **Custom Reference Tiles:** Lets users upload, label, and index their own GeoTIFF/PNG/JPEG reference tiles locally for custom region matching and similarity retrieval.

---

## System Architecture

```text
Satquery-AI-Dhvani/
├── app.py                  # Streamlit web interface (interactive analysis & tile indexing)
├── cli.py                  # Command-line interface for batch/scripted scene queries
├── src/
│   ├── agent.py            # Orchestration layer routing queries across engines
│   ├── spectral_engine.py  # Spectral indices, histogram/texture stats & bi-temporal diffing
│   └── geolocator.py       # Feature matching, OCR cues & coordinate estimation
├── sample_pack/            # Sample optical, bi-temporal, and SAR test scenes
├── assets/                 # Preview dashboard & walkthrough visuals
├── tests/                  # Automated CLI and pipeline tests
├── requirements.txt        # Python dependencies
└── packages.txt            # System-level Linux packages (libgl1, libglib2.0-0)
```

### Processing Pipeline

1. **Ingestion & Preprocessing:** Reads standard image formats (`.png`, `.jpg`, `.jpeg`) and geospatial rasters (`.tif`, `.tiff`) via OpenCV and Rasterio.
2. **Spectral & Structural Extraction (`src/spectral_engine.py`):** Computes normalized vegetation/water/built-up proxies, edge density, and pixel-wise bi-temporal change maps.
3. **Geolocalization & Tile Matching (`src/geolocator.py`):** Matches visual descriptors against indexed reference tiles and extracts geographic text markers using RapidOCR and Geopy.
4. **Query Synthesis (`src/agent.py`):** Aggregates quantitative metrics and spatial findings into structured responses for either the Streamlit UI or CLI output.

---

## Local Setup & Installation

### 1. Clone the Repository

```bash
git clone [https://github.com/HAKI-2107/Satquery-AI-Dhvani.git](https://github.com/HAKI-2107/Satquery-AI-Dhvani.git)
cd Satquery-AI-Dhvani
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Streamlit Web App Locally

```bash
streamlit run app.py
```

---

## CLI Usage

If you prefer running inference directly from the terminal without launching the browser UI:

```bash
# Single-scene observation and geolocalization
python cli.py --mode observe --image sample_pack/urban_port.png --query "Identify land use and estimate region"

# Bi-temporal change detection between two dates
python cli.py --mode compare --before sample_pack/flood_pre.png --after sample_pack/flood_post.png

# Cross-modal SAR + Optical analysis
python cli.py --mode fusion --optical sample_pack/coast_optical.png --sar sample_pack/coast_sar.png
```

*(Note: Adjust flag names if you customized argument parsers inside `cli.py`.)*

---

## Sample Gallery & Test Scenes

You can test the application using the sample scenes included in the [`sample_pack/`](./sample_pack) directory or directly in the [live Streamlit deployment](https://satquery-ai-dhvani-2026.streamlit.app/):

| Mode | Sample File | What to Test |
| --- | --- | --- |
| **Observe & Geolocate** | [`sample_pack/optical_sample.png`](./sample_pack) | Land-cover breakdown, structural density, and coordinate estimation |
| **Bi-Temporal Change** | [`sample_pack/date_t1.png`](./sample_pack) & [`sample_pack/date_t2.png`](./sample_pack) | Detecting construction, water-level shifts, or vegetation loss across dates |
| **SAR + Optical Fusion** | [`sample_pack/sar_patch.png`](./sample_pack) | Backscatter structural delineation alongside optical context |

---

## Tech Stack

* **Frontend:** Streamlit
* **Computer Vision & Geospatial:** OpenCV (`opencv-python-headless`), Rasterio, Geopy, RapidOCR (`rapidocr-onnxruntime`)
* **ML & Data Processing:** PyTorch, Hugging Face Transformers, NumPy, Pandas

---

## Team DHVANI

Developed by **T.K.V.K. Indeevar** (`@HAKI-2107`) and **Team DHVANI** — Department of Electronics and Communication Engineering (ECE), **Vasavi College of Engineering**, Hyderabad.

## License

This project is released under the [MIT License](LICENSE).
