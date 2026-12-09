# SATQUERY-AI by DHVANI

[![Live App](https://shields.io)](https://satquery-ai-dhvani-2026.streamlit.app/)

**Live App:** [https://satquery-ai-dhvani-2026.streamlit.app/](https://satquery-ai-dhvani-2026.streamlit.app/)

**Plain-English Satellite Scene Understanding, Change Detection & Visual Place Finder**

SATQUERY-AI analyzes satellite and aerial imagery to describe landmarks in clear everyday English, highlight changes between two dates, and identify places worldwide using embedded map metadata, OCR label extraction, local Vision-Language narration (`Qwen2.5-VL`), and an offline worldwide gazetteer database.

---

## Key Features

* **Plain-English Landmark & Scene Narration:** Translates complex satellite imagery into clear, everyday sentences describing buildings, water bodies, roads, bridges, and terrain without overwhelming technical jargon.
* **Bi-Temporal Change Intelligence:** Compares earlier and newer imagery side-by-side to highlight urban expansion, land clearing, or water-level shifts.
* **Worldwide Place & Location Finder:** Automatically resolves locations from GeoTIFF coordinates, EXIF GPS tags, visible map/road labels (OCR), custom indexed reference tiles, and global visual terrain matching backed by an offline worldwide gazetteer database.
* **Cross-Modal Optical + SAR Support:** Combines optical and Synthetic Aperture Radar (SAR) imagery for all-weather ground observation.
* **Dual Interface (Web App + CLI):** Use the interactive Streamlit web dashboard or run fast terminal workflows directly from Git Bash.

---

## Quick Start (Local)

```bash
git clone https://github.com
cd Satquery-AI-Dhvani
python -m venv venv
source venv/Scripts/activate   # On Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

# Observe a single scene and identify its location
./satquery ask --image path/to/scene.png -p "What is observed and where is this place?"

# Compare two dates to detect changes
./satquery ask --before t1.png --after t2.png -p "What changed between these two dates?"

# Index custom reference satellite tiles for exact visual matching
./satquery index-places

