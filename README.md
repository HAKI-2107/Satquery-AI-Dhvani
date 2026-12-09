# SATQUERY-AI by DHVANI

[![SATQUERY-AI CI](https://github.com)](https://github.com)
[![Live App](https://shields.io)](https://streamlit.app)
[![CI Pipeline](https://github.com)](https://github.com)

**Live App:** [https://streamlit.app](https://streamlit.app)

**Plain-English Satellite Scene Understanding, Change Detection & Visual Place Finder**

SATQUERY-AI analyzes satellite and aerial imagery to describe landmarks in clear everyday English, highlight changes between two dates, and identify places worldwide using embedded map metadata, OCR label extraction, local Vision-Language narration (`Qwen2.5-VL`), and an offline worldwide gazetteer database.

---

## Live App Preview & Animated Walkthrough

| Live Dashboard Preview | Bi-Temporal Change Walkthrough |
|---|---|
| ![Live App Preview](assets/app_preview.png) | ![Demo Walkthrough](assets/demo_walkthrough.gif) |

---

## Sample Image Gallery & 1-Click Download Pack

Test all four analysis modes directly inside the live app's **1-Click Sample Gallery** or download the full sample bundle:

* **Download Full Pack:** [`sample_pack/SatQuery_Sample_Pack.zip`](sample_pack/SatQuery_Sample_Pack.zip)

| Sample Scene | Analysis Mode | Preview |
|---|---|---|
| **Kathmandu Valley, Nepal** (`sample_pack/Kathmandu_Valley_Nepal.png`) | Single-Image Observation & Place Finder | ![Kathmandu Sample](sample_pack/Kathmandu_Valley_Nepal.png) |
| **Hussain Sagar, Hyderabad** (`sample_pack/Hussain_Sagar_Hyderabad.png`) | Urban & Water Land-Cover Analysis | ![Hyderabad Sample](sample_pack/Hussain_Sagar_Hyderabad.png) |
| **Urban Expansion (2021 vs 2026)** (`Urban_Change_Before_2021.png` → `Urban_Change_After_2026.png`) | Bi-Temporal Change Detection | ![Change Before](sample_pack/Urban_Change_Before_2021.png) |
| **Godavari Flood (Optical + SAR Pair)** (`Godavari_Flood_Optical_Cloudy.png` + `Godavari_Flood_SAR_VV.png`) | Cross-Modal All-Weather Flood Mapping | ![SAR Flood](sample_pack/Godavari_Flood_SAR_VV.png) |

---

## Quick Start (Local)

```bash
git clone https://github.com
cd Satquery-AI-Dhvani
python -m venv venv
source venv/Scripts/activate   # On Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

# Test all 4 modes immediately with built-in samples:
./satquery ask --sample kathmandu
./satquery ask --sample hyderabad
./satquery ask --sample change
./satquery ask --sample sar

# Or run on your own satellite images:
./satquery ask --image path/to/scene.png -p "What is observed and where is this place?"

