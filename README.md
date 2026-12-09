# SATQUERY-AI by DHVANI

**Plain-English Satellite Scene Understanding, Change Detection & Visual Place Finder**

SATQUERY-AI analyzes satellite and aerial imagery to describe landmarks in clear everyday English, highlight changes between two dates, and identify places worldwide using embedded map metadata, OCR label extraction, local Vision-Language narration (`Qwen2.5-VL`), and an offline worldwide gazetteer database.

## Quick Start (Local)

```bash
git clone https://github.com<YOUR_USERNAME>/satquery-ai-dhvani.git
cd satquery-ai-dhvani
python -m venv venv
source venv/Scripts/activate   # On Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
./satquery ask --image path/to/scene.png -p "What is observed and where is this place?"
./satquery ask --before t1.png --after t2.png -p "What changed between these two dates?"

