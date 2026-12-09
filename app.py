import os
import pandas as pd
import streamlit as st
from src.agent import run_agentic_pipeline
from src.geolocator import get_clip
from src.place_index import build_reference_index, REF_DIR
from src.world_db import init_world_database

st.set_page_config(page_title="SATQUERY-AI by DHVANI", layout="wide")
init_world_database()

st.title("SATQUERY-AI by DHVANI")
st.caption("Explore satellite scenes, spot changes, and identify places.")

SAMPLES = {
    "Kathmandu Valley, Nepal (Scene & Place Finder)": {
        "mode": "Observe Image & Find Place",
        "prompt": "Describe every landmark in this image and identify where this place is located.",
        "inputs": {"image": "sample_pack/Kathmandu_Valley_Nepal.png"}
    },
    "Hussain Sagar, Hyderabad (Urban & Water Scene)": {
        "mode": "Observe Image & Find Place",
        "prompt": "What is observed across this urban lake and road network?",
        "inputs": {"image": "sample_pack/Hussain_Sagar_Hyderabad.png"}
    },
    "Urban Expansion 2021 vs 2026 (Change Detection)": {
        "mode": "Compare Two Dates (What Changed)",
        "prompt": "What changed between the 2021 and 2026 satellite images?",
        "inputs": {
            "before": "sample_pack/Urban_Change_Before_2021.png",
            "after": "sample_pack/Urban_Change_After_2026.png"
        }
    },
    "Godavari Flood Under Clouds (Optical + SAR Pair)": {
        "mode": "Cross-Modal SAR + Optical",
        "prompt": "Detect flooded zones beneath cloud cover using Optical and SAR imagery.",
        "inputs": {
            "optical": "sample_pack/Godavari_Flood_Optical_Cloudy.png",
            "sar": "sample_pack/Godavari_Flood_SAR_VV.png"
        }
    }
}

st.sidebar.header("1. Choose Input Source")
input_source = st.sidebar.radio("Source", ["Try 1-Click Sample Gallery", "Upload Your Own Image"])

inputs = {}
default_q = "Describe every landmark in this image in detail and identify where this place is located."
os.makedirs("data/uploads", exist_ok=True)
os.makedirs(REF_DIR, exist_ok=True)

if input_source == "Try 1-Click Sample Gallery":
    chosen_sample = st.sidebar.selectbox("Select Sample Scene", list(SAMPLES.keys()))
    sample_cfg = SAMPLES[chosen_sample]
    inputs = sample_cfg["inputs"]
    default_q = sample_cfg["prompt"]

    if "image" in inputs and os.path.exists(inputs["image"]):
        st.sidebar.image(inputs["image"], caption="Selected Sample Preview", use_container_width=True)
    elif "optical" in inputs and os.path.exists(inputs["optical"]):
        st.sidebar.image([inputs["optical"], inputs["sar"]], caption=["Optical (Cloudy)", "SAR (All-Weather)"], width=130)
    elif "before" in inputs and os.path.exists(inputs["before"]):
        st.sidebar.image([inputs["before"], inputs["after"]], caption=["Before (2021)", "After (2026)"], width=130)
else:
    mode = st.sidebar.radio(
        "Analysis Mode",
        ["Observe Image & Find Place", "Compare Two Dates (What Changed)", "Cross-Modal SAR + Optical"]
    )
    if mode == "Observe Image & Find Place":
        f = st.sidebar.file_uploader("Upload Satellite / Aerial / Landmark Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f:
            p = f"data/uploads/{f.name}"
            open(p, "wb").write(f.read())
            inputs["image"] = p
    elif mode == "Compare Two Dates (What Changed)":
        default_q = "What changed between these two dates?"
        f1 = st.sidebar.file_uploader("Earlier Image (Before)", type=["tif", "tiff", "png", "jpg", "jpeg"])
        f2 = st.sidebar.file_uploader("Newer Image (After)", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f1 and f2:
            inputs["before"], inputs["after"] = f"data/uploads/{f1.name}", f"data/uploads/{f2.name}"
            open(inputs["before"], "wb").write(f1.read())
            open(inputs["after"], "wb").write(f2.read())
    else:
        default_q = "What is observed across Optical and SAR imagery?"
        f1 = st.sidebar.file_uploader("Optical Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        f2 = st.sidebar.file_uploader("Co-Registered SAR Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f1 and f2:
            inputs["optical"], inputs["sar"] = f"data/uploads/{f1.name}", f"data/uploads/{f2.name}"
            open(inputs["optical"], "wb").write(f1.read())
            open(inputs["sar"], "wb").write(f2.read())

# Downloadable Sample Pack Zip in Sidebar
zip_file = "sample_pack/SatQuery_Sample_Pack.zip"
if os.path.exists(zip_file):
    with open(zip_file, "rb") as zf:
        st.sidebar.download_button(
            label="Download Sample Image Pack (.zip)",
            data=zf.read(),
            file_name="SatQuery_Sample_Pack.zip",
            mime="application/zip"
        )

st.sidebar.header("2. Custom Reference Tiles")
with st.sidebar.expander("Add Custom Reference Image to Index"):
    ref_file = st.file_uploader("Upload Labeled Reference Image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ref_up")
    ref_label = st.text_input("Place Name (e.g., Kathmandu, Nepal)", value="")
    if st.button("Save & Index Reference Tile") and ref_file and ref_label.strip():
        safe_name = ref_label.strip().replace(",", "").replace(" ", "_") + os.path.splitext(ref_file.name)[1]
        save_path = os.path.join(REF_DIR, safe_name)
        open(save_path, "wb").write(ref_file.read())
        m, proc = get_clip()
        total_indexed = build_reference_index(m, proc)
        st.success(f"Indexed '{ref_label}' ({total_indexed} total tiles in database).")

prompt = st.text_input("Ask a question about the scene:", value=default_q)

if st.button("Analyze Image", type="primary"):
    if not inputs:
        st.warning("Please select a sample or upload your image(s) in the left sidebar first.")
    else:
        with st.spinner("Getting info from the image..."):
            res = run_agentic_pipeline(prompt, inputs)

        if res["status"] != "success":
            st.error(res["errors"])
        else:
            report = res["observation_report"]
            geo = report["geolocation"]
            metrics = report["metrics"]
            task = res["auditable_trace"]["selected_task"]

            st.divider()
            st.subheader("Landmark & Scene Description")
            st.info(report["headline"])

            st.subheader("Identified Place & Worldwide Database Intelligence")
            g1, g2 = st.columns([2, 1])
            with g1:
                st.write(f"**Primary Location:** {geo['identified_place']}")
                st.write(f"**Confidence Tier:** {geo['confidence']}  |  **Engine:** {geo['method']}")
                st.write(f"**Visual Evidence Signals:** {geo['visual_clues']}")

                if geo.get("ranked_leads"):
                    st.markdown("**Ranked Geographic Candidate Leads (Worldwide Gazetteer)**")
                    st.table(geo["ranked_leads"])

                if geo.get("nearby_cities"):
                    st.markdown("**Nearest Populated Settlements (Offline Spatial Lookup):**")
                    st.write(" • ".join(geo["nearby_cities"]))

            with g2:
                if geo["latitude"] is not None and geo["longitude"] is not None:
                    st.write(f"**Coordinates:** `{geo['latitude']}, {geo['longitude']}`")
                    st.map(pd.DataFrame({"lat": [geo["latitude"]], "lon": [geo["longitude"]]}), zoom=10)

            st.divider()

            if task == "bitemporal_change":
                st.subheader("Visual Comparison (Before vs. After)")
                c1, c2, c3 = st.columns(3)
                c1.image(inputs["before"], caption="Earlier Image (Before)", use_container_width=True)
                c2.image(inputs["after"], caption="Newer Image (After)", use_container_width=True)
                c3.image(report["visual_evidence"], caption="Highlighted Changes", use_container_width=True)
            else:
                st.subheader("Visual Scene Breakdown")
                c1, c2 = st.columns(2)
                orig_img = inputs.get("image") or inputs.get("optical")
                c1.image(orig_img, caption="Uploaded Image", use_container_width=True)
                c2.image(report["visual_evidence"], caption="Full-Frame Terrain & Feature Overlay", use_container_width=True)

            with st.expander("Detailed Measurements & Pixel Percentages (Optional)"):
                if task == "bitemporal_change":
                    st.write(f"**Total Surface Area Changed:** {metrics.get('changed_pct')}%")
                    if metrics.get("change_zones"):
                        st.table(metrics["change_zones"])
                else:
                    st.table([{"Land-Cover Type": k, "Scene Share": v} for k, v in metrics["landcover"].items()])
                    if metrics.get("detections"):
                        st.table(metrics["detections"])

            with st.expander("System Audit Trace"):
                st.json(res["auditable_trace"])
