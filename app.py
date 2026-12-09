import os
import pandas as pd
import streamlit as st
from src.agent import run_agentic_pipeline
from src.world_db import init_world_database

st.set_page_config(page_title="SATQUERY-AI by DHVANI", layout="wide")
init_world_database()

st.title("SATQUERY-AI by DHVANI")
st.caption("Explore satellite scenes, spot changes, and identify places.")

st.sidebar.header("Upload Imagery")
mode = st.sidebar.radio(
    "Analysis Mode",
    ["Observe Image & Find Place", "Compare Two Dates (What Changed)", "Cross-Modal SAR + Optical"]
)

inputs = {}
os.makedirs("data/uploads", exist_ok=True)

if mode == "Observe Image & Find Place":
    default_q = "Describe every landmark in this image in detail and identify where this place is located."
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

prompt = st.text_input("Ask a question about the scene:", value=default_q)

if st.button("Analyze Image", type="primary"):
    if not inputs:
        st.warning("Please upload your image(s) in the left sidebar first.")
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

            st.subheader("Identified Place & Location")
            g1, g2 = st.columns([2, 1])
            with g1:
                st.write(f"**Location:** {geo['identified_place']}")
                st.write(f"**Confidence:** {geo['confidence']}  |  **Method:** {geo['method']}")
                st.write(f"**Visual Clues:** {geo['visual_clues']}")

                if geo.get("ranked_leads"):
                    st.markdown("**Ranked Candidate Locations**")
                    st.table(geo["ranked_leads"])

                if geo.get("nearby_cities"):
                    st.markdown("**Nearest Cities:** " + " • ".join(geo["nearby_cities"]))

            with g2:
                if geo["latitude"] is not None and geo["longitude"] is not None:
                    st.write(f"**Coordinates:** `{geo['latitude']}, {geo['longitude']}`")
                    st.map(pd.DataFrame({"lat": [geo["latitude"]], "lon": [geo["longitude"]]}), zoom=10)

            st.divider()

            if task == "bitemporal_change":
                st.subheader("Visual Comparison (Before vs. After)")
                c1, c2, c3 = st.columns(3)
                c1.image(inputs["before"], caption="Before", use_container_width=True)
                c2.image(inputs["after"], caption="After", use_container_width=True)
                c3.image(report["visual_evidence"], caption="Detected Changes", use_container_width=True)
            else:
                st.subheader("Visual Scene Breakdown")
                c1, c2 = st.columns(2)
                orig_img = inputs.get("image") or inputs.get("optical")
                c1.image(orig_img, caption="Uploaded Image", use_container_width=True)
                c2.image(report["visual_evidence"], caption="Terrain & Feature Map", use_container_width=True)

            with st.expander("Detailed Measurements (Optional)"):
                if task == "bitemporal_change":
                    st.write(f"**Total Surface Area Changed:** {metrics.get('changed_pct')}%")
                    if metrics.get("change_zones"):
                        st.table(metrics["change_zones"])
                else:
                    st.table([{"Land-Cover Type": k, "Scene Share": v} for k, v in metrics["landcover"].items()])
                    if metrics.get("detections"):
                        st.table(metrics["detections"])
