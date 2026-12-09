import os
import pandas as pd
import streamlit as st
from src.agent import run_agentic_pipeline
from src.geolocator import add_reference_tile, list_reference_tiles

st.set_page_config(page_title="SATQUERY-AI by DHVANI", layout="wide")
st.title("SATQUERY-AI by DHVANI")
st.caption("Full-Scene Remote Sensing Observation, Spectral Morphology & Visual Geolocalization")

tab_analyze, tab_tiles = st.tabs(["Analyze & Geolocate", "Custom Reference Tiles"])

with tab_analyze:
    st.sidebar.header("Upload Imagery")
    mode = st.sidebar.radio(
        "Analysis Mode",
        ["Observe Image & Find Place", "Compare Two Dates (What Changed)", "Cross-Modal SAR + Optical"]
    )
    region_hint = st.sidebar.text_input("Region / State Hint (Optional)", placeholder="Leave blank for global search")

    inputs = {}
    os.makedirs("data/uploads", exist_ok=True)

    if mode == "Observe Image & Find Place":
        default_q = "Perform a detailed remote-sensing analysis of this entire image and identify its location."
        f = st.sidebar.file_uploader("Upload Satellite / Aerial / Landmark Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f:
            p = f"data/uploads/{f.name}"
            open(p, "wb").write(f.read())
            inputs["image"] = p
    elif mode == "Compare Two Dates (What Changed)":
        default_q = "Quantify and map everything that changed between these two dates."
        f1 = st.sidebar.file_uploader("Before Image (T1)", type=["tif", "tiff", "png", "jpg", "jpeg"])
        f2 = st.sidebar.file_uploader("After Image (T2)", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f1 and f2:
            inputs["before"], inputs["after"] = f"data/uploads/{f1.name}", f"data/uploads/{f2.name}"
            open(inputs["before"], "wb").write(f1.read())
            open(inputs["after"], "wb").write(f2.read())
    else:
        default_q = "Analyze the full scene across Optical and SAR imagery."
        f1 = st.sidebar.file_uploader("Optical Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        f2 = st.sidebar.file_uploader("Co-Registered SAR Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f1 and f2:
            inputs["optical"], inputs["sar"] = f"data/uploads/{f1.name}", f"data/uploads/{f2.name}"
            open(inputs["optical"], "wb").write(f1.read())
            open(inputs["sar"], "wb").write(f2.read())

    prompt = st.text_input("Analysis Query:", value=default_q)

    if st.button("Analyze Image", type="primary"):
        if not inputs:
            st.warning("Please upload your image(s) in the left sidebar first.")
        else:
            with st.spinner("Running full-scene spectral segmentation and coordinate regression..."):
                res = run_agentic_pipeline(prompt, inputs, region_hint=region_hint)

            if res["status"] != "success":
                st.error(res["errors"])
            else:
                report = res["observation_report"]
                geo = report["geolocation"]
                metrics = report["metrics"]
                task = res["auditable_trace"]["selected_task"]

                st.subheader("Detailed Remote-Sensing Analysis")
                st.markdown(report["headline"])

                st.divider()
                st.subheader("Identified Place & Coordinates")
                g1, g2 = st.columns([2, 1])
                with g1:
                    st.write(f"**Location:** {geo['identified_place']}")
                    st.write(f"**Confidence:** {geo['confidence']}  |  **Method:** {geo['method']}")
                    st.write(f"**Geolocalization Evidence:** {geo['visual_clues']}")
                with g2:
                    if geo["latitude"] is not None and geo["longitude"] is not None:
                        st.write(f"**Coordinates:** `{geo['latitude']}, {geo['longitude']}`")
                        st.map(pd.DataFrame({"lat": [geo["latitude"]], "lon": [geo["longitude"]]}), zoom=10)

                st.divider()
                if task == "bitemporal_change":
                    st.subheader("Bi-Temporal Change Map")
                    c1, c2, c3 = st.columns(3)
                    c1.image(inputs["before"], caption="Before (T1)", use_container_width=True)
                    c2.image(inputs["after"], caption="After (T2)", use_container_width=True)
                    c3.image(report["visual_evidence"], caption="Detected Change Overlay", use_container_width=True)
                    if metrics["change_zones"]:
                        st.table(metrics["change_zones"])
                else:
                    st.subheader("Visual Segmentation & Feature Grounding")
                    c1, c2 = st.columns(2)
                    orig_img = inputs.get("image") or inputs.get("optical")
                    c1.image(orig_img, caption="Original Input Scene", use_container_width=True)
                    c2.image(report["visual_evidence"], caption="Land-Cover & Structural Feature Overlay", use_container_width=True)

                    col_l, col_r = st.columns(2)
                    with col_l:
                        st.markdown("**Land-Cover Composition (100% of Pixels)**")
                        st.table([{"Class": k, "Share": v} for k, v in metrics["landcover"].items()])
                    with col_r:
                        if "spectral_indices" in metrics:
                            st.markdown("**Spectral & Structural Morphology Metrics**")
                            st.table([{"Metric": k, "Value": v} for k, v in metrics["spectral_indices"].items()])

                    if "quadrants" in metrics:
                        st.markdown("**9-Sector Spatial Grid Breakdown**")
                        st.table(metrics["quadrants"])

                    if metrics["detections"]:
                        st.markdown("**Segmented Feature Zones & Shape Compactness**")
                        st.table(metrics["detections"])

with tab_tiles:
    st.subheader("Index a Custom Reference Satellite Tile")
    st.write("Save known satellite/aerial tiles with coordinates so future queries match via CLIP + ORB keypoint homography.")
    tile_file = st.file_uploader("Reference Satellite Image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ref_tile")
    place_name = st.text_input("Place / Landmark Name", placeholder="e.g. Visakhapatnam Port, Andhra Pradesh")
    c_lat, c_lon = st.columns(2)
    lat_val = c_lat.number_input("Latitude", value=17.6868, format="%.6f")
    lon_val = c_lon.number_input("Longitude", value=83.2185, format="%.6f")
    notes_val = st.text_input("Notes (Optional)", placeholder="e.g. Breakwater harbor and coastal bay")

    if st.button("Save & Index Reference Tile"):
        if tile_file and place_name:
            os.makedirs("data/uploads", exist_ok=True)
            tmp_p = f"data/uploads/ref_{tile_file.name}"
            open(tmp_p, "wb").write(tile_file.read())
            entry = add_reference_tile(tmp_p, place_name, lat_val, lon_val, notes_val)
            st.success(f"Indexed `{entry['tile_id']}` for **{place_name}** ({lat_val}, {lon_val}).")
        else:
            st.warning("Upload an image and enter a place name first.")

    existing = list_reference_tiles()
    if existing:
        st.markdown("**Indexed Reference Tiles**")
        st.table([{"ID": r["tile_id"], "Place": r["place_name"], "Lat": r["lat"], "Lon": r["lon"]} for r in existing])
