import os
import datetime
import pandas as pd
import streamlit as st
from src.agent import run_agentic_pipeline
from src.geolocator import add_reference_tile, list_reference_tiles
from src.gee_feed import resolve_target_coords, fetch_live_sentinel_feed
from src.spectral_engine import analyze_full_change

st.set_page_config(page_title="SATQUERY-AI by DHVANI", layout="wide")
st.title("SATQUERY-AI by DHVANI")
st.caption("Live Google Earth Engine Feed, Upload-to-Live Verification & Spectral Morphology")

tab_upload, tab_live, tab_tiles = st.tabs([
    "Upload Image -> Check Live GEE Feed",
    "Direct Live GEE Satellite Search",
    "Custom Reference Tiles"
])

# --- TAB 1: UPLOAD ANY IMAGE -> RESOLVE LOCATION -> FETCH LIVE GEE DATA ---
with tab_upload:
    st.subheader("Upload an Image to Cross-Check Against Live Google Earth Engine")
    st.sidebar.header("Upload Imagery")
    mode = st.sidebar.radio(
        "Upload Mode",
        ["Single Image + Live GEE Check", "Compare Two Uploaded Dates (T1 vs T2)", "Uploaded SAR + Optical Pair"]
    )
    region_hint = st.sidebar.text_input("Region / State Hint (Optional)", placeholder="e.g. Andhra Pradesh, Hyderabad")
    auto_gee = st.sidebar.checkbox("Auto-fetch Live Sentinel-2 & SAR from GEE", value=True)
    gee_radius = st.sidebar.slider("Live GEE Swath Radius (km)", min_value=2, max_value=25, value=6)

    inputs = {}
    os.makedirs("data/uploads", exist_ok=True)

    if mode == "Single Image + Live GEE Check":
        default_q = "Identify this location, fetch the latest live Google Earth Engine pass, and analyze what changed."
        f = st.sidebar.file_uploader("Upload Satellite / Aerial / Landmark Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
        if f:
            p = f"data/uploads/{f.name}"
            open(p, "wb").write(f.read())
            inputs["image"] = p
    elif mode == "Compare Two Uploaded Dates (T1 vs T2)":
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

    prompt = st.text_input("Analysis Query:", value=default_q, key="upload_query")

    if st.button("Analyze & Cross-Check Live Feed", type="primary"):
        if not inputs:
            st.warning("Please upload your image(s) in the left sidebar first.")
        else:
            with st.spinner("1/2 Analyzing uploaded scene & resolving coordinates..."):
                res = run_agentic_pipeline(prompt, inputs, region_hint=region_hint)

            if res["status"] != "success":
                st.error(res["errors"])
            else:
                report = res["observation_report"]
                geo = report["geolocation"]
                metrics = report["metrics"]
                task = res["auditable_trace"]["selected_task"]

                st.subheader("1. Uploaded Scene Remote-Sensing Analysis")
                st.markdown(report["headline"])

                st.divider()
                st.subheader("2. Resolved Place & Coordinates")
                g1, g2 = st.columns([2, 1])
                with g1:
                    st.write(f"**Location:** {geo['identified_place']}")
                    st.write(f"**Confidence:** {geo['confidence']}  |  **Method:** {geo['method']}")
                    st.write(f"**Evidence:** {geo['visual_clues']}")
                with g2:
                    if geo["latitude"] is not None and geo["longitude"] is not None:
                        st.write(f"**Coordinates:** `{geo['latitude']}, {geo['longitude']}`")
                        st.map(pd.DataFrame({"lat": [geo["latitude"]], "lon": [geo["longitude"]]}), zoom=11)

                # --- AUTOMATIC LIVE GOOGLE EARTH ENGINE VERIFICATION ---
                if auto_gee and geo["latitude"] is not None and geo["longitude"] is not None:
                    st.divider()
                    st.subheader("3. Live Google Earth Engine Satellite Verification (Latest Overpass)")
                    try:
                        with st.spinner(f"2/2 Querying Google Earth Engine at ({geo['latitude']}, {geo['longitude']})..."):
                            end_dt = datetime.date.today()
                            start_dt = end_dt - datetime.timedelta(days=60)
                            live_s2 = fetch_live_sentinel_feed(
                                lat=geo["latitude"],
                                lon=geo["longitude"],
                                radius_km=gee_radius,
                                start_date=start_dt.isoformat(),
                                end_date=end_dt.isoformat(),
                                sensor="Sentinel-2 Optical",
                                out_path="data/uploads/gee_matched_s2.png"
                            )
                            orig_img = inputs.get("image") or inputs.get("after") or inputs.get("optical")
                            live_delta = analyze_full_change(
                                orig_img,
                                live_s2["image_path"],
                                out_path="outputs/upload_vs_live_change.png"
                            )

                        st.success(f"**Live Satellite Pass Found:** {live_s2['acquisition_info']}")
                        st.info(
                            f"**Uploaded vs. Live Overpass Delta:** Detected **{live_delta['changed_pct']}%** radiometric/structural difference "
                            f"between your uploaded image and the latest Sentinel-2 pass at `{geo['latitude']}, {geo['longitude']}`."
                        )

                        lc1, lc2, lc3 = st.columns(3)
                        lc1.image(orig_img, caption="Your Uploaded Image", use_container_width=True)
                        lc2.image(live_s2["image_path"], caption=f"Live Google Earth Engine ({live_s2['acquisition_info'].split('|')[0].strip()})", use_container_width=True)
                        lc3.image(live_delta["visual_path"], caption="Uploaded vs. Live Change Overlay", use_container_width=True)
                    except Exception as gee_err:
                        st.warning(f"Live Google Earth Engine check skipped: {gee_err}")

                st.divider()
                if task == "bitemporal_change":
                    st.subheader("Uploaded Bi-Temporal Change Map")
                    c1, c2, c3 = st.columns(3)
                    c1.image(inputs["before"], caption="Before (T1)", use_container_width=True)
                    c2.image(inputs["after"], caption="After (T2)", use_container_width=True)
                    c3.image(report["visual_evidence"], caption="Detected Change Overlay", use_container_width=True)
                    if metrics["change_zones"]:
                        st.table(metrics["change_zones"])
                else:
                    st.subheader("Uploaded Scene Segmentation & Spectral Metrics")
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

# --- TAB 2: DIRECT LIVE GOOGLE EARTH ENGINE SATELLITE SEARCH ---
with tab_live:
    st.subheader("Direct Live Sentinel-1 / Sentinel-2 Satellite Acquisition")
    col_loc, col_sensor = st.columns([2, 1])
    with col_loc:
        target_place = st.text_input(
            "Target Place / Coastline / City",
            value="Visakhapatnam Port, Andhra Pradesh",
            placeholder="e.g. Visakhapatnam Port, Kakinada Bay, Hussain Sagar Hyderabad"
        )
        c_lat, c_lon, c_rad = st.columns(3)
        manual_lat = c_lat.number_input("Or Latitude", value=17.6868, format="%.5f")
        manual_lon = c_lon.number_input("Or Longitude", value=83.2185, format="%.5f")
        radius_km = c_rad.slider("Radius (km)", min_value=2, max_value=30, value=8)
    with col_sensor:
        sensor_choice = st.selectbox("Satellite Sensor", ["Sentinel-2 Optical", "Sentinel-1 SAR"])
        lookback_days = st.slider("Lookback Window (Days)", min_value=10, max_value=180, value=45)
        gee_query = st.text_input("Analysis Query", value="Analyze live land-cover, coastline, and urban infrastructure.")

    if st.button("Fetch Live Satellite Pass & Analyze", type="primary"):
        try:
            with st.spinner("Querying Google Earth Engine catalog and pulling latest overpass..."):
                coords = resolve_target_coords(place_query=target_place, lat=manual_lat, lon=manual_lon)
                end_dt = datetime.date.today()
                start_dt = end_dt - datetime.timedelta(days=lookback_days)
                feed = fetch_live_sentinel_feed(
                    lat=coords["lat"],
                    lon=coords["lon"],
                    radius_km=radius_km,
                    start_date=start_dt.isoformat(),
                    end_date=end_dt.isoformat(),
                    sensor=sensor_choice,
                    out_path="data/uploads/gee_live_scene.png"
                )
                res = run_agentic_pipeline(gee_query, {"image": feed["image_path"]}, region_hint=coords["place"])

            if res["status"] == "success":
                report = res["observation_report"]
                metrics = report["metrics"]

                st.success(f"**Live Feed Active:** {feed['acquisition_info']}")
                st.markdown(report["headline"])

                st.divider()
                g1, g2 = st.columns([2, 1])
                with g1:
                    st.subheader("Verified Geolocation (Google Earth Engine CRS)")
                    st.write(f"**Location:** {coords['place']}")
                    st.write(f"**Coordinates:** `{coords['lat']}, {coords['lon']}`  |  **Swath Radius:** `{radius_km} km`")
                    st.write(f"**Telemetry:** {feed['acquisition_info']}")
                with g2:
                    st.map(pd.DataFrame({"lat": [coords["lat"]], "lon": [coords["lon"]]}), zoom=11)

                st.divider()
                c1, c2 = st.columns(2)
                c1.image(feed["image_path"], caption=f"Live {sensor_choice} Pass", use_container_width=True)
                c2.image(report["visual_evidence"], caption="Full-Frame Spectral & Structural Segmentation", use_container_width=True)

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("**Land-Cover Composition (100% of Pixels)**")
                    st.table([{"Class": k, "Share": v} for k, v in metrics["landcover"].items()])
                with col_r:
                    if "spectral_indices" in metrics:
                        st.markdown("**Spectral & Structural Morphology Metrics**")
                        st.table([{"Metric": k, "Value": v} for k, v in metrics["spectral_indices"].items()])
        except Exception as e:
            st.error(f"Google Earth Engine Feed Error: {e}")

# --- TAB 3: CUSTOM REFERENCE TILES ---
with tab_tiles:
    st.subheader("Index a Custom Reference Satellite Tile")
    st.write("Save known satellite/aerial tiles with coordinates so future uploads match via CLIP + ORB keypoint homography and auto-query live GEE.")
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
