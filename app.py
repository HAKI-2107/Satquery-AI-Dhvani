import os
import datetime
import pandas as pd
import streamlit as st
from src.agent import run_agentic_pipeline
from src.geolocator import add_reference_tile, list_reference_tiles
from src.gee_feed import resolve_target_coords, fetch_live_sentinel_feed, fetch_gee_agronomy_layers
from src.landsat_engine import fetch_landsat_c2_analysis, fetch_12month_timeseries, detect_climate_anomalies, fetch_12month_timeseries
from src.sar_engine import fetch_sentinel1_sar_analysis, detect_sar_flood_change
from src.spectral_engine import analyze_full_change
from src.agronomy_engine import analyze_plantation_and_disease

st.set_page_config(page_title="SATQUERY-AI by DHVANI", layout="wide")
st.title("SATQUERY-AI by DHVANI")
st.caption("Live Google Earth Engine Feed • Plantation & Plant Disease Diagnostics • Visual Geolocalization")

tab_upload, tab_agro, tab_live, tab_tiles = st.tabs([
    "Upload Image -> Check Live GEE Feed",
    "Plantation & Plant Disease Lab",
    "Direct Live GEE Satellite Search",
    "Custom Reference Tiles"
])

# --- TAB 1: UPLOAD ANY IMAGE -> RESOLVE LOCATION -> LIVE GEE + PLANTATION CHECK ---
with tab_upload:
    st.subheader("Upload an Image to Cross-Check Against Live Google Earth Engine")
    st.sidebar.header("Upload Imagery")
    mode = st.sidebar.radio(
        "Upload Mode",
        ["Single Image + Live GEE Check", "Compare Two Uploaded Dates (T1 vs T2)", "Uploaded SAR + Optical Pair"]
    )
    region_hint = st.sidebar.text_input("Region / State Hint (Optional)", placeholder="e.g. Andhra Pradesh, Yanam, Hyderabad")
    auto_gee = st.sidebar.checkbox("Auto-fetch Live Sentinel-2 & Plantation Layers from GEE", value=True)
    gee_radius = st.sidebar.slider("Live GEE Swath Radius (km)", min_value=2, max_value=25, value=6)

    inputs = {}
    os.makedirs("data/uploads", exist_ok=True)

    if mode == "Single Image + Live GEE Check":
        default_q = "Identify this location, inspect plantation health, and cross-check live Google Earth Engine."
        f = st.sidebar.file_uploader("Upload Satellite / Aerial / Crop Image", type=["tif", "tiff", "png", "jpg", "jpeg"])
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
            with st.spinner("Running full-scene spectral segmentation, plantation health check, and geolocalization..."):
                res = run_agentic_pipeline(prompt, inputs, region_hint=region_hint)

            if res["status"] != "success":
                st.error(res["errors"])
            else:
                report = res["observation_report"]
                geo = report["geolocation"]
                metrics = report["metrics"]
                task = res["auditable_trace"]["selected_task"]
                orig_img = inputs.get("image") or inputs.get("after") or inputs.get("optical")

                st.subheader("1. Uploaded Scene Remote-Sensing Analysis")
                st.markdown(report["headline"])

                # Automatic Plantation & Crop Stress Check on Uploaded Image
                agro_res = analyze_plantation_and_disease(orig_img, out_path="outputs/upload_agronomy.png")
                st.info(f"**Plantation & Vegetation Health Check (Score: {agro_res['health_score']}/100):** {agro_res['diagnosis']}")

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

                # Live Google Earth Engine Verification + Multispectral NDVI/NDMI
                if auto_gee and geo["latitude"] is not None and geo["longitude"] is not None:
                    st.divider()
                    st.subheader("3. Live Google Earth Engine Satellite & Plantation Verification")
                    try:
                        with st.spinner(f"Querying Google Earth Engine at ({geo['latitude']}, {geo['longitude']})..."):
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
                            live_delta = analyze_full_change(
                                orig_img,
                                live_s2["image_path"],
                                out_path="outputs/upload_vs_live_change.png"
                            )
                            agro_gee = fetch_gee_agronomy_layers(
                                lat=geo["latitude"],
                                lon=geo["longitude"],
                                radius_km=gee_radius
                            )

                        st.success(
                            f"**Live Pass:** {live_s2['acquisition_info']}  |  "
                            f"**True Sentinel-2 Mean NDVI:** `{agro_gee['mean_ndvi']}`  |  **Mean Moisture (NDMI):** `{agro_gee['mean_ndmi']}`"
                        )

                        lc1, lc2, lc3 = st.columns(3)
                        lc1.image(orig_img, caption="Your Uploaded Image", use_container_width=True)
                        lc2.image(live_s2["image_path"], caption="Live GEE Sentinel-2 RGB", use_container_width=True)
                        lc3.image(live_delta["visual_path"], caption=f"Uploaded vs. Live Delta ({live_delta['changed_pct']}%)", use_container_width=True)

                        ag1, ag2, ag3 = st.columns(3)
                        ag1.image(agro_res["visual_path"], caption="Uploaded Canopy & Stress Mask", use_container_width=True)
                        ag2.image(agro_gee["ndvi_path"], caption=f"Live GEE Plantation NDVI (Mean: {agro_gee['mean_ndvi']})", use_container_width=True)
                        ag3.image(agro_gee["stress_path"], caption=f"Live GEE Moisture/Stress NDMI (Mean: {agro_gee['mean_ndmi']})", use_container_width=True)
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

# --- TAB 2: DEDICATED PLANTATION & PLANT DISEASE LAB ---
with tab_agro:
    st.subheader("Plantation Canopy, Chlorosis & Plant Disease Diagnostics")
    st.write("Upload a satellite/drone plantation scene or a close-up leaf/crop photo to detect canopy vigor, chlorosis (yellowing), and necrotic blight/disease zones.")

    agro_file = st.file_uploader("Upload Plantation / Field / Leaf Image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="agro_up")
    if st.button("Run Plantation & Disease Diagnostic", type="primary"):
        if not agro_file:
            st.warning("Upload an image above first.")
        else:
            os.makedirs("data/uploads", exist_ok=True)
            ap = f"data/uploads/agro_{agro_file.name}"
            open(ap, "wb").write(agro_file.read())
            diag = analyze_plantation_and_disease(ap, out_path="outputs/lab_agronomy.png")

            st.subheader(f"Canopy Health Score: {diag['health_score']} / 100")
            if "ALERT" in diag["diagnosis"]:
                st.error(diag["diagnosis"])
            elif "MODERATE" in diag["diagnosis"]:
                st.warning(diag["diagnosis"])
            else:
                st.success(diag["diagnosis"])

            ac1, ac2 = st.columns(2)
            ac1.image(ap, caption="Original Plantation / Leaf Image", use_container_width=True)
            ac2.image(diag["visual_path"], caption="Diagnostic Overlay (Green=Healthy, Yellow=Chlorosis, Magenta=Disease/Blight)", use_container_width=True)

            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Foliage Health & Stress Breakdown**")
                st.table([{"Condition": k, "Share": v} for k, v in diag["breakdown"].items()])
            with t2:
                st.markdown("**Agronomic Spectral Indices**")
                st.table([{"Index": k, "Value": v} for k, v in diag["indices"].items()])

            if diag["zones"]:
                st.markdown("**Localized Healthy & Diseased Canopy Zones**")
                st.table(diag["zones"])

# --- TAB 3: DIRECT LIVE GOOGLE EARTH ENGINE SATELLITE SEARCH ---
with tab_live:
    st.subheader("Direct Live Sentinel-1 / Sentinel-2 + Plantation & Stress Acquisition")
    col_loc, col_sensor = st.columns([2, 1])
    with col_loc:
        target_place = st.text_input(
            "Target Place / Plantation / City",
            value="Yanam, Andhra Pradesh",
            placeholder="e.g. Yanam, Visakhapatnam Port, Konaseema Coconut Plantations"
        )
        c_lat, c_lon, c_rad = st.columns(3)
        manual_lat = c_lat.number_input("Or Latitude", value=16.7331, format="%.5f")
        manual_lon = c_lon.number_input("Or Longitude", value=82.2176, format="%.5f")
        radius_km = c_rad.slider("Radius (km)", min_value=2, max_value=30, value=6)
    with col_sensor:
        sensor_choice = st.selectbox("Satellite Sensor", ["Sentinel-2 Optical", "Sentinel-1 SAR", "Landsat 8/9 Collection 2 (Thermal + SR)"])
        lookback_days = st.slider("Lookback Window (Days)", min_value=10, max_value=180, value=45)
        gee_query = st.text_input("Analysis Query", value="Analyze live land-cover, plantation vigor, and water boundaries.")

    if st.button("Fetch Live Satellite Pass & Plantation Layers", type="primary"):
        try:
            with st.spinner("Querying Google Earth Engine catalog and computing multispectral NDVI/NDMI layers..."):
                coords = resolve_target_coords(place_query=target_place, lat=manual_lat, lon=manual_lon)
                end_dt = datetime.date.today()
                start_dt = end_dt - datetime.timedelta(days=lookback_days)
                if sensor_choice.startswith("Landsat"):
                    ls = fetch_landsat_c2_analysis(
                        lat=coords["lat"],
                        lon=coords["lon"],
                        radius_km=radius_km,
                        lookback_days=lookback_days,
                        out_rgb_path="data/uploads/gee_live_scene.png"
                    )
                    feed = {
                        "image_path": ls["rgb_path"],
                        "latitude": coords["lat"],
                        "longitude": coords["lon"],
                        "acquisition_info": f"Landsat 8/9 C2 T1_L2 (QA_PIXEL Cloud-Masked) | Scenes: {ls['scene_count']} | Mean Surface Temp: {ls['mean_lst_c']} °C | NDVI: {ls['mean_ndvi']} | NDBI: {ls['mean_ndbi']}"
                    }
                    st.image(ls["lst_path"], caption=f"Landsat 8/9 Land Surface Temperature Map (Mean: {ls['mean_lst_c']} °C)", width=550)
                elif sensor_choice == "Sentinel-1 SAR":
                    sar = fetch_sentinel1_sar_analysis(
                        lat=coords["lat"],
                        lon=coords["lon"],
                        radius_km=radius_km,
                        lookback_days=lookback_days,
                        filter_type="Refined Lee",
                        water_threshold_db=-16.0,
                        out_sar_path="data/uploads/gee_live_scene.png"
                    )
                    feed = {
                        "image_path": sar["sar_path"],
                        "latitude": coords["lat"],
                        "longitude": coords["lon"],
                        "acquisition_info": f"Sentinel-1 IW GRD ({sar['orbit_pass']} | {sar['filter_used']} Filter) | Acquired: {sar['acquisition_date']} | Mean VV: {sar['mean_vv_db']} dB | Mean VH: {sar['mean_vh_db']} dB | SAR Water Extent: {sar['sar_water_pct']}%"
                    }
                    st.image(sar["water_path"], caption=f"Sentinel-1 VV < -16 dB Water & Flood Mask ({sar['sar_water_pct']}% Water)", width=550)
                else:
                    feed = fetch_live_sentinel_feed(
                        lat=coords["lat"],
                        lon=coords["lon"],
                        radius_km=radius_km,
                        start_date=start_dt.isoformat(),
                        end_date=end_dt.isoformat(),
                        sensor=sensor_choice,
                        out_path="data/uploads/gee_live_scene.png"
                    )
                agro_gee = fetch_gee_agronomy_layers(
                    lat=coords["lat"],
                    lon=coords["lon"],
                    radius_km=radius_km,
                    lookback_days=lookback_days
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
                    st.write(f"**Multispectral Plantation NDVI:** `{agro_gee['mean_ndvi']}`  |  **Canopy Moisture NDMI:** `{agro_gee['mean_ndmi']}`")
                with g2:
                    st.map(pd.DataFrame({"lat": [coords["lat"]], "lon": [coords["lon"]]}), zoom=11)

                st.divider()
                c1, c2 = st.columns(2)
                c1.image(feed["image_path"], caption=f"Live {sensor_choice} Pass", use_container_width=True)
                c2.image(report["visual_evidence"], caption="Full-Frame Land-Cover Segmentation", use_container_width=True)

                p1, p2 = st.columns(2)
                p1.image(agro_gee["ndvi_path"], caption=f"Live Sentinel-2 Plantation NDVI (Mean: {agro_gee['mean_ndvi']})", use_container_width=True)
                p2.image(agro_gee["stress_path"], caption=f"Live Sentinel-2 Crop Moisture / Disease Stress NDMI (Mean: {agro_gee['mean_ndmi']})", use_container_width=True)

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

    st.divider()
    st.subheader("12-Month Seasonal Time-Series (Sentinel-2 NDVI & Landsat Land Surface Temperature)")
    if st.button("Plot 12-Month NDVI & Surface Temperature Trend"):
        try:
            with st.spinner("Aggregating 12 monthly Sentinel-2 & Landsat 8/9 composites from Google Earth Engine..."):
                ts_coords = resolve_target_coords(place_query=target_place, lat=manual_lat, lon=manual_lon)
                ts_rows = fetch_12month_timeseries(
                    lat=ts_coords["lat"],
                    lon=ts_coords["lon"],
                    radius_km=min(radius_km, 10)
                )
            df_ts = pd.DataFrame(ts_rows).set_index("Month")
            st.success(f"**12-Month Climate & Vegetation Trend for {ts_coords['place']} (`{ts_coords['lat']}, {ts_coords['lon']}`)**")

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Monthly Vegetation Vigor (Sentinel-2 Mean NDVI)**")
                st.line_chart(df_ts[["Sentinel-2 NDVI"]], color="#1a9850")
            with ch2:
                st.markdown("**Monthly Thermal Profile (Landsat 8/9 Mean LST °C)**")
                st.line_chart(df_ts[["Land Surface Temp (°C)"]], color="#d73027")

            st.table(ts_rows)
        except Exception as te:
            st.error(f"Time-Series Aggregation Error: {te}")

    st.divider()
    st.subheader("12-Month Seasonal Time-Series (Sentinel-2 NDVI & Landsat Land Surface Temperature)")
    if st.button("Plot 12-Month NDVI & Surface Temperature Trend"):
        try:
            with st.spinner("Aggregating 12 monthly Sentinel-2 & Landsat 8/9 composites from Google Earth Engine..."):
                ts_coords = resolve_target_coords(place_query=target_place, lat=manual_lat, lon=manual_lon)
                ts_rows = fetch_12month_timeseries(
                    lat=ts_coords["lat"],
                    lon=ts_coords["lon"],
                    radius_km=min(radius_km, 10)
                )
            df_ts = pd.DataFrame(ts_rows).set_index("Month")
            st.success(f"**12-Month Climate & Vegetation Trend for {ts_coords['place']} (`{ts_coords['lat']}, {ts_coords['lon']}`)**")

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Monthly Vegetation Vigor (Sentinel-2 Mean NDVI)**")
                st.line_chart(df_ts[["Sentinel-2 NDVI"]], color="#1a9850")
            with ch2:
                st.markdown("**Monthly Thermal Profile (Landsat 8/9 Mean LST °C)**")
                st.line_chart(df_ts[["Land Surface Temp (°C)"]], color="#d73027")

            st.table(ts_rows)
        except Exception as te:
            st.error(f"Time-Series Aggregation Error: {te}")

    st.divider()
    st.subheader("5-Year Historical Climate Anomaly Detector (Drought & Heatwave Tracking)")
    if st.button("Detect Drought & Heatwave Anomalies vs. 5-Year Baseline"):
        try:
            with st.spinner("Comparing trailing 12 months against 5-year monthly Sentinel-2 & Landsat baseline..."):
                an_coords = resolve_target_coords(place_query=target_place, lat=manual_lat, lon=manual_lon)
                anom_res = detect_climate_anomalies(
                    lat=an_coords["lat"],
                    lon=an_coords["lon"],
                    radius_km=min(radius_km, 8),
                    baseline_years=5
                )

            d_cnt = anom_res["drought_months"]
            h_cnt = anom_res["heatwave_months"]
            summary_msg = (
                f"**5-Year Anomaly Summary ({an_coords['place']}):** "
                f"**{d_cnt}** month(s) with Drought Vegetation Stress (`ΔNDVI ≤ -0.08`)  |  "
                f"**{h_cnt}** month(s) with Heatwave Thermal Anomaly (`ΔLST ≥ +2.5 °C`)"
            )
            if d_cnt > 0 or h_cnt > 0:
                st.warning(summary_msg)
            else:
                st.success(summary_msg)

            df_anom = pd.DataFrame(anom_res["records"]).set_index("Month")
            ac1, ac2 = st.columns(2)
            with ac1:
                st.markdown("**Vegetation Anomaly (ΔNDVI vs. 5-Year Monthly Mean)**")
                st.bar_chart(df_anom[["NDVI Anomaly"]], color="#1a9850")
            with ac2:
                st.markdown("**Thermal Anomaly (ΔLST °C vs. 5-Year Monthly Mean)**")
                st.bar_chart(df_anom[["LST Anomaly (°C)"]], color="#d73027")

            st.table(anom_res["records"])
        except Exception as ae:
            st.error(f"Climate Anomaly Detection Error: {ae}")

    st.divider()
    st.subheader("Side-by-Side 12-Month Location Comparison (NDVI & Land Surface Temperature)")
    sc1, sc2 = st.columns(2)
    with sc1:
        place_a = st.text_input("Location A (Place or Lat, Lon)", value="Yanam, Andhra Pradesh", key="comp_a")
    with sc2:
        place_b = st.text_input("Location B (Place or Lat, Lon)", value="Visakhapatnam, Andhra Pradesh", key="comp_b")

    if st.button("Compare 12-Month NDVI & Surface Temp (Location A vs. B)"):
        try:
            with st.spinner("Fetching 12-month Sentinel-2 NDVI & Landsat 8/9 LST for both locations..."):
                def _parse_place_or_coords(raw: str):
                    parts = [x.strip() for x in raw.split(",")]
                    if len(parts) == 2:
                        try:
                            return resolve_target_coords(lat=float(parts[0]), lon=float(parts[1]))
                        except ValueError:
                            pass
                    return resolve_target_coords(place_query=raw)

                coords_a = _parse_place_or_coords(place_a)
                coords_b = _parse_place_or_coords(place_b)

                rows_a = fetch_12month_timeseries(coords_a["lat"], coords_a["lon"], radius_km=min(radius_km, 8))
                rows_b = fetch_12month_timeseries(coords_b["lat"], coords_b["lon"], radius_km=min(radius_km, 8))

            label_a = coords_a["place"].split(",")[0].strip()
            label_b = coords_b["place"].split(",")[0].strip()
            if label_a == label_b:
                label_a = f"{label_a} (A)"
                label_b = f"{label_b} (B)"

            merged_rows = []
            for ra, rb in zip(rows_a, rows_b):
                merged_rows.append({
                    "Month": ra["Month"],
                    f"{label_a} NDVI": ra["Sentinel-2 NDVI"],
                    f"{label_b} NDVI": rb["Sentinel-2 NDVI"],
                    f"{label_a} LST (°C)": ra["Land Surface Temp (°C)"],
                    f"{label_b} LST (°C)": rb["Land Surface Temp (°C)"]
                })

            df_comp = pd.DataFrame(merged_rows).set_index("Month")

            # Compute annual mean summary delta
            mean_ndvi_a = df_comp[f"{label_a} NDVI"].dropna().mean()
            mean_ndvi_b = df_comp[f"{label_b} NDVI"].dropna().mean()
            mean_lst_a = df_comp[f"{label_a} LST (°C)"].dropna().mean()
            mean_lst_b = df_comp[f"{label_b} LST (°C)"].dropna().mean()

            st.success(
                f"**Annual Mean Comparison:** **{label_a}** (`{coords_a['lat']}, {coords_a['lon']}`) — "
                f"NDVI `{mean_ndvi_a:.3f}`, LST `{mean_lst_a:.1f} °C`  vs.  "
                f"**{label_b}** (`{coords_b['lat']}, {coords_b['lon']}`) — "
                f"NDVI `{mean_ndvi_b:.3f}`, LST `{mean_lst_b:.1f} °C`"
            )

            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown(f"**12-Month Vegetation Vigor (NDVI): {label_a} vs. {label_b}**")
                st.line_chart(df_comp[[f"{label_a} NDVI", f"{label_b} NDVI"]], color=["#1a9850", "#2b8cbe"])
            with cc2:
                st.markdown(f"**12-Month Land Surface Temperature (°C): {label_a} vs. {label_b}**")
                st.line_chart(df_comp[[f"{label_a} LST (°C)", f"{label_b} LST (°C)"]], color=["#d73027", "#fdae61"])

            st.table(merged_rows)
        except Exception as ce:
            st.error(f"Side-by-Side Comparison Error: {ce}")

    st.divider()
    st.subheader("Sentinel-1 SAR Bi-Temporal Flood Inundation Mapper (Pre-Flood vs. Post-Flood dB)")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        pre_s = st.date_input("Pre-Flood Baseline Start", value=datetime.date.today() - datetime.timedelta(days=150))
        pre_e = st.date_input("Pre-Flood Baseline End", value=datetime.date.today() - datetime.timedelta(days=60))
    with fc2:
        post_s = st.date_input("Post-Flood Window Start", value=datetime.date.today() - datetime.timedelta(days=59))
        post_e = st.date_input("Post-Flood Window End", value=datetime.date.today())
    with fc3:
        db_drop = st.slider("Backscatter Drop Threshold (dB)", min_value=-7.0, max_value=-1.5, value=-3.5, step=0.5)
        run_flood = st.button("Map Newly Inundated Flood Zones (SAR dB)")

    if run_flood:
        try:
            with st.spinner("Computing Refined Lee filtered VV log-ratio difference (Post dB - Pre dB)..."):
                f_coords = resolve_target_coords(place_query=target_place, lat=manual_lat, lon=manual_lon)
                flood_res = detect_sar_flood_change(
                    lat=f_coords["lat"],
                    lon=f_coords["lon"],
                    pre_start=pre_s.isoformat(),
                    pre_end=pre_e.isoformat(),
                    post_start=post_s.isoformat(),
                    post_end=post_e.isoformat(),
                    radius_km=radius_km,
                    delta_threshold_db=db_drop
                )
            st.success(
                f"**SAR Flood Change Complete ({f_coords['place']}):** Newly Inundated Area = **{flood_res['inundated_area_km2']} km²** "
                f"({flood_res['inundated_swath_pct']}% of swath) | Mean Backscatter Drop = **{flood_res['mean_flood_drop_db']} dB** | "
                f"Permanent Water Excluded = **{flood_res['permanent_water_km2']} km²**"
            )
            st.image(
                flood_res["flood_map_path"],
                caption=f"Sentinel-1 Flood Inundation Map (Magenta/Red = Newly Inundated Water < {db_drop} dB drop, Cyan = Permanent Water)",
                width=650
            )
        except Exception as fe:
            st.error(f"SAR Flood Mapping Error: {fe}")

# --- TAB 4: CUSTOM REFERENCE TILES ---
with tab_tiles:
    st.subheader("Index a Custom Reference Satellite Tile")
    st.write("Save known satellite/aerial tiles with coordinates so future uploads match via CLIP + ORB keypoint homography and auto-query live GEE.")
    tile_file = st.file_uploader("Reference Satellite Image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ref_tile")
    place_name = st.text_input("Place / Landmark Name", placeholder="e.g. Yanam, Andhra Pradesh")
    c_lat, c_lon = st.columns(2)
    lat_val = c_lat.number_input("Latitude", value=16.7331, format="%.6f")
    lon_val = c_lon.number_input("Longitude", value=82.2176, format="%.6f")
    notes_val = st.text_input("Notes (Optional)", placeholder="e.g. Godavari River estuary bend near Yanam")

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
