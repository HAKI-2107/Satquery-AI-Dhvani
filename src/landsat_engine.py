import os
import datetime
import requests
import ee
from src.gee_feed import init_gee

def mask_landsat_c2_sr(image: ee.Image) -> ee.Image:
    """Applies official USGS Landsat Collection 2 Level-2 QA_PIXEL cloud/shadow mask & radiometric scaling."""
    qa = image.select("QA_PIXEL")
    # Bit 3 = Cloud, Bit 4 = Cloud Shadow
    cloud_mask = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))

    optical = image.select("SR_B.").multiply(0.0000275).add(-0.2)
    thermal = image.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("LST_C")

    return (
        image.addBands(optical, None, True)
        .addBands(thermal, None, True)
        .updateMask(cloud_mask)
    )

def fetch_landsat_c2_analysis(
    lat: float,
    lon: float,
    radius_km: float = 10.0,
    lookback_days: int = 120,
    out_rgb_path: str = "data/uploads/landsat_c2_rgb.png",
    out_lst_path: str = "data/uploads/landsat_c2_lst.png"
) -> dict:
    """Fetches cloud-masked Landsat 8/9 Collection 2 Tier 1 Level-2 imagery, LST (°C), and spectral indices."""
    ok, msg = init_gee()
    if not ok:
        raise RuntimeError(msg)

    end_dt = datetime.date.today()
    start_dt = end_dt - datetime.timedelta(days=lookback_days)
    region = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1000).bounds()

    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")

    col = (
        l8.merge(l9)
        .filterBounds(region)
        .filterDate(start_dt.isoformat(), end_dt.isoformat())
        .filter(ee.Filter.lt("CLOUD_COVER", 30))
        .map(mask_landsat_c2_sr)
    )

    count = col.size().getInfo()
    if count == 0:
        raise ValueError(f"No cloud-filtered Landsat 8/9 C2 scenes found in the last {lookback_days} days.")

    composite = col.median().clip(region)

    # Landsat 8/9 Spectral Indices (SR_B5=NIR, SR_B4=Red, SR_B3=Green, SR_B6=SWIR1)
    ndvi = composite.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
    ndwi = composite.normalizedDifference(["SR_B3", "SR_B5"]).rename("NDWI")
    ndbi = composite.normalizedDifference(["SR_B6", "SR_B5"]).rename("NDBI")
    lst = composite.select("LST_C")

    stats = (
        ndvi.addBands([ndwi, ndbi, lst])
        .reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7)
        .getInfo()
    )

    coords_ring = region.getInfo()["coordinates"]
    os.makedirs(os.path.dirname(out_rgb_path), exist_ok=True)

    rgb_vis = composite.select(["SR_B4", "SR_B3", "SR_B2"]).visualize(min=0.02, max=0.28, gamma=1.2)
    lst_vis = lst.visualize(min=20, max=45, palette=["313695", "74add1", "fee090", "f46d43", "a50026"])

    with open(out_rgb_path, "wb") as f:
        f.write(requests.get(rgb_vis.getThumbURL({"region": coords_ring, "dimensions": 750, "format": "png"}), timeout=20).content)
    with open(out_lst_path, "wb") as f:
        f.write(requests.get(lst_vis.getThumbURL({"region": coords_ring, "dimensions": 750, "format": "png"}), timeout=20).content)

    return {
        "rgb_path": out_rgb_path,
        "lst_path": out_lst_path,
        "scene_count": count,
        "mean_ndvi": round(float(stats.get("NDVI") or 0.0), 3),
        "mean_ndwi": round(float(stats.get("NDWI") or 0.0), 3),
        "mean_ndbi": round(float(stats.get("NDBI") or 0.0), 3),
        "mean_lst_c": round(float(stats.get("LST_C") or 0.0), 1)
    }

def fetch_12month_timeseries(
    lat: float,
    lon: float,
    radius_km: float = 5.0
) -> list:
    """
    Computes a 12-month monthly time series of Sentinel-2 NDVI (10m)
    and Landsat 8/9 Collection 2 Land Surface Temperature (°C) for any location.
    """
    ok, msg = init_gee()
    if not ok:
        raise RuntimeError(msg)

    region = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1000).bounds()
    today = datetime.date.today()

    # Build 12 monthly intervals ending this month
    months = []
    year, month = today.year, today.month
    for _ in range(12):
        start_m = datetime.date(year, month, 1)
        if month == 12:
            end_m = datetime.date(year + 1, 1, 1)
        else:
            end_m = datetime.date(year, month + 1, 1)
        months.append((start_m.strftime("%Y-%m"), start_m.isoformat(), end_m.isoformat()))
        month -= 1
        if month == 0:
            month = 12
            year -= 1
    months.reverse()

    s2_base = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 35))
    )
    ls_base = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(region)
        .filter(ee.Filter.lt("CLOUD_COVER", 40))
        .map(mask_landsat_c2_sr)
    )

    records = []
    for label, s_iso, e_iso in months:
        s2_m = s2_base.filterDate(s_iso, e_iso)
        ls_m = ls_base.filterDate(s_iso, e_iso)

        ndvi_val = None
        lst_val = None

        try:
            if s2_m.size().getInfo() > 0:
                ndvi_img = s2_m.median().normalizedDifference(["B8", "B4"]).rename("NDVI")
                st_ndvi = ndvi_img.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7
                ).getInfo()
                if st_ndvi.get("NDVI") is not None:
                    ndvi_val = round(float(st_ndvi["NDVI"]), 3)
        except Exception:
            pass

        try:
            if ls_m.size().getInfo() > 0:
                lst_img = ls_m.select("LST_C").median()
                st_lst = lst_img.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=60, maxPixels=1e7
                ).getInfo()
                if st_lst.get("LST_C") is not None:
                    lst_val = round(float(st_lst["LST_C"]), 1)
        except Exception:
            pass

        records.append({
            "Month": label,
            "Sentinel-2 NDVI": ndvi_val,
            "Land Surface Temp (°C)": lst_val
        })

    return records

def detect_climate_anomalies(
    lat: float,
    lon: float,
    radius_km: float = 5.0,
    baseline_years: int = 5
) -> dict:
    """
    Compares the trailing 12 months of Sentinel-2 NDVI and Landsat 8/9 LST (°C)
    against a 5-year historical monthly baseline to detect drought and heatwave anomalies.
    """
    ok, msg = init_gee()
    if not ok:
        raise RuntimeError(msg)

    region = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1000).bounds()
    today = datetime.date.today()

    s2_base = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 35))
    )
    ls_base = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(region)
        .filter(ee.Filter.lt("CLOUD_COVER", 40))
        .map(mask_landsat_c2_sr)
    )

    months = []
    year, month = today.year, today.month
    for _ in range(12):
        start_m = datetime.date(year, month, 1)
        end_m = datetime.date(year + 1, 1, 1) if month == 12 else datetime.date(year, month + 1, 1)
        months.append((year, month, start_m.strftime("%Y-%m"), start_m.isoformat(), end_m.isoformat()))
        month -= 1
        if month == 0:
            month = 12
            year -= 1
    months.reverse()

    rows = []
    drought_months = 0
    heatwave_months = 0

    for yr, mo, label, s_iso, e_iso in months:
        # 1. Current month NDVI & LST
        cur_ndvi = None
        cur_lst = None
        try:
            s2_c = s2_base.filterDate(s_iso, e_iso)
            if s2_c.size().getInfo() > 0:
                val = s2_c.median().normalizedDifference(["B8", "B4"]).rename("NDVI").reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7
                ).getInfo().get("NDVI")
                if val is not None:
                    cur_ndvi = round(float(val), 3)
        except Exception:
            pass

        try:
            ls_c = ls_base.filterDate(s_iso, e_iso)
            if ls_c.size().getInfo() > 0:
                val = ls_c.select("LST_C").median().reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=60, maxPixels=1e7
                ).getInfo().get("LST_C")
                if val is not None:
                    cur_lst = round(float(val), 1)
        except Exception:
            pass

        # 2. 5-Year Historical Baseline for the same calendar month (yr - baseline_years to yr - 1)
        base_start = f"{yr - baseline_years}-01-01"
        base_end = f"{yr}-01-01"
        base_ndvi = None
        base_lst = None

        try:
            s2_hist = s2_base.filterDate(base_start, base_end).filter(ee.Filter.calendarRange(mo, mo, "month"))
            if s2_hist.size().getInfo() > 0:
                val = s2_hist.median().normalizedDifference(["B8", "B4"]).rename("NDVI").reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7
                ).getInfo().get("NDVI")
                if val is not None:
                    base_ndvi = round(float(val), 3)
        except Exception:
            pass

        try:
            ls_hist = ls_base.filterDate(base_start, base_end).filter(ee.Filter.calendarRange(mo, mo, "month"))
            if ls_hist.size().getInfo() > 0:
                val = ls_hist.select("LST_C").median().reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=region, scale=60, maxPixels=1e7
                ).getInfo().get("LST_C")
                if val is not None:
                    base_lst = round(float(val), 1)
        except Exception:
            pass

        ndvi_anom = round(cur_ndvi - base_ndvi, 3) if (cur_ndvi is not None and base_ndvi is not None) else None
        lst_anom = round(cur_lst - base_lst, 1) if (cur_lst is not None and base_lst is not None) else None

        flags = []
        if ndvi_anom is not None and ndvi_anom <= -0.08:
            flags.append("Drought Stress")
            drought_months += 1
        elif ndvi_anom is not None and ndvi_anom >= 0.08:
            flags.append("Above-Normal Greenness")

        if lst_anom is not None and lst_anom >= 2.5:
            flags.append("Heatwave Anomaly")
            heatwave_months += 1
        elif lst_anom is not None and lst_anom <= -2.5:
            flags.append("Cool Anomaly")

        rows.append({
            "Month": label,
            "Current NDVI": cur_ndvi,
            "5-Yr Baseline NDVI": base_ndvi,
            "NDVI Anomaly": ndvi_anom,
            "Current LST (°C)": cur_lst,
            "5-Yr Baseline LST (°C)": base_lst,
            "LST Anomaly (°C)": lst_anom,
            "Status": ", ".join(flags) if flags else "Normal"
        })

    return {
        "records": rows,
        "drought_months": drought_months,
        "heatwave_months": heatwave_months,
        "baseline_years": baseline_years
    }
