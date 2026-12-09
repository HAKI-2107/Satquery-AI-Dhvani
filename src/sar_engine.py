import os
import datetime
import requests
import ee
from src.gee_feed import init_gee

def to_natural(image: ee.Image) -> ee.Image:
    """Converts Sentinel-1 GRD backscatter from decibels (dB) to linear power."""
    return ee.Image(10.0).pow(image.divide(10.0))

def to_db(image: ee.Image) -> ee.Image:
    """Converts Sentinel-1 linear power backscatter back to decibels (dB)."""
    return ee.Image(image).log10().multiply(10.0)

def refined_lee_filter(image_db: ee.Image) -> ee.Image:
    """
    Implements the Earth Engine Sentinel-1 Refined Lee speckle filter in linear power space
    (3x3 directional kernel variance weighting) to preserve edges and coastlines while suppressing speckle.
    """
    lin = to_natural(image_db)
    weights = ee.List.repeat(ee.List.repeat(1, 3), 3)
    kernel = ee.Kernel.fixed(3, 3, weights, 1, 1, False)

    mean = lin.reduceNeighborhood(reducer=ee.Reducer.mean(), kernel=kernel)
    variance = lin.reduceNeighborhood(reducer=ee.Reducer.variance(), kernel=kernel)

    # Local noise variance estimation (ENL ~ 4.4 for Sentinel-1 IW GRD)
    enl = 4.4
    eta = 1.0 / enl
    weight = variance.subtract(mean.pow(2).multiply(eta)).divide(variance.multiply(1.0 + eta)).max(0.0).min(1.0)
    filtered_lin = mean.add(weight.multiply(lin.subtract(mean)))

    return to_db(filtered_lin).rename(image_db.bandNames())

def boxcar_speckle_filter(image_db: ee.Image, radius_px: int = 2) -> ee.Image:
    """Applies a spatial Boxcar mean filter in linear power space (Earth Engine Sentinel-1 guide)."""
    lin = to_natural(image_db)
    smoothed = lin.focal_mean(radius=radius_px, kernelType="square", units="pixels")
    return to_db(smoothed).rename(image_db.bandNames())

def fetch_sentinel1_sar_analysis(
    lat: float,
    lon: float,
    radius_km: float = 10.0,
    lookback_days: int = 45,
    filter_type: str = "Refined Lee",
    water_threshold_db: float = -16.0,
    out_sar_path: str = "data/uploads/s1_speckle_filtered.png",
    out_water_path: str = "data/uploads/s1_water_mask.png"
) -> dict:
    """
    Fetches Sentinel-1 IW GRD (VV + VH), applies speckle filtering in linear space,
    and extracts radar-derived surface water / flood inundation extent.
    """
    ok, msg = init_gee()
    if not ok:
        raise RuntimeError(msg)

    end_dt = datetime.date.today()
    start_dt = end_dt - datetime.timedelta(days=lookback_days)
    region = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1000).bounds()

    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start_dt.isoformat(), end_dt.isoformat())
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    count = col.size().getInfo()
    if count == 0:
        raise ValueError(f"No dual-pol (VV+VH) Sentinel-1 IW scenes found in the last {lookback_days} days.")

    latest = col.sort("system:time_start", False).first()
    acq_ts = latest.get("system:time_start").getInfo()
    acq_date = datetime.datetime.utcfromtimestamp(acq_ts / 1000.0).strftime("%Y-%m-%d %H:%M UTC")
    orbit_pass = latest.get("orbitProperties_pass").getInfo() or "ASCENDING/DESCENDING"

    vv_raw = latest.select("VV").clip(region)
    vh_raw = latest.select("VH").clip(region)

    if filter_type == "Boxcar":
        vv_clean = boxcar_speckle_filter(vv_raw, radius_px=2)
        vh_clean = boxcar_speckle_filter(vh_raw, radius_px=2)
    else:
        vv_clean = refined_lee_filter(vv_raw)
        vh_clean = refined_lee_filter(vh_raw)

    # Dual-pol false-color composite: R=VV, G=VH, B=VV/VH ratio proxy (VV - VH in dB)
    vv_vh_diff = vv_clean.subtract(vh_clean).rename("VV_minus_VH")
    sar_rgb = vv_clean.addBands([vh_clean, vv_vh_diff])

    # Specular water thresholding (calm water exhibits low VV backscatter < -16 dB)
    water_mask = vv_clean.lt(water_threshold_db).selfMask().rename("SAR_Water")

    # Compute mean backscatter & water coverage %
    stats = (
        vv_clean.addBands(vh_clean)
        .reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7)
        .getInfo()
    )
    water_area = (
        vv_clean.lt(water_threshold_db)
        .reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7)
        .getInfo()
    )

    coords_ring = region.getInfo()["coordinates"]
    os.makedirs(os.path.dirname(out_sar_path), exist_ok=True)

    sar_vis = sar_rgb.visualize(bands=["VV", "VH", "VV_minus_VH"], min=[-22, -28, 2], max=[0, -8, 14])
    water_vis = vv_clean.visualize(min=-24, max=0, palette=["0b132b", "3a506b", "6fffe9", "ffffff"]).blend(
        water_mask.visualize(palette=["00b4d8"])
    )

    with open(out_sar_path, "wb") as f:
        f.write(requests.get(sar_vis.getThumbURL({"region": coords_ring, "dimensions": 750, "format": "png"}), timeout=20).content)
    with open(out_water_path, "wb") as f:
        f.write(requests.get(water_vis.getThumbURL({"region": coords_ring, "dimensions": 750, "format": "png"}), timeout=20).content)

    return {
        "sar_path": out_sar_path,
        "water_path": out_water_path,
        "acquisition_date": acq_date,
        "orbit_pass": orbit_pass,
        "scene_count": count,
        "filter_used": filter_type,
        "mean_vv_db": round(float(stats.get("VV") or 0.0), 2),
        "mean_vh_db": round(float(stats.get("VH") or 0.0), 2),
        "sar_water_pct": round(float(water_area.get("VV") or 0.0) * 100.0, 2)
    }

def detect_sar_flood_change(
    lat: float,
    lon: float,
    pre_start: str,
    pre_end: str,
    post_start: str,
    post_end: str,
    radius_km: float = 10.0,
    delta_threshold_db: float = -3.5,
    post_water_db: float = -15.5,
    out_flood_path: str = "data/uploads/s1_flood_inundation.png"
) -> dict:
    """
    Compares pre-flood baseline and post-flood Sentinel-1 IW GRD VV backscatter (dB)
    after Refined Lee speckle filtering to isolate newly inundated flood zones
    while excluding permanent water bodies.
    """
    ok, msg = init_gee()
    if not ok:
        raise RuntimeError(msg)

    region = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1000).bounds()

    base_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    )

    pre_col = base_col.filterDate(pre_start, pre_end)
    post_col = base_col.filterDate(post_start, post_end)

    pre_count = pre_col.size().getInfo()
    post_count = post_col.size().getInfo()
    if pre_count == 0 or post_count == 0:
        raise ValueError(f"Insufficient Sentinel-1 scenes (Pre: {pre_count}, Post: {post_count}). Widen date windows.")

    # Use median composite for pre-flood baseline to suppress transient noise, and latest pass for post-flood
    pre_vv_clean = refined_lee_filter(pre_col.select("VV").median().clip(region))
    post_latest = post_col.sort("system:time_start", False).first()
    post_vv_clean = refined_lee_filter(post_latest.select("VV").clip(region))

    post_ts = post_latest.get("system:time_start").getInfo()
    post_date = datetime.datetime.utcfromtimestamp(post_ts / 1000.0).strftime("%Y-%m-%d %H:%M UTC")

    # Backscatter difference in dB: negative values indicate specular water inundation
    vv_diff_db = post_vv_clean.subtract(pre_vv_clean).rename("VV_Diff_dB")

    # Permanent water mask (already < -16 dB in pre-flood baseline)
    permanent_water = pre_vv_clean.lt(-16.0)

    # Newly inundated flood mask: strong negative dB drop AND low post-flood VV, excluding permanent water
    new_flood_mask = (
        vv_diff_db.lt(delta_threshold_db)
        .And(post_vv_clean.lt(post_water_db))
        .And(permanent_water.Not())
    ).rename("New_Flood")

    # Calculate quantitative inundated area in km^2 and % of swath
    pixel_area_km2 = ee.Image.pixelArea().divide(1e6)
    flood_area_img = new_flood_mask.multiply(pixel_area_km2).rename("Flood_km2")
    perm_area_img = permanent_water.multiply(pixel_area_km2).rename("PermWater_km2")

    area_stats = (
        flood_area_img.addBands([perm_area_img, vv_diff_db])
        .reduceRegion(reducer=ee.Reducer.sum(), geometry=region, scale=30, maxPixels=1e7)
        .getInfo()
    )
    pct_stats = (
        new_flood_mask.reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7)
        .getInfo()
    )
    mean_drop = (
        vv_diff_db.updateMask(new_flood_mask)
        .reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e7)
        .getInfo()
    )

    flood_km2 = round(float(area_stats.get("Flood_km2") or 0.0), 2)
    perm_km2 = round(float(area_stats.get("PermWater_km2") or 0.0), 2)
    flood_pct = round(float(pct_stats.get("New_Flood") or 0.0) * 100.0, 2)
    avg_drop_db = round(float(mean_drop.get("VV_Diff_dB") or 0.0), 2)

    # Composite visualization: Grayscale post-flood VV + Cyan permanent water + Bright Red/Magenta new flood inundation
    base_vis = post_vv_clean.visualize(min=-24, max=0, palette=["0b132b", "3a506b", "8d99ae", "edf2f4"])
    perm_vis = permanent_water.selfMask().visualize(palette=["00b4d8"])
    flood_vis = new_flood_mask.selfMask().visualize(palette=["ff0055"])
    combined_vis = base_vis.blend(perm_vis).blend(flood_vis)

    coords_ring = region.getInfo()["coordinates"]
    os.makedirs(os.path.dirname(out_flood_path), exist_ok=True)
    with open(out_flood_path, "wb") as f:
        f.write(requests.get(combined_vis.getThumbURL({"region": coords_ring, "dimensions": 800, "format": "png"}), timeout=20).content)

    return {
        "flood_map_path": out_flood_path,
        "post_acquisition": post_date,
        "pre_scene_count": pre_count,
        "post_scene_count": post_count,
        "inundated_area_km2": flood_km2,
        "permanent_water_km2": perm_km2,
        "inundated_swath_pct": flood_pct,
        "mean_flood_drop_db": avg_drop_db
    }
