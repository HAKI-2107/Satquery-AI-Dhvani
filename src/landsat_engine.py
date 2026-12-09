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
