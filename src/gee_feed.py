import os
import json
import datetime
import requests
import ee
import streamlit as st
from google.oauth2.credentials import Credentials
from geopy.geocoders import Nominatim

geolocator = Nominatim(user_agent="satquery_dhvani_gee_live")
_EE_READY = False

def init_gee() -> tuple[bool, str]:
    global _EE_READY
    if _EE_READY:
        return True, "Connected to Google Earth Engine"
    try:
        if "gee_service_account" in st.secrets:
            sa_info = dict(st.secrets["gee_service_account"])
            creds = ee.ServiceAccountCredentials(sa_info["client_email"], key_data=json.dumps(sa_info))
            ee.Initialize(creds, project=sa_info.get("project_id"))
        elif "gee_refresh_token" in st.secrets:
            creds = Credentials(
                None,
                refresh_token=st.secrets["gee_refresh_token"],
                token_uri="https://oauth2.googleapis.com/token",
                client_id=st.secrets.get(
                    "gee_client_id",
                    "517222506229-vsmmajv00ul0bs7p89v5m89qs8eb9359.apps.googleusercontent.com"
                ),
                client_secret=st.secrets.get(
                    "gee_client_secret",
                    "RUP0RZ6e0pXW0w906b984076"
                ),
                scopes=["https://www.googleapis.com/auth/earthengine"]
            )
            ee.Initialize(creds, project=st.secrets.get("gee_project_id", "project-6a7f2a3f-279b-43d9-bdc"))
        else:
            ee.Initialize(project="project-6a7f2a3f-279b-43d9-bdc")
        _EE_READY = True
        return True, "Connected to Google Earth Engine"
    except Exception as e:
        return False, f"GEE Auth Pending: {e}"

def resolve_target_coords(place_query: str = "", lat: float = None, lon: float = None) -> dict:
    if place_query.strip():
        loc = geolocator.geocode(place_query.strip(), language="en", timeout=6)
        if not loc:
            raise ValueError(f"Could not resolve location '{place_query}' on OpenStreetMap.")
        return {"place": loc.address, "lat": round(loc.latitude, 5), "lon": round(loc.longitude, 5)}
    if lat is not None and lon is not None:
        try:
            rev = geolocator.reverse(f"{lat}, {lon}", language="en", zoom=11, timeout=6)
            addr = rev.address if rev else f"Coordinates ({lat}, {lon})"
        except Exception:
            addr = f"Coordinates ({lat}, {lon})"
        return {"place": addr, "lat": round(float(lat), 5), "lon": round(float(lon), 5)}
    raise ValueError("Provide either a Place Name or Latitude/Longitude coordinates.")

def fetch_live_sentinel_feed(
    lat: float,
    lon: float,
    radius_km: float = 8.0,
    start_date: str = None,
    end_date: str = None,
    sensor: str = "Sentinel-2 Optical",
    out_path: str = "data/uploads/gee_live_scene.png"
) -> dict:
    ok, msg = init_gee()
    if not ok:
        raise RuntimeError(msg)

    today = datetime.date.today()
    if not end_date:
        end_date = today.isoformat()
    if not start_date:
        start_date = (today - datetime.timedelta(days=45)).isoformat()

    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(radius_km * 1000).bounds()

    if sensor == "Sentinel-1 SAR":
        col = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.eq("instrumentMode", "IW"))
        )
        count = col.size().getInfo()
        if count == 0:
            raise ValueError(f"No Sentinel-1 SAR passes found between {start_date} and {end_date}.")
        latest = col.sort("system:time_start", False).first()
        acq_ts = latest.get("system:time_start").getInfo()
        acq_date = datetime.datetime.utcfromtimestamp(acq_ts / 1000.0).strftime("%Y-%m-%d %H:%M UTC")
        vis = latest.select(["VV"]).visualize(min=-22, max=0, palette=["0b132b", "3a506b", "5bc0be", "ffffff"])
        meta_str = f"Sentinel-1 IW GRD (VV Backscatter) | Acquired: {acq_date} | Scenes in window: {count}"
    else:
        col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 25))
        )
        count = col.size().getInfo()
        if count == 0:
            raise ValueError(f"No low-cloud (<25%) Sentinel-2 scenes found between {start_date} and {end_date}.")
        latest = col.sort("CLOUDY_PIXEL_PERCENTAGE").first()
        acq_ts = latest.get("system:time_start").getInfo()
        cloud_pct = round(float(latest.get("CLOUDY_PIXEL_PERCENTAGE").getInfo()), 1)
        acq_date = datetime.datetime.utcfromtimestamp(acq_ts / 1000.0).strftime("%Y-%m-%d %H:%M UTC")
        vis = latest.select(["B4", "B3", "B2"]).visualize(min=200, max=2800, gamma=1.15)
        meta_str = f"Sentinel-2 L2A (10m RGB) | Acquired: {acq_date} | Cloud Cover: {cloud_pct}%"

    thumb_url = vis.getThumbURL({"region": region.getInfo()["coordinates"], "dimensions": 900, "format": "png"})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img_data = requests.get(thumb_url, timeout=20).content
    with open(out_path, "wb") as f:
        f.write(img_data)

    return {
        "image_path": out_path,
        "latitude": lat,
        "longitude": lon,
        "acquisition_info": meta_str
    }
