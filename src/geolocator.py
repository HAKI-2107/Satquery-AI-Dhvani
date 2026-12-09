import os
import re
import torch
from PIL import Image
from geopy.geocoders import Nominatim

try:
    import rasterio
    from rasterio.warp import transform_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from rapidocr_onnxruntime import RapidOCR
    _OCR = RapidOCR()
except Exception:
    _OCR = None

geolocator = Nominatim(user_agent="satquery_dhvani_precision_geo")

SCENE_PROFILES = [
    ("Hussain Sagar, Hyderabad, Telangana", "Telangana", "aerial satellite view of a large lake surrounded by dense city roads and railway tracks in Hyderabad"),
    ("Durgam Cheruvu & HITEC City, Hyderabad, Telangana", "Telangana", "satellite view of modern high-rise IT buildings, flyovers, and a small lake in Hyderabad"),
    ("Osman Sagar Reservoir, Hyderabad, Telangana", "Telangana", "satellite image of a large dam and water reservoir surrounded by green hills and villages"),
    ("Himayat Sagar Reservoir, Hyderabad, Telangana", "Telangana", "satellite image of a wide reservoir dam next to an outer ring road highway"),
    ("Shamshabad Airport (RGIA), Hyderabad, Telangana", "Telangana", "aerial satellite view of long parallel airport runways, taxiways, and terminal buildings"),
    ("Charminar & Old City Musi River, Hyderabad, Telangana", "Telangana", "dense historic urban grid beside a narrow river channel with bridges"),
    ("Outer Ring Road Interchange, Hyderabad, Telangana", "Telangana", "multi-level cloverleaf highway interchange surrounded by semi-arid plots and urban sprawl"),
    ("Visakhapatnam Port & Coast, Andhra Pradesh", "Andhra Pradesh", "aerial satellite view of a coastal seaport, breakwaters, ships, and coastal hills"),
    ("Mumbai Harbor & Coastline, Maharashtra", "Maharashtra", "densely built coastal peninsula city with harbor docks and curved seafront"),
    ("Bengaluru Urban & Lakes, Karnataka", "Karnataka", "dense urban neighborhood grid with ring roads and green-tinted urban lakes"),
    ("Chennai Port & Marina Coast, Tamil Nadu", "Tamil Nadu", "straight sandy coastline next to harbor breakwaters and dense city grid"),
    ("New Delhi & Yamuna River, Delhi", "Delhi", "wide green avenues, radial roundabouts, and a river flowing past dense urban blocks"),
    ("Kolkata & Hooghly River, West Bengal", "West Bengal", "wide river with steel bridges cutting through dense urban neighborhoods"),
    ("Sundarbans Delta, West Bengal", "West Bengal", "intricate branching river channels through dense green mangrove forest"),
    ("Thar Desert, Rajasthan", "Rajasthan", "arid sandy desert dunes and sparse dry terrain"),
    ("Agricultural Canal Grid, Punjab", "Punjab", "rectangular green and brown agricultural crop fields divided by straight irrigation canals"),
]

_CLIP_MODEL = None
_CLIP_PROCESSOR = None

def _get_clip():
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None:
        from transformers import CLIPProcessor, CLIPModel
        for model_id in ["geoluck/StreetCLIP", "openai/clip-vit-base-patch32"]:
            try:
                _CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_id)
                _CLIP_MODEL = CLIPModel.from_pretrained(model_id)
                _CLIP_MODEL.eval()
                break
            except Exception:
                continue
    return _CLIP_MODEL, _CLIP_PROCESSOR

def _extract_geotiff_coords(image_path: str):
    if not HAS_RASTERIO or not image_path.lower().endswith((".tif", ".tiff")):
        return None
    try:
        with rasterio.open(image_path) as src:
            if src.crs is None:
                return None
            left, bottom, right, top = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            return {"lat": round((bottom + top) / 2.0, 6), "lon": round((left + right) / 2.0, 6)}
    except Exception:
        return None

def _extract_exif_coords(image_path: str):
    try:
        img = Image.open(image_path)
        exif = img.getexif()
        gps_info = exif.get(34853) if exif else None
        if not gps_info:
            return None
        def _to_deg(val):
            return float(val[0]) + float(val[1]) / 60.0 + float(val[2]) / 3600.0
        lat = _to_deg(gps_info[2]) * (-1 if gps_info.get(1) == "S" else 1)
        lon = _to_deg(gps_info[4]) * (-1 if gps_info.get(3) == "W" else 1)
        return {"lat": round(lat, 6), "lon": round(lon, 6)}
    except Exception:
        return None

def _extract_ocr_location(image_path: str, region_hint: str = ""):
    if _OCR is None:
        return None
    try:
        result, _ = _OCR(image_path)
        if not result:
            return None
        texts = [item[1].strip() for item in result if item[2] > 0.65 and len(item[1].strip()) >= 3]
        joined = " | ".join(texts)

        coord_match = re.search(r"(-?\d{1,2}\.\d{3,})[,\s]+(-?\d{1,3}\.\d{3,})", joined)
        if coord_match:
            lat, lon = float(coord_match.group(1)), float(coord_match.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                loc = geolocator.reverse(f"{lat}, {lon}", language="en", timeout=5)
                return {
                    "place": loc.address if loc else f"{lat}, {lon}",
                    "lat": lat,
                    "lon": lon,
                    "clues": f"Extracted printed coordinates ({lat}, {lon}) from image overlay."
                }

        ignore = {"google", "earth", "maps", "imagery", "maxar", "airbus", "cnrs", "data", "map", "satellite", "2024", "2025", "2026"}
        candidates = [t for t in texts if t.lower() not in ignore and not t.isdigit()]
        for label in candidates[:4]:
            query = f"{label}, {region_hint}" if region_hint else label
            loc = geolocator.geocode(query, language="en", timeout=4)
            if loc:
                return {
                    "place": loc.address,
                    "lat": round(loc.latitude, 5),
                    "lon": round(loc.longitude, 5),
                    "clues": f"Detected map/label text '{label}' inside the image and verified via OpenStreetMap."
                }
    except Exception:
        pass
    return None

def locate_image_place(image_path: str, scene_clues: str = "", region_hint: str = "") -> dict:
    geo = _extract_geotiff_coords(image_path)
    if geo:
        try:
            loc = geolocator.reverse(f"{geo['lat']}, {geo['lon']}", language="en", timeout=5)
            addr = loc.address if loc else f"Lat {geo['lat']}, Lon {geo['lon']}"
        except Exception:
            addr = f"Lat {geo['lat']}, Lon {geo['lon']}"
        return {
            "method": "GeoTIFF CRS Projection",
            "identified_place": addr,
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "confidence": "Exact (100%)",
            "visual_clues": "Extracted directly from GeoTIFF spatial projection header."
        }

    exif_geo = _extract_exif_coords(image_path)
    if exif_geo:
        try:
            loc = geolocator.reverse(f"{exif_geo['lat']}, {exif_geo['lon']}", language="en", timeout=5)
            addr = loc.address if loc else f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        except Exception:
            addr = f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        return {
            "method": "Embedded EXIF GPS",
            "identified_place": addr,
            "latitude": exif_geo["lat"],
            "longitude": exif_geo["lon"],
            "confidence": "Exact (EXIF)",
            "visual_clues": "Extracted directly from image EXIF GPS metadata."
        }

    ocr_hit = _extract_ocr_location(image_path, region_hint=region_hint)
    if ocr_hit:
        return {
            "method": "Map Label & Coordinate OCR + OpenStreetMap",
            "identified_place": ocr_hit["place"],
            "latitude": ocr_hit["lat"],
            "longitude": ocr_hit["lon"],
            "confidence": "High (Label Match)",
            "visual_clues": ocr_hit["clues"]
        }

    try:
        model, processor = _get_clip()
        image = Image.open(image_path).convert("RGB")
        pool = SCENE_PROFILES
        if region_hint:
            filtered = [p for p in SCENE_PROFILES if region_hint.lower() in p[0].lower() or region_hint.lower() in p[1].lower()]
            if filtered:
                pool = filtered

        texts = [desc for _, _, desc in pool]
        inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)[0]

        top_indices = torch.topk(probs, k=min(3, len(pool))).indices.tolist()
        best_idx = top_indices[0]
        best_place, _, best_desc = pool[best_idx]
        best_score = round(float(probs[best_idx]) * 100, 1)

        lat, lon, resolved_name = None, None, best_place
        try:
            loc = geolocator.geocode(best_place, language="en", timeout=5)
            if loc:
                lat, lon = round(loc.latitude, 5), round(loc.longitude, 5)
                resolved_name = loc.address
        except Exception:
            pass

        return {
            "method": "Visual CLIP Retrieval + OpenStreetMap",
            "identified_place": resolved_name,
            "latitude": lat,
            "longitude": lon,
            "confidence": f"{best_score}% visual similarity",
            "visual_clues": f"Matched visual profile: {best_desc}"
        }
    except Exception as e:
        return {
            "method": "Fallback Heuristic",
            "identified_place": "Unresolved",
            "latitude": None,
            "longitude": None,
            "confidence": "Low",
            "visual_clues": f"Visual encoder unavailable: {e}"
        }
