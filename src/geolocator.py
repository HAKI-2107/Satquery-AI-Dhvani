import os
import re
import json
import torch
import torch.nn.functional as F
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

geolocator = Nominatim(user_agent="satquery_dhvani_geo_v2")
INDEX_DIR = "data/reference_tiles"
INDEX_META = os.path.join(INDEX_DIR, "index.json")

_CLIP_MODEL = None
_CLIP_PROCESSOR = None

def _get_clip():
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None:
        from transformers import CLIPProcessor, CLIPModel
        model_id = "openai/clip-vit-base-patch32"
        _CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_id)
        _CLIP_MODEL = CLIPModel.from_pretrained(model_id)
        _CLIP_MODEL.eval()
    return _CLIP_MODEL, _CLIP_PROCESSOR

def _embed_image(image_path: str) -> torch.Tensor:
    model, processor = _get_clip()
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
        return F.normalize(feats, dim=-1)

def add_reference_tile(image_path: str, place_name: str, lat: float, lon: float, notes: str = "") -> dict:
    """Indexes a known satellite/aerial reference tile for visual image-to-image matching."""
    os.makedirs(INDEX_DIR, exist_ok=True)
    records = []
    if os.path.exists(INDEX_META):
        with open(INDEX_META, "r", encoding="utf-8") as f:
            records = json.load(f)

    tile_id = f"tile_{len(records) + 1:04d}.png"
    saved_path = os.path.join(INDEX_DIR, tile_id)
    Image.open(image_path).convert("RGB").save(saved_path)

    emb = _embed_image(saved_path).squeeze(0).tolist()
    entry = {
        "tile_id": tile_id,
        "path": saved_path,
        "place_name": place_name,
        "lat": float(lat),
        "lon": float(lon),
        "notes": notes,
        "embedding": emb
    }
    records.append(entry)
    with open(INDEX_META, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return entry

def _search_reference_tiles(image_path: str, min_similarity: float = 0.78):
    if not os.path.exists(INDEX_META):
        return None
    with open(INDEX_META, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not records:
        return None

    query_emb = _embed_image(image_path)
    best_score = -1.0
    best_rec = None

    for rec in records:
        ref_emb = torch.tensor(rec["embedding"], dtype=torch.float32).unsqueeze(0)
        sim = float(torch.matmul(query_emb, ref_emb.T).item())
        if sim > best_score:
            best_score = sim
            best_rec = rec

    if best_rec and best_score >= min_similarity:
        return {
            "place": best_rec["place_name"],
            "lat": best_rec["lat"],
            "lon": best_rec["lon"],
            "score": round(best_score * 100, 1),
            "notes": best_rec.get("notes", "")
        }
    return None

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
        texts = [item[1].strip() for item in result if item[2] > 0.72 and len(item[1].strip()) >= 3]
        joined = " | ".join(texts)

        # 1. Decimal coordinates (e.g., 17.4239, 78.4738)
        dec_match = re.search(r"(-?\d{1,2}\.\d{4,})[,\s]+(-?\d{1,3}\.\d{4,})", joined)
        if dec_match:
            lat, lon = float(dec_match.group(1)), float(dec_match.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                loc = geolocator.reverse(f"{lat}, {lon}", language="en", timeout=5)
                return {
                    "place": loc.address if loc else f"{lat}, {lon}",
                    "lat": lat,
                    "lon": lon,
                    "clues": f"Read decimal coordinates ({lat}, {lon}) directly from image overlay."
                }

        # 2. Filter map UI boilerplate and geocode clean landmark/road labels
        ui_noise = {
            "google", "earth", "maps", "imagery", "maxar", "airbus", "cnrs", "landsat",
            "copernicus", "data", "map", "satellite", "terrain", "layers", "camera",
            "2023", "2024", "2025", "2026", "100%", "km", "mi", "ft"
        }
        candidates = [
            t for t in texts
            if t.lower() not in ui_noise and not re.fullmatch(r"[\d\W]+", t) and len(t) >= 4
        ]
        for label in candidates[:4]:
            query = f"{label}, {region_hint}" if region_hint else label
            loc = geolocator.geocode(query, language="en", timeout=4)
            if loc:
                return {
                    "place": loc.address,
                    "lat": round(loc.latitude, 5),
                    "lon": round(loc.longitude, 5),
                    "clues": f"Detected map label '{label}' and verified via OpenStreetMap."
                }
    except Exception:
        pass
    return None

def locate_image_place(image_path: str, scene_clues: str = "", region_hint: str = "") -> dict:
    # Tier 1: GeoTIFF CRS Header
    geo = _extract_geotiff_coords(image_path)
    if geo:
        try:
            loc = geolocator.reverse(f"{geo['lat']}, {geo['lon']}", language="en", timeout=5)
            addr = loc.address if loc else f"Lat {geo['lat']}, Lon {geo['lon']}"
        except Exception:
            addr = f"Lat {geo['lat']}, Lon {geo['lon']}"
        return {
            "method": "GeoTIFF CRS Header",
            "identified_place": addr,
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "confidence": "Exact (100%)",
            "visual_clues": "Extracted from georeferenced GeoTIFF spatial projection."
        }

    # Tier 2: EXIF GPS Tags
    exif_geo = _extract_exif_coords(image_path)
    if exif_geo:
        try:
            loc = geolocator.reverse(f"{exif_geo['lat']}, {exif_geo['lon']}", language="en", timeout=5)
            addr = loc.address if loc else f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        except Exception:
            addr = f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        return {
            "method": "EXIF GPS Metadata",
            "identified_place": addr,
            "latitude": exif_geo["lat"],
            "longitude": exif_geo["lon"],
            "confidence": "Exact (EXIF)",
            "visual_clues": "Extracted from embedded camera/drone EXIF GPS tags."
        }

    # Tier 3: Map Label & Coordinate OCR
    ocr_hit = _extract_ocr_location(image_path, region_hint=region_hint)
    if ocr_hit:
        return {
            "method": "Coordinate & Map-Label OCR + OpenStreetMap",
            "identified_place": ocr_hit["place"],
            "latitude": ocr_hit["lat"],
            "longitude": ocr_hit["lon"],
            "confidence": "High (OCR Verified)",
            "visual_clues": ocr_hit["clues"]
        }

    # Tier 4: Image-to-Image Reference Tile Retrieval (Strict Threshold — No Wild Guessing)
    tile_hit = _search_reference_tiles(image_path, min_similarity=0.78)
    if tile_hit:
        return {
            "method": "Visual Tile Embedding Match (Image-to-Image)",
            "identified_place": tile_hit["place"],
            "latitude": tile_hit["lat"],
            "longitude": tile_hit["lon"],
            "confidence": f"{tile_hit['score']}% visual match",
            "visual_clues": f"Matched indexed satellite reference tile. {tile_hit['notes']}"
        }

    # Honest fallback instead of returning a wrong city
    return {
        "method": "Confidence Gate (No Forced Guess)",
        "identified_place": "Unresolved — No GPS/Labels Found & No Matching Reference Tile",
        "latitude": None,
        "longitude": None,
        "confidence": "Low (Below Threshold)",
        "visual_clues": (
            "Raw overhead imagery without GeoTIFF/EXIF coordinates or visible map labels cannot be "
            "reliably pinned without a matching reference tile. Add a region hint or index this tile in 'Custom Reference Tiles'."
        )
    }
