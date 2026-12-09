import os
import re
import json
import io
import requests
import cv2
import numpy as np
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

geolocator = Nominatim(user_agent="satquery_dhvani_autolocate_v12")
INDEX_DIR = "data/reference_tiles"
INDEX_META = os.path.join(INDEX_DIR, "index.json")

_CLIP_MODEL = None
_CLIP_PROCESSOR = None

def _unwrap_tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]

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

def _embed_pil(img: Image.Image) -> torch.Tensor:
    model, processor = _get_clip()
    inputs = processor(images=img.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        feats = _unwrap_tensor(model.get_image_features(**inputs))
        return F.normalize(feats, dim=-1)

def _embed_image(image_path: str) -> torch.Tensor:
    return _embed_pil(Image.open(image_path))

def _orb_score_arrays(gray1: np.ndarray, gray2: np.ndarray) -> float:
    try:
        if gray1 is None or gray2 is None:
            return 0.0
        orb = cv2.ORB_create(nfeatures=600)
        kp1, des1 = orb.detectAndCompute(gray1, None)
        kp2, des2 = orb.detectAndCompute(gray2, None)
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return 0.0
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        good = [m for m in matches if m.distance < 48]
        return min(1.0, len(good) / 35.0)
    except Exception:
        return 0.0

def add_reference_tile(image_path: str, place_name: str, lat: float, lon: float, notes: str = "") -> dict:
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

def list_reference_tiles() -> list:
    if not os.path.exists(INDEX_META):
        return []
    with open(INDEX_META, "r", encoding="utf-8") as f:
        return json.load(f)

def _search_reference_tiles(image_path: str, min_score: float = 0.68):
    records = list_reference_tiles()
    if not records:
        return None
    query_emb = _embed_image(image_path)
    q_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    best_combined, best_rec = -1.0, None
    for rec in records:
        ref_emb = torch.tensor(rec["embedding"], dtype=torch.float32).unsqueeze(0)
        sem_sim = float(torch.matmul(query_emb, ref_emb.T).item())
        r_gray = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE) if os.path.exists(rec["path"]) else None
        geo_sim = _orb_score_arrays(q_gray, r_gray)
        combined = 0.70 * sem_sim + 0.30 * geo_sim
        if combined > best_combined:
            best_combined, best_rec = combined, rec
    if best_rec and best_combined >= min_score:
        return {
            "place": best_rec["place_name"],
            "lat": best_rec["lat"],
            "lon": best_rec["lon"],
            "score": round(best_combined * 100, 1),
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
        texts = [item[1].strip() for item in result if item[2] > 0.65 and len(item[1].strip()) >= 3]
        joined = " | ".join(texts)

        dec_match = re.search(r"(-?\d{1,2}\.\d{4,})[,\s]+(-?\d{1,3}\.\d{4,})", joined)
        if dec_match:
            lat, lon = float(dec_match.group(1)), float(dec_match.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                loc = geolocator.reverse(f"{lat}, {lon}", language="en", zoom=12, timeout=5)
                return {
                    "place": loc.address if loc else f"{lat}, {lon}",
                    "lat": lat,
                    "lon": lon,
                    "clues": f"Extracted embedded coordinates ({lat}, {lon}) via OCR."
                }

        ui_noise = {
            "google", "earth", "maps", "imagery", "maxar", "airbus", "cnrs", "landsat",
            "copernicus", "data", "map", "satellite", "terrain", "layers", "camera",
            "2023", "2024", "2025", "2026", "100%", "km", "mi", "ft"
        }
        candidates = [
            t for t in texts
            if t.lower() not in ui_noise and not re.fullmatch(r"[\d\W]+", t) and len(t) >= 4
        ]
        for label in candidates[:5]:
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

def _search_wikimedia_geotagged_satellite(image_path: str, scene_clues: str, region_hint: str = ""):
    """Queries Wikimedia Commons geotagged satellite/Landsat/Sentinel imagery and matches visually via CLIP + ORB."""
    try:
        water_m = re.search(r"Water:\s*([\d.]+)%", scene_clues)
        water_pct = float(water_m.group(1)) if water_m else 0.0
        terrain_kw = "coastal harbor bay river delta" if water_pct > 25.0 else "urban city landscape"
        search_q = f"filetype:bitmap {terrain_kw} satellite {region_hint}".strip()

        api_url = "https://commons.wikimedia.org/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": search_q,
            "gsrnamespace": 6,
            "gsrlimit": 12,
            "prop": "coordinates|imageinfo",
            "iiprop": "url",
            "iiurlwidth": 400,
            "format": "json"
        }
        headers = {"User-Agent": "SatQueryAI-DHVANI/1.0 (https://github.com/HAKI-2107/Satquery-AI-Dhvani)"}
        resp = requests.get(api_url, params=params, headers=headers, timeout=8)
        if resp.status_code != 200:
            return None

        pages = resp.json().get("query", {}).get("pages", {})
        query_emb = _embed_image(image_path)
        q_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        best_score = -1.0
        best_hit = None

        for page in pages.values():
            coords = page.get("coordinates")
            iinfo = page.get("imageinfo")
            if not coords or not iinfo:
                continue
            thumb_url = iinfo[0].get("thumburl") or iinfo[0].get("url")
            if not thumb_url:
                continue
            try:
                img_bytes = requests.get(thumb_url, headers=headers, timeout=5).content
                pil_cand = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                cand_emb = _embed_pil(pil_cand)
                sem_sim = float(torch.matmul(query_emb, cand_emb.T).item())
                c_gray = cv2.cvtColor(np.array(pil_cand), cv2.COLOR_RGB2GRAY)
                geo_sim = _orb_score_arrays(q_gray, c_gray)
                score = 0.75 * sem_sim + 0.25 * geo_sim
                if score > best_score:
                    best_score = score
                    best_hit = {
                        "lat": round(float(coords[0]["lat"]), 5),
                        "lon": round(float(coords[0]["lon"]), 5),
                        "title": page.get("title", "").replace("File:", "")
                    }
            except Exception:
                continue

        if best_hit and best_score >= 0.52:
            loc = geolocator.reverse(f"{best_hit['lat']}, {best_hit['lon']}", language="en", zoom=10, timeout=5)
            place_str = loc.address if loc else best_hit["title"]
            return {
                "place": place_str,
                "lat": best_hit["lat"],
                "lon": best_hit["lon"],
                "score": round(best_score * 100, 1),
                "title": best_hit["title"]
            }
    except Exception:
        pass
    return None

def locate_image_place(image_path: str, scene_clues: str = "", region_hint: str = "") -> dict:
    # 1. GeoTIFF CRS Header
    geo = _extract_geotiff_coords(image_path)
    if geo:
        try:
            loc = geolocator.reverse(f"{geo['lat']}, {geo['lon']}", language="en", zoom=12, timeout=5)
            addr = loc.address if loc else f"Lat {geo['lat']}, Lon {geo['lon']}"
        except Exception:
            addr = f"Lat {geo['lat']}, Lon {geo['lon']}"
        return {
            "method": "GeoTIFF CRS Projection",
            "identified_place": addr,
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "confidence": "Exact (100%)",
            "visual_clues": "Extracted directly from georeferenced GeoTIFF spatial projection."
        }

    # 2. EXIF GPS Metadata
    exif_geo = _extract_exif_coords(image_path)
    if exif_geo:
        try:
            loc = geolocator.reverse(f"{exif_geo['lat']}, {exif_geo['lon']}", language="en", zoom=12, timeout=5)
            addr = loc.address if loc else f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        except Exception:
            addr = f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        return {
            "method": "EXIF GPS Metadata",
            "identified_place": addr,
            "latitude": exif_geo["lat"],
            "longitude": exif_geo["lon"],
            "confidence": "Exact (EXIF)",
            "visual_clues": "Extracted from embedded image EXIF GPS tags."
        }

    # 3. Map Label & Coordinate OCR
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

    # 4. Custom Reference Tile Index (CLIP + ORB Keypoint Homography)
    tile_hit = _search_reference_tiles(image_path, min_score=0.68)
    if tile_hit:
        return {
            "method": "CLIP + ORB Keypoint Reference Tile Match",
            "identified_place": tile_hit["place"],
            "latitude": tile_hit["lat"],
            "longitude": tile_hit["lon"],
            "confidence": f"{tile_hit['score']}% structural match",
            "visual_clues": f"Matched indexed satellite tile via CLIP + ORB keypoints. {tile_hit['notes']}"
        }

    # 5. Live Geotagged Satellite Imagery Search (Works Even With Blank Region Hint)
    wiki_hit = _search_wikimedia_geotagged_satellite(image_path, scene_clues, region_hint=region_hint)
    if wiki_hit:
        return {
            "method": "Live Geotagged Satellite Retrieval (CLIP + ORB)",
            "identified_place": wiki_hit["place"],
            "latitude": wiki_hit["lat"],
            "longitude": wiki_hit["lon"],
            "confidence": f"{wiki_hit['score']}% visual similarity",
            "visual_clues": f"Matched geotagged satellite reference '{wiki_hit['title']}' ({scene_clues})."
        }

    return {
        "method": "Verification Gate",
        "identified_place": "Unresolved — Index This Scene Below to Lock Location",
        "latitude": None,
        "longitude": None,
        "confidence": "Low",
        "visual_clues": f"No GPS metadata or geotagged match found for ({scene_clues}). Use 'Custom Reference Tiles' to index this site."
    }
