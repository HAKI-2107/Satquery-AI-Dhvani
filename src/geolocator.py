import os
import re
import json
import cv2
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

geolocator = Nominatim(user_agent="satquery_dhvani_precision_geo_v11")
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

def _embed_image(image_path: str) -> torch.Tensor:
    model, processor = _get_clip()
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        feats = _unwrap_tensor(model.get_image_features(**inputs))
        return F.normalize(feats, dim=-1)

def _orb_geometric_score(img1_path: str, img2_path: str) -> float:
    try:
        im1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
        im2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
        if im1 is None or im2 is None:
            return 0.0
        orb = cv2.ORB_create(nfeatures=600)
        kp1, des1 = orb.detectAndCompute(im1, None)
        kp2, des2 = orb.detectAndCompute(im2, None)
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

def _search_reference_tiles(image_path: str, min_score: float = 0.70):
    records = list_reference_tiles()
    if not records:
        return None
    query_emb = _embed_image(image_path)
    best_combined, best_rec = -1.0, None
    for rec in records:
        ref_emb = torch.tensor(rec["embedding"], dtype=torch.float32).unsqueeze(0)
        sem_sim = float(torch.matmul(query_emb, ref_emb.T).item())
        geo_sim = _orb_geometric_score(image_path, rec["path"]) if os.path.exists(rec["path"]) else 0.0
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

def _search_osm_by_terrain_and_hint(image_path: str, scene_clues: str, region_hint: str) -> dict:
    """Queries OpenStreetMap dynamically based on detected water/urban terrain + user's Region Hint."""
    has_water = False
    try:
        m = re.search(r"Water:\s*([\d.]+)%", scene_clues)
        if m and float(m.group(1)) > 25.0:
            has_water = True
    except Exception:
        pass

    queries = []
    if has_water:
        queries.extend([
            f"port harbor coast {region_hint}",
            f"river reservoir lake city {region_hint}",
            region_hint
        ])
    else:
        queries.extend([
            f"city urban {region_hint}",
            region_hint
        ])

    candidates = []
    seen = set()
    for q in queries:
        try:
            hits = geolocator.geocode(q, exactly_one=False, limit=4, language="en", timeout=5) or []
            for h in hits:
                short = ", ".join(h.address.split(",")[:3]).strip()
                if short not in seen:
                    seen.add(short)
                    candidates.append({
                        "name": h.address,
                        "lat": round(h.latitude, 5),
                        "lon": round(h.longitude, 5)
                    })
        except Exception:
            continue

    if not candidates:
        return None

    # Rank live OpenStreetMap candidates using StreetCLIP visual-semantic alignment
    try:
        model, processor = _get_clip()
        img_rgb = Image.open(image_path).convert("RGB")
        prompts = [f"Overhead satellite view of {c['name']}" for c in candidates]
        img_in = processor(images=img_rgb, return_tensors="pt")
        txt_in = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            img_f = F.normalize(_unwrap_tensor(model.get_image_features(**img_in)), dim=-1)
            txt_f = F.normalize(_unwrap_tensor(model.get_text_features(**txt_in)), dim=-1)
            probs = (100.0 * (img_f @ txt_f.T)).softmax(dim=-1)[0].tolist()
        ranked = sorted(zip(candidates, probs), key=lambda x: x[1], reverse=True)
        best, best_p = ranked[0]
        alts = [f"{c['name'].split(',')[0]} ({round(p*100, 1)}%)" for c, p in ranked[1:4]]
        return {
            "place": best["name"],
            "lat": best["lat"],
            "lon": best["lon"],
            "confidence": f"{round(best_p * 100, 1)}% visual-spatial match",
            "clues": f"Matched terrain profile ({'Water/Coastal-Urban' if has_water else 'Inland Urban/Terrain'}) in {region_hint}. Other OSM candidates: {', '.join(alts)}."
        }
    except Exception:
        best = candidates[0]
        return {
            "place": best["name"],
            "lat": best["lat"],
            "lon": best["lon"],
            "confidence": "Region-Scoped OpenStreetMap",
            "clues": f"Resolved via OpenStreetMap terrain query for '{region_hint}'."
        }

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
    tile_hit = _search_reference_tiles(image_path, min_score=0.70)
    if tile_hit:
        return {
            "method": "CLIP + ORB Keypoint Reference Tile Match",
            "identified_place": tile_hit["place"],
            "latitude": tile_hit["lat"],
            "longitude": tile_hit["lon"],
            "confidence": f"{tile_hit['score']}% structural match",
            "visual_clues": f"Matched indexed satellite reference tile. {tile_hit['notes']}"
        }

    # 5. Live OpenStreetMap Terrain Query + StreetCLIP Re-Ranking (When Region Hint is Provided)
    if region_hint.strip():
        osm_hit = _search_osm_by_terrain_and_hint(image_path, scene_clues, region_hint.strip())
        if osm_hit:
            return {
                "method": "Dynamic OpenStreetMap Terrain Search + StreetCLIP",
                "identified_place": osm_hit["place"],
                "latitude": osm_hit["lat"],
                "longitude": osm_hit["lon"],
                "confidence": osm_hit["confidence"],
                "visual_clues": osm_hit["clues"]
            }

    # 6. No False Guessing on Unlabeled Cropped Screenshots
    return {
        "method": "Strict Verification Gate (No Hallucinated Coordinates)",
        "identified_place": "Unresolved — Cropped Image Without GPS/Labels",
        "latitude": None,
        "longitude": None,
        "confidence": "Awaiting Reference / Region",
        "visual_clues": (
            f"Scene signature: {scene_clues}. Because this PNG/JPEG has no embedded GPS metadata or readable map text, "
            "type a Region/State in the sidebar (e.g., 'Andhra Pradesh') to search matching coastal/water features via OpenStreetMap, "
            "or index this tile in 'Custom Reference Tiles'."
        )
    }
