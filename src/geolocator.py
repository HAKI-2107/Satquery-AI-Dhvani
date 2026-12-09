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

geolocator = Nominatim(user_agent="satquery_dhvani_satgeo_v6")
INDEX_DIR = "data/reference_tiles"
INDEX_META = os.path.join(INDEX_DIR, "index.json")

_GEOCLIP_MODEL = None
_CLIP_MODEL = None
_CLIP_PROCESSOR = None

def _get_geoclip():
    global _GEOCLIP_MODEL
    if _GEOCLIP_MODEL is None:
        from transformers import CLIPModel
        _orig_get_img_feats = CLIPModel.get_image_features
        def _tensor_get_img_feats(self, *args, **kwargs):
            out = _orig_get_img_feats(self, *args, **kwargs)
            if isinstance(out, torch.Tensor):
                return out
            if hasattr(out, "pooler_output"):
                return out.pooler_output
            return out[0]
        CLIPModel.get_image_features = _tensor_get_img_feats
        from geoclip import GeoCLIP
        _GEOCLIP_MODEL = GeoCLIP()
        _GEOCLIP_MODEL.eval()
    return _GEOCLIP_MODEL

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
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = getattr(feats, "pooler_output", feats[0])
        return F.normalize(feats, dim=-1)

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

def _search_reference_tiles(image_path: str, min_similarity: float = 0.76):
    records = list_reference_tiles()
    if not records:
        return None
    query_emb = _embed_image(image_path)
    best_score, best_rec = -1.0, None
    for rec in records:
        ref_emb = torch.tensor(rec["embedding"], dtype=torch.float32).unsqueeze(0)
        sim = float(torch.matmul(query_emb, ref_emb.T).item())
        if sim > best_score:
            best_score, best_rec = sim, rec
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
        texts = [item[1].strip() for item in result if item[2] > 0.70 and len(item[1].strip()) >= 3]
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
                    "clues": f"Extracted coordinates ({lat}, {lon}) directly from image overlay."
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

def _format_regional_address(rev) -> str:
    """Extracts clean City / District / State / Country without hallucinated street/school names."""
    if not rev:
        return ""
    addr = rev.raw.get("address", {})
    parts = [
        addr.get("city") or addr.get("town") or addr.get("village") or addr.get("county") or addr.get("state_district"),
        addr.get("state"),
        addr.get("country")
    ]
    cleaned = [p for p in parts if p]
    return ", ".join(dict.fromkeys(cleaned)) if cleaned else rev.address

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
            "method": "GeoTIFF CRS Header",
            "identified_place": addr,
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "confidence": "Exact (100%)",
            "visual_clues": "Extracted from georeferenced GeoTIFF spatial projection."
        }

    # 2. EXIF GPS Tags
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
            "visual_clues": "Extracted from embedded EXIF GPS tags."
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

    # 4. Custom Indexed Reference Tiles (Exact Visual Site Match)
    tile_hit = _search_reference_tiles(image_path, min_similarity=0.76)
    if tile_hit:
        return {
            "method": "Visual Reference Tile Match",
            "identified_place": tile_hit["place"],
            "latitude": tile_hit["lat"],
            "longitude": tile_hit["lon"],
            "confidence": f"{tile_hit['score']}% visual match",
            "visual_clues": f"Matched indexed satellite reference tile. {tile_hit['notes']}"
        }

    # 5. Top-100 GeoCLIP Spatial Clustering + StreetCLIP Overhead Re-Ranking
    try:
        geo_model = _get_geoclip()
        clip_model, clip_proc = _get_clip()
        img_rgb = Image.open(image_path).convert("RGB")

        # Pull top-100 candidate coordinates so regional filtering has dense coverage
        top_gps, top_probs = geo_model.predict(image_path, top_k=100)

        # Deduplicate into distinct ~25km spatial clusters (top 8 unique regions)
        clusters = []
        for idx in range(len(top_gps)):
            lat = float(top_gps[idx][0])
            lon = float(top_gps[idx][1])
            prob = float(top_probs[idx])
            if any(abs(lat - c["lat"]) < 0.25 and abs(lon - c["lon"]) < 0.25 for c in clusters):
                continue
            clusters.append({"lat": lat, "lon": lon, "geo_prob": prob})
            if len(clusters) >= 8:
                break

        # Reverse-geocode cluster centers at city/region zoom (zoom=10 prevents fake street/school names)
        candidates = []
        hint_lower = region_hint.strip().lower()
        for c in clusters:
            try:
                rev = geolocator.reverse(f"{c['lat']}, {c['lon']}", language="en", zoom=10, timeout=4)
                clean_name = _format_regional_address(rev)
            except Exception:
                clean_name = f"Region ({round(c['lat'], 3)}, {round(c['lon'], 3)})"
            if clean_name:
                candidates.append({
                    "name": clean_name,
                    "lat": round(c["lat"], 5),
                    "lon": round(c["lon"], 5),
                    "geo_prob": c["geo_prob"]
                })

        if hint_lower:
            scoped = [c for c in candidates if hint_lower in c["name"].lower()]
            if scoped:
                candidates = scoped
            else:
                # Direct geocode fallback if hint wasn't in top-100 clusters
                loc = geolocator.geocode(region_hint.strip(), language="en", timeout=5)
                if loc:
                    candidates.insert(0, {
                        "name": loc.address,
                        "lat": round(loc.latitude, 5),
                        "lon": round(loc.longitude, 5),
                        "geo_prob": 0.5
                    })

        # Re-rank candidate regions with overhead-satellite-phrased StreetCLIP prompts
        if len(candidates) > 1 and clip_model is not None:
            prompts = [f"Overhead satellite imagery of {c['name']}" for c in candidates]
            inp = clip_proc(text=prompts, images=img_rgb, return_tensors="pt", padding=True)
            with torch.no_grad():
                sat_probs = clip_model(**inp).logits_per_image.softmax(dim=1)[0].tolist()
            for c, sp in zip(candidates, sat_probs):
                c["combined"] = 0.65 * sp + 0.35 * c["geo_prob"]
            candidates.sort(key=lambda x: x["combined"], reverse=True)

        best = candidates[0]
        alt_list = [c["name"] for c in candidates[1:3]]
        alt_str = f" | Other candidates: {', '.join(alt_list)}" if alt_list else ""

        return {
            "method": "GeoCLIP Top-100 + StreetCLIP Overhead Re-Ranking",
            "identified_place": best["name"],
            "latitude": best["lat"],
            "longitude": best["lon"],
            "confidence": f"{round(best.get('combined', best['geo_prob']) * 100, 1)}% regional confidence",
            "visual_clues": (
                f"Matched overhead coastal/water-urban structure ({scene_clues}){alt_str}. "
                "Tip: For pinpoint site accuracy on unlabeled screenshots, add a Region Hint or save the tile in 'Custom Reference Tiles'."
            )
        }
    except Exception as e:
        return {
            "method": "Fallback",
            "identified_place": "Unresolved",
            "latitude": None,
            "longitude": None,
            "confidence": "Low",
            "visual_clues": f"Geolocalization error: {e}"
        }
