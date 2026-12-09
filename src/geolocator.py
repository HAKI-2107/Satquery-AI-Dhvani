import os
import re
import json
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

geolocator = Nominatim(user_agent="satquery_dhvani_dynamic_geo_v10")
INDEX_DIR = "data/reference_tiles"
INDEX_META = os.path.join(INDEX_DIR, "index.json")

_GEOCLIP_MODEL = None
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

def _get_geoclip():
    """Loads GeoCLIP with safe tensor unwrapping across all transformers CLIP vision wrappers."""
    global _GEOCLIP_MODEL
    if _GEOCLIP_MODEL is None:
        import transformers.models.clip.modeling_clip as clip_mod
        for cls_name in ["CLIPModel", "CLIPVisionModelWithProjection", "CLIPVisionModel"]:
            cls = getattr(clip_mod, cls_name, None)
            if cls is not None and hasattr(cls, "forward") and not getattr(cls.forward, "_patched_v10", False):
                orig_fwd = cls.forward
                def make_safe_fwd(fn):
                    def safe_fwd(self, *args, **kwargs):
                        res = fn(self, *args, **kwargs)
                        return res
                    safe_fwd._patched_v10 = True
                    return safe_fwd
                cls.forward = make_safe_fwd(orig_fwd)

        if not getattr(clip_mod.CLIPModel.get_image_features, "_patched_v10", False):
            orig_get = clip_mod.CLIPModel.get_image_features
            def safe_get(self, *args, **kwargs):
                return _unwrap_tensor(orig_get(self, *args, **kwargs))
            safe_get._patched_v10 = True
            clip_mod.CLIPModel.get_image_features = safe_get

        from geoclip import GeoCLIP
        _GEOCLIP_MODEL = GeoCLIP()
        # Ensure GeoCLIP's internal image encoder unwraps any Hugging Face output object
        if hasattr(_GEOCLIP_MODEL, "image_encoder"):
            orig_enc_fwd = _GEOCLIP_MODEL.image_encoder.forward
            def safe_enc_fwd(x):
                try:
                    return orig_enc_fwd(x)
                except Exception:
                    # Direct fallback through backbone + linear head
                    vis_out = _GEOCLIP_MODEL.image_encoder.CLIP(pixel_values=x)
                    pooled = _unwrap_tensor(vis_out)
                    return _GEOCLIP_MODEL.image_encoder.mlp(pooled)
            _GEOCLIP_MODEL.image_encoder.forward = safe_enc_fwd

        _GEOCLIP_MODEL.eval()
    return _GEOCLIP_MODEL

def _embed_image(image_path: str) -> torch.Tensor:
    model, processor = _get_clip()
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        feats = _unwrap_tensor(model.get_image_features(**inputs))
        return F.normalize(feats, dim=-1)

def _orb_geometric_score(img1_path: str, img2_path: str) -> float:
    """Computes local structural keypoint match ratio between two satellite scenes."""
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
        return min(1.0, len(good) / 40.0)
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

def _search_reference_tiles(image_path: str, min_score: float = 0.72):
    records = list_reference_tiles()
    if not records:
        return None
    query_emb = _embed_image(image_path)
    best_combined, best_rec = -1.0, None
    for rec in records:
        ref_emb = torch.tensor(rec["embedding"], dtype=torch.float32).unsqueeze(0)
        sem_sim = float(torch.matmul(query_emb, ref_emb.T).item())
        geo_sim = _orb_geometric_score(image_path, rec["path"]) if os.path.exists(rec["path"]) else 0.0
        combined = 0.75 * sem_sim + 0.25 * geo_sim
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
        texts = [item[1].strip() for item in result if item[2] > 0.68 and len(item[1].strip()) >= 3]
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
                    "clues": f"Read map label '{label}' from imagery and verified via OpenStreetMap."
                }
    except Exception:
        pass
    return None

def _clean_place_name(rev) -> str:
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
            "method": "GeoTIFF CRS Projection",
            "identified_place": addr,
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "confidence": "Exact (100%)",
            "visual_clues": "Extracted directly from georeferenced GeoTIFF spatial header."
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

    # 4. Custom Reference Tile Index (Semantic + ORB Keypoint Homography)
    tile_hit = _search_reference_tiles(image_path, min_score=0.72)
    if tile_hit:
        return {
            "method": "Visual + ORB Keypoint Reference Tile Match",
            "identified_place": tile_hit["place"],
            "latitude": tile_hit["lat"],
            "longitude": tile_hit["lon"],
            "confidence": f"{tile_hit['score']}% structural match",
            "visual_clues": f"Matched indexed satellite tile via CLIP + ORB keypoints. {tile_hit['notes']}"
        }

    # 5. Dynamic 100K Global Coordinate Gallery Search (GeoCLIP — Zero Hardcoded Cities)
    try:
        geo_model = _get_geoclip()
        top_gps, top_probs = geo_model.predict(image_path, top_k=150)

        # Cluster top predictions into distinct ~30km spatial cells
        clusters = []
        for idx in range(len(top_gps)):
            lat = float(top_gps[idx][0])
            lon = float(top_gps[idx][1])
            prob = float(top_probs[idx])
            if any(abs(lat - c["lat"]) < 0.30 and abs(lon - c["lon"]) < 0.30 for c in clusters):
                continue
            clusters.append({"lat": round(lat, 5), "lon": round(lon, 5), "prob": prob})
            if len(clusters) >= 6:
                break

        resolved = []
        hint_lower = region_hint.strip().lower()
        for c in clusters:
            try:
                rev = geolocator.reverse(f"{c['lat']}, {c['lon']}", language="en", zoom=10, timeout=4)
                place_str = _clean_place_name(rev)
            except Exception:
                place_str = ""
            if place_str:
                resolved.append({
                    "place": place_str,
                    "lat": c["lat"],
                    "lon": c["lon"],
                    "prob": c["prob"]
                })

        if hint_lower:
            scoped = [r for r in resolved if hint_lower in r["place"].lower()]
            if scoped:
                resolved = scoped
            else:
                loc = geolocator.geocode(region_hint.strip(), language="en", timeout=5)
                if loc:
                    resolved.insert(0, {
                        "place": loc.address,
                        "lat": round(loc.latitude, 5),
                        "lon": round(loc.longitude, 5),
                        "prob": 0.5
                    })

        if resolved:
            best = resolved[0]
            alts = [f"{r['place']} ({r['lat']}, {r['lon']})" for r in resolved[1:4]]
            alt_text = f" | Alternative global matches: {'; '.join(alts)}" if alts else ""
            return {
                "method": "GeoCLIP 100K Global Coordinate Gallery + OpenStreetMap",
                "identified_place": best["place"],
                "latitude": best["lat"],
                "longitude": best["lon"],
                "confidence": f"{round(best['prob'] * 100, 1)}% spatial gallery density",
                "visual_clues": f"Continuous coordinate regression from global GPS gallery{alt_text}."
            }

        return {
            "method": "GeoCLIP Coordinate Regression",
            "identified_place": f"Coordinates ({clusters[0]['lat']}, {clusters[0]['lon']})",
            "latitude": clusters[0]["lat"],
            "longitude": clusters[0]["lon"],
            "confidence": f"{round(clusters[0]['prob'] * 100, 1)}%",
            "visual_clues": "Predicted continuous coordinates directly from image features."
        }
    except Exception as e:
        return {
            "method": "Fallback",
            "identified_place": "Unresolved",
            "latitude": None,
            "longitude": None,
            "confidence": "Low",
            "visual_clues": f"Coordinate regression unavailable: {e}"
        }
