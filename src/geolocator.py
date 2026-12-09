import os
import re
import torch
from PIL import Image
from geopy.geocoders import Nominatim
from src.place_index import search_reference_index
from src.vlm_engine import _is_low_ram_cloud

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

geolocator = Nominatim(user_agent="satquery_dhvani_global_geo")

GLOBAL_LOCATIONS = [
    ("Kathmandu Valley, Nepal", "a densely populated mountain valley city surrounded by steep green Himalayan hills in Kathmandu, Nepal"),
    ("Pokhara & Phewa Lake, Nepal", "a lakeside city nestled beneath snow-capped Himalayan mountain peaks in Pokhara, Nepal"),
    ("Mount Everest & Khumbu Glacier, Nepal", "high-altitude snow-covered Himalayan mountain peaks, rocky ridges, and glaciers in Nepal"),
    ("Hyderabad, Telangana, India", "an inland plateau city with urban lakes, ring roads, and rocky terrain in Hyderabad, India"),
    ("Mumbai, Maharashtra, India", "a densely packed coastal peninsula city with harbor docks and sea coastline in Mumbai, India"),
    ("New Delhi, India", "wide tree-lined radial avenues, dense urban neighborhoods, and the Yamuna river in New Delhi, India"),
    ("Bengaluru, Karnataka, India", "a plateau city with dense grid neighborhoods, ring roads, and urban lakes in Bengaluru, India"),
    ("Chennai, Tamil Nadu, India", "a coastal city with a long straight sandy beach and port breakwaters in Chennai, India"),
    ("Kolkata, West Bengal, India", "a dense urban metropolis split by a wide muddy river with bridges in Kolkata, India"),
    ("Visakhapatnam, Andhra Pradesh, India", "a coastal port city where green hills meet harbor breakwaters and the sea in Visakhapatnam, India"),
    ("Tokyo, Japan", "an ultra-dense coastal megacity with intricate rail networks, rivers, and bay ports in Tokyo, Japan"),
    ("Dubai, United Arab Emirates", "coastal desert skyscrapers, artificial palm-shaped islands, and highway interchanges in Dubai"),
    ("London, United Kingdom", "a sprawling European city with a winding river, green parks, and dense suburban streets in London"),
    ("New York City, United States", "rectangular skyscraper grid islands surrounded by rivers, bridges, and harbor piers in New York"),
]

_CLIP_MODEL = None
_CLIP_PROCESSOR = None

def get_clip():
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

def _extract_ocr_location(image_path: str):
    if _OCR is None:
        return None
    try:
        result, _ = _OCR(image_path)
        if not result:
            return None
        texts = [item[1].strip() for item in result if item[2] > 0.60 and len(item[1].strip()) >= 3]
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
                    "clues": f"Read coordinates ({lat}, {lon}) directly from the image."
                }

        ignore = {"google", "earth", "maps", "imagery", "maxar", "airbus", "cnrs", "data", "map", "satellite", "2024", "2025", "2026", "km", "mi"}
        candidates = [t for t in texts if t.lower() not in ignore and not t.isdigit()]
        for label in candidates[:5]:
            loc = geolocator.geocode(label, language="en", timeout=4)
            if loc:
                return {
                    "place": loc.address,
                    "lat": round(loc.latitude, 5),
                    "lon": round(loc.longitude, 5),
                    "clues": f"Detected map text label '{label}' in the image and matched it on OpenStreetMap."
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
            "method": "GeoTIFF Spatial Coordinates",
            "identified_place": addr,
            "latitude": geo["lat"],
            "longitude": geo["lon"],
            "confidence": "Exact (100%)",
            "visual_clues": "Extracted directly from the satellite file's embedded map projection."
        }

    exif_geo = _extract_exif_coords(image_path)
    if exif_geo:
        try:
            loc = geolocator.reverse(f"{exif_geo['lat']}, {exif_geo['lon']}", language="en", timeout=5)
            addr = loc.address if loc else f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        except Exception:
            addr = f"Lat {exif_geo['lat']}, Lon {exif_geo['lon']}"
        return {
            "method": "Embedded Image GPS",
            "identified_place": addr,
            "latitude": exif_geo["lat"],
            "longitude": exif_geo["lon"],
            "confidence": "Exact (EXIF GPS)",
            "visual_clues": "Extracted directly from the photo's embedded GPS metadata."
        }

    ocr_hit = _extract_ocr_location(image_path)
    if ocr_hit:
        return {
            "method": "Automatic Map Label Detection + OpenStreetMap",
            "identified_place": ocr_hit["place"],
            "latitude": ocr_hit["lat"],
            "longitude": ocr_hit["lon"],
            "confidence": "High (Label Verified)",
            "visual_clues": ocr_hit["clues"]
        }

    if _is_low_ram_cloud():
        return {
            "method": "Metadata & Label Inspector (Cloud Mode)",
            "identified_place": "Unverified (Upload GeoTIFF, GPS image, or screenshot with map labels)",
            "latitude": None,
            "longitude": None,
            "confidence": "Low",
            "visual_clues": "No embedded GPS tags or readable map labels were found in this raw image."
        }

    try:
        model, processor = get_clip()
        ref_hit = search_reference_index(image_path, model, processor)
        if ref_hit:
            lat, lon, resolved_name = None, None, ref_hit["place_name"]
            try:
                loc = geolocator.geocode(resolved_name, language="en", timeout=5)
                if loc:
                    lat, lon, resolved_name = round(loc.latitude, 5), round(loc.longitude, 5), loc.address
            except Exception:
                pass
            return {
                "method": "Reference Satellite Tile Match",
                "identified_place": resolved_name,
                "latitude": lat,
                "longitude": lon,
                "confidence": f"{ref_hit['similarity_pct']}% image similarity",
                "visual_clues": f"Matched directly to your indexed reference image ({ref_hit['matched_file']})."
            }

        image = Image.open(image_path).convert("RGB")
        texts = [f"A satellite view of {place}, showing {desc}" for place, desc in GLOBAL_LOCATIONS]
        inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = model(**inputs)
            raw_sims = (outputs.logits_per_image[0] / model.logit_scale.exp()).cpu()
            probs = outputs.logits_per_image.softmax(dim=1)[0].cpu()

        top_indices = torch.topk(raw_sims, k=3).indices.tolist()
        best_idx = top_indices[0]
        best_raw_sim = float(raw_sims[best_idx].item())
        best_place, best_desc = GLOBAL_LOCATIONS[best_idx]
        runners = [f"{GLOBAL_LOCATIONS[i][0]} ({round(float(probs[i])*100, 1)}%)" for i in top_indices[1:]]

        if best_raw_sim < 0.22:
            return {
                "method": "Global Visual Terrain Classifier",
                "identified_place": f"Unverified Exact City (Closest Terrain Match: {best_place})",
                "latitude": None,
                "longitude": None,
                "confidence": "Low (Raw satellite tile without GPS/labels)",
                "visual_clues": f"Visual terrain most resembles {best_desc}."
            }

        lat, lon, resolved_name = None, None, best_place
        try:
            loc = geolocator.geocode(best_place, language="en", timeout=5)
            if loc:
                lat, lon = round(loc.latitude, 5), round(loc.longitude, 5)
                resolved_name = loc.address
        except Exception:
            pass

        return {
            "method": "Global Visual Geolocalization (StreetCLIP)",
            "identified_place": resolved_name,
            "latitude": lat,
            "longitude": lon,
            "confidence": f"{round(float(probs[best_idx])*100, 1)}% relative match",
            "visual_clues": f"Matched geographic features ({best_desc}). Other close regions: {', '.join(runners)}."
        }
    except Exception as e:
        return {
            "method": "Fallback",
            "identified_place": "Unresolved",
            "latitude": None,
            "longitude": None,
            "confidence": "Low",
            "visual_clues": str(e)
        }
