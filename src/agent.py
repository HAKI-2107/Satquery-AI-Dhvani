from geopy.geocoders import Nominatim
from src.validator import validate_images
from src.spectral_engine import analyze_full_image, analyze_full_change
from src.geolocator import locate_image_place
from src.narrator import narrate_observation, narrate_change
from src.vlm_engine import analyze_scene_and_geolocate_vlm, describe_bitemporal_vlm
from src.world_db import search_world_place, find_nearby_places
from src.db import log_trace

_GEO = Nominatim(user_agent="satquery_dhvani_world_intel")

def classify_task(prompt: str, inputs: dict) -> str:
    p = prompt.lower()
    if inputs.get("optical") and inputs.get("sar"):
        return "cross_modal_sar_optical"
    if inputs.get("before") and inputs.get("after"):
        return "bitemporal_change"
    if any(k in p for k in ["where", "place", "location", "city", "landmark", "coordinates", "find place"]):
        return "place_identification"
    return "full_scene_observation"

def _resolve_place_coords(place_str: str):
    """Resolves any landmark or city via OpenStreetMap first, then offline Worldwide Gazetteer."""
    try:
        loc = _GEO.geocode(place_str, language="en", timeout=5)
        if loc:
            return round(loc.latitude, 5), round(loc.longitude, 5), loc.address
    except Exception:
        pass
    db_hit = search_world_place(place_str)
    if db_hit:
        return db_hit["latitude"], db_hit["longitude"], f"{db_hit['name']}, {db_hit['country_name']}"
    return None, None, place_str

def _enrich_with_world_db(geo: dict, candidate_names: list[str] = None) -> dict:
    leads = []
    if candidate_names:
        for rank, cand in enumerate(candidate_names[:3], start=1):
            hit = search_world_place(cand)
            if hit:
                leads.append({
                    "Rank": f"#{rank}",
                    "Place": f"{hit['name']}, {hit['country_name']}",
                    "Coordinates": f"{hit['latitude']}, {hit['longitude']}",
                    "Population": f"{hit['population']:,}",
                    "Timezone": hit["timezone"]
                })
            else:
                lat, lon, addr = _resolve_place_coords(cand)
                leads.append({
                    "Rank": f"#{rank}",
                    "Place": addr,
                    "Coordinates": f"{lat}, {lon}" if lat is not None else "—",
                    "Population": "—",
                    "Timezone": "—"
                })

    if geo.get("latitude") is not None and geo.get("longitude") is not None:
        nearby = find_nearby_places(geo["latitude"], geo["longitude"], limit=4)
        geo["nearby_cities"] = [
            f"{n['name']}, {n['country_name']} ({n['distance_km']} km away)"
            for n in nearby
        ]
    else:
        geo["nearby_cities"] = []

    geo["ranked_leads"] = leads
    return geo

def run_agentic_pipeline(prompt: str, inputs: dict) -> dict:
    task = classify_task(prompt, inputs)
    validation = validate_images(inputs)
    if not validation["valid"]:
        return {"status": "failed", "errors": validation["errors"]}

    if task == "bitemporal_change":
        metrics = analyze_full_change(inputs["before"], inputs["after"])
        geo = locate_image_place(inputs["after"])
        story = narrate_change(metrics, geo)
        vlm_change_text = describe_bitemporal_vlm(inputs["before"], inputs["after"], prompt)
        if vlm_change_text:
            story["paragraph"] = vlm_change_text
        geo = _enrich_with_world_db(geo)
        visual_path = metrics["visual_path"]
        models_used = ["Vision-Language-Engine", "Change-Detector", "WorldPlaces-DB"]
        confidence = 0.95
    else:
        target_img = inputs.get("sar") or inputs.get("optical") or inputs.get("image")
        metrics = analyze_full_image(target_img, user_prompt=prompt, out_path="outputs/full_analysis.png")
        geo = locate_image_place(target_img, scene_clues=metrics["stats_summary"])
        story = narrate_observation(metrics, geo)

        vlm_res = analyze_scene_and_geolocate_vlm(target_img, prompt, gis_context=metrics["stats_summary"])
        vlm_cands = []

        if vlm_res["status"] == "ok":
            if vlm_res["narrative"]:
                story["paragraph"] = vlm_res["narrative"]
            vlm_cands = vlm_res.get("candidates", [])

            if vlm_cands and "Exact" not in geo.get("confidence", "") and "Label Verified" not in geo.get("confidence", ""):
                top_cand = vlm_cands[0]
                lat, lon, full_name = _resolve_place_coords(top_cand)
                geo = {
                    "method": f"{vlm_res['engine']} + World Places DB",
                    "identified_place": full_name,
                    "latitude": lat,
                    "longitude": lon,
                    "confidence": vlm_res.get("confidence_tier", "Visual Match"),
                    "visual_clues": vlm_res.get("visual_evidence") or f"Visual clues matched {top_cand}."
                }
        elif vlm_res["status"] == "no_vlm":
            story["paragraph"] = (
                story["paragraph"]
                + " (Note: Cloud Vision API key is not configured yet—add HF_TOKEN or GEMINI_API_KEY in Streamlit App Secrets for full landmark & place recognition on raw images.)"
            )

        geo = _enrich_with_world_db(geo, candidate_names=vlm_cands)
        visual_path = metrics["visual_path"]
        models_used = [vlm_res.get("engine", "Vision-Engine"), "Spectral-Segmenter", "WorldPlaces-DB"]
        confidence = 0.95

    result = {
        "status": "success",
        "query": prompt,
        "observation_report": {
            "headline": story["paragraph"],
            "takeaways": story["takeaways"],
            "geolocation": geo,
            "metrics": metrics,
            "visual_evidence": visual_path
        },
        "auditable_trace": {
            "selected_task": task,
            "validated_inputs": validation["images"],
            "selected_models": models_used,
            "confidence_score": confidence
        }
    }
    log_trace(result)
    return result
