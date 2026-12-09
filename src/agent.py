from geopy.geocoders import Nominatim
from src.validator import validate_images
from src.spectral_engine import analyze_full_image, analyze_full_change
from src.geolocator import locate_image_place
from src.narrator import narrate_observation, narrate_change
from src.vlm_engine import analyze_scene_and_geolocate_vlm, describe_bitemporal_vlm, MODEL_ID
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

def _enrich_with_world_db(geo: dict, candidate_names: list[str] = None) -> dict:
    """Enriches location output with offline Worldwide Gazetteer facts + ranked leads."""
    leads = []
    primary_db_hit = None

    if candidate_names:
        for rank, cand in enumerate(candidate_names[:3], start=1):
            hit = search_world_place(cand)
            if hit:
                if primary_db_hit is None:
                    primary_db_hit = hit
                leads.append({
                    "Rank": f"#{rank}",
                    "Place": f"{hit['name']}, {hit['country_name']}",
                    "Coordinates": f"{hit['latitude']}, {hit['longitude']}",
                    "Population": f"{hit['population']:,}",
                    "Timezone": hit["timezone"]
                })
            else:
                leads.append({
                    "Rank": f"#{rank}",
                    "Place": cand,
                    "Coordinates": "—",
                    "Population": "—",
                    "Timezone": "—"
                })

    if primary_db_hit and (geo.get("latitude") is None or "Unverified" in geo.get("identified_place", "")):
        geo["identified_place"] = f"{primary_db_hit['name']}, {primary_db_hit['country_name']}"
        geo["latitude"] = primary_db_hit["latitude"]
        geo["longitude"] = primary_db_hit["longitude"]

    if geo.get("latitude") is not None and geo.get("longitude") is not None:
        nearby = find_nearby_places(geo["latitude"], geo["longitude"], limit=4)
        geo["nearby_cities"] = [
            f"{n['name']}, {n['country_name']} ({n['distance_km']} km away, pop. {n['population']:,})"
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
        geo = _enrich_with_world_db(geo)
        story = narrate_change(metrics, geo)
        vlm_change_text = describe_bitemporal_vlm(inputs["before"], inputs["after"], prompt)
        if vlm_change_text:
            story["paragraph"] = vlm_change_text
        visual_path = metrics["visual_path"]
        models_used = [MODEL_ID, "CDVQA-ChangeNet", "WorldPlaces-Gazetteer-DB"]
        confidence = 0.95
    else:
        target_img = inputs.get("sar") or inputs.get("optical") or inputs.get("image")
        metrics = analyze_full_image(target_img, user_prompt=prompt, out_path="outputs/full_analysis.png")
        geo = locate_image_place(target_img, scene_clues=metrics["stats_summary"])
        story = narrate_observation(metrics, geo)

        # Run local Qwen2.5-VL for multi-sentence landmark narration & Raven-style visual leads
        vlm_res = analyze_scene_and_geolocate_vlm(target_img, prompt, gis_context=metrics["stats_summary"])
        vlm_cands = []
        if vlm_res["status"] == "ok":
            if vlm_res["narrative"]:
                story["paragraph"] = vlm_res["narrative"]
            vlm_cands = vlm_res.get("candidates", [])

            # If metadata/OCR didn't already lock an exact GPS fix, use Qwen2.5-VL + World Gazetteer
            if vlm_cands and "Exact" not in geo.get("confidence", "") and "Label Verified" not in geo.get("confidence", ""):
                top_cand = vlm_cands[0]
                db_hit = search_world_place(top_cand)
                lat, lon, full_name = None, None, top_cand
                if db_hit:
                    lat, lon = db_hit["latitude"], db_hit["longitude"]
                    full_name = f"{db_hit['name']}, {db_hit['country_name']}"
                else:
                    try:
                        loc = _GEO.geocode(top_cand, language="en", timeout=5)
                        if loc:
                            lat, lon, full_name = round(loc.latitude, 5), round(loc.longitude, 5), loc.address
                    except Exception:
                        pass

                geo = {
                    "method": f"Local VLM ({MODEL_ID}) + World Gazetteer DB",
                    "identified_place": full_name,
                    "latitude": lat,
                    "longitude": lon,
                    "confidence": vlm_res.get("confidence_tier", "Regional Match"),
                    "visual_clues": vlm_res.get("visual_evidence") or f"Visual cues matched {top_cand}."
                }

        geo = _enrich_with_world_db(geo, candidate_names=vlm_cands)
        visual_path = metrics["visual_path"]
        models_used = [MODEL_ID, "FullFrame-Spectral-Segmenter", "WorldPlaces-Gazetteer-DB"]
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
