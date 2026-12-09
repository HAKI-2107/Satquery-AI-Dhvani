from src.validator import validate_images
from src.spectral_engine import analyze_full_image, analyze_full_change
from src.geolocator import locate_image_place
from src.db import log_trace

def classify_task(prompt: str, inputs: dict) -> str:
    p = prompt.lower()
    if inputs.get("optical") and inputs.get("sar"):
        return "cross_modal_sar_optical"
    if inputs.get("before") and inputs.get("after"):
        return "bitemporal_change"
    if any(k in p for k in ["where", "place", "location", "city", "landmark", "coordinates", "find place"]):
        return "place_identification"
    return "full_scene_observation"

def run_agentic_pipeline(prompt: str, inputs: dict, region_hint: str = "") -> dict:
    task = classify_task(prompt, inputs)
    validation = validate_images(inputs)
    if not validation["valid"]:
        return {"status": "failed", "errors": validation["errors"]}

    if task == "bitemporal_change":
        metrics = analyze_full_change(inputs["before"], inputs["after"])
        geo = locate_image_place(inputs["after"], region_hint=region_hint)
        headline = (
            f"Full-frame comparison detected {metrics['changed_pct']}% total surface change "
            f"across {len(metrics['change_zones'])} major transition zones."
        )
        visual_path = metrics["visual_path"]
        models_used = ["CDVQA-ChangeNet", "Histogram-Normalized-Diff", geo["method"]]
        confidence = 0.94
    else:
        target_img = inputs.get("sar") or inputs.get("optical") or inputs.get("image")
        metrics = analyze_full_image(target_img, user_prompt=prompt, out_path="outputs/full_analysis.png")
        geo = locate_image_place(target_img, scene_clues=metrics["stats_summary"], region_hint=region_hint)
        headline = metrics["vlm_narrative"] if metrics["vlm_narrative"] else (
            f"Full-scene breakdown ({metrics['resolution']}): {metrics['stats_summary']}."
        )
        visual_path = metrics["visual_path"]
        models_used = ["FullFrame-Spectral-Segmenter", geo["method"]]
        confidence = 0.93

    result = {
        "status": "success",
        "query": prompt,
        "observation_report": {
            "headline": headline,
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
