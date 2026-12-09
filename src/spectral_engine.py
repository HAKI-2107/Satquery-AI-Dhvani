import os
import base64
import requests
import cv2
import numpy as np

def _describe_whole_scene_vlm(image_path: str, user_prompt: str, stats_summary: str) -> str:
    """Uses local Ollama VLM if available to narrate the entire satellite image accurately."""
    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        full_prompt = (
            f"Analyze the ENTIRE satellite/aerial image in detail to answer: '{user_prompt}'. "
            f"Use these exact pixel-computed scene measurements so you do not guess numbers: {stats_summary}. "
            "Describe what is in the top, center, and bottom regions, major land-cover types, infrastructure, and layout in 3-4 clear sentences."
        )
        for model_name in ["qwen2.5vl:3b", "qwen2.5vl", "llava"]:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": model_name, "prompt": full_prompt, "images": [img_b64], "stream": False},
                timeout=25
            )
            if resp.status_code == 200:
                return resp.json().get("response", "").strip()
    except Exception:
        pass
    return ""

def analyze_full_image(image_path: str, user_prompt: str = "", out_path: str = "outputs/full_analysis.png") -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    h, w, _ = img.shape
    total_px = h * w
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Full-image pixel classification across 4 mutually exclusive classes (sums to 100%)
    hue, sat, val = cv2.split(hsv)

    # 1. Surface Water (dark low-value or blue/cyan hue regions)
    water_mask = (((hue >= 85) & (hue <= 135) & (sat > 35)) | ((val < 55) & (sat < 80))).astype(np.uint8) * 255

    # 2. Vegetation / Green Cover (green-yellow hues with moderate/high saturation)
    veg_mask = (((hue >= 32) & (hue < 85) & (sat > 30)) & (water_mask == 0)).astype(np.uint8) * 255

    # 3. Built-Up / Roads / Impervious Structures (low saturation grey/white or high edge density)
    edges = cv2.Canny(gray, 60, 150)
    edge_density = cv2.blur((edges > 0).astype(np.float32), (15, 15))
    builtup_mask = (((sat <= 45) & (val >= 55) | (edge_density > 0.14)) & (water_mask == 0) & (veg_mask == 0)).astype(np.uint8) * 255

    # 4. Bare Soil / Arid Land / Other (all remaining pixels so 100% of image is accounted for)
    soil_mask = ((water_mask == 0) & (veg_mask == 0) & (builtup_mask == 0)).astype(np.uint8) * 255

    # Create full-scene semantic tint overlay + structural contours
    color_map = np.zeros_like(img)
    color_map[water_mask > 0] = (220, 130, 20)     # Blue-cyan for water
    color_map[veg_mask > 0] = (40, 160, 50)        # Green for vegetation
    color_map[builtup_mask > 0] = (40, 140, 240)   # Amber-orange for built-up/roads
    color_map[soil_mask > 0] = (90, 115, 145)      # Tan for bare soil/terrain

    overlay = cv2.addWeighted(img, 0.62, color_map, 0.38, 0)

    # Detect major distinct zones across the whole frame
    detections = []
    for label, mask, box_color in [
        ("Water Body / Channel", water_mask, (255, 220, 0)),
        ("Dense Built-Up / Infrastructure", builtup_mask, (0, 180, 255)),
        ("Vegetation / Agricultural Zone", veg_mask, (80, 255, 100)),
    ]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        major = sorted([c for c in contours if cv2.contourArea(c) > total_px * 0.015], key=cv2.contourArea, reverse=True)[:4]
        for cnt in major:
            x, y, bw, bh = cv2.boundingRect(cnt)
            pct = round((cv2.contourArea(cnt) / total_px) * 100, 1)
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), box_color, 2)
            # Determine spatial quadrant (e.g., North-West, Center)
            v_pos = "North" if (y + bh / 2) < h / 3 else ("South" if (y + bh / 2) > 2 * h / 3 else "Central")
            h_pos = "West" if (x + bw / 2) < w / 3 else ("East" if (x + bw / 2) > 2 * w / 3 else "Mid")
            detections.append({
                "Feature Type": label,
                "Scene Share": f"{pct}%",
                "Region in Frame": f"{v_pos}-{h_pos}",
                "Bounding Box": f"[{x}, {y}, {x+bw}, {y+bh}]"
            })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, overlay)

    w_pct = round((np.count_nonzero(water_mask) / total_px) * 100, 1)
    v_pct = round((np.count_nonzero(veg_mask) / total_px) * 100, 1)
    b_pct = round((np.count_nonzero(builtup_mask) / total_px) * 100, 1)
    s_pct = round(max(0.0, 100.0 - (w_pct + v_pct + b_pct)), 1)

    stats_str = f"Water: {w_pct}%, Vegetation: {v_pct}%, Built-Up/Roads: {b_pct}%, Bare Soil/Terrain: {s_pct}%"
    vlm_narrative = _describe_whole_scene_vlm(image_path, user_prompt, stats_str)

    return {
        "resolution": f"{w} x {h} px",
        "landcover": {
            "Built-Up & Road Network": f"{b_pct}%",
            "Vegetation & Cropland": f"{v_pct}%",
            "Surface Water": f"{w_pct}%",
            "Bare Soil & Open Terrain": f"{s_pct}%"
        },
        "detections": detections,
        "vlm_narrative": vlm_narrative,
        "stats_summary": stats_str,
        "visual_path": out_path
    }

def analyze_full_change(before_path: str, after_path: str, out_path: str = "outputs/full_change.png") -> dict:
    img1 = cv2.imread(before_path)
    img2 = cv2.imread(after_path)
    if img1 is None or img2 is None:
        raise ValueError("Could not read Before or After image.")

    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    h, w, _ = img1.shape
    total_px = h * w

    # Histogram-match brightness before differencing so lighting shifts don't cause false positives
    g1 = cv2.equalizeHist(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY))
    g2 = cv2.equalizeHist(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY))
    diff = cv2.GaussianBlur(cv2.absdiff(g1, g2), (5, 5), 0)
    _, change_mask = cv2.threshold(diff, 48, 255, cv2.THRESH_BINARY)

    overlay = img2.copy()
    red_layer = np.zeros_like(overlay)
    red_layer[:] = (0, 0, 255)
    overlay = np.where(change_mask[:, :, None] > 0, cv2.addWeighted(overlay, 0.5, red_layer, 0.5, 0), overlay)

    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    major = sorted([c for c in contours if cv2.contourArea(c) > total_px * 0.005], key=cv2.contourArea, reverse=True)[:6]
    change_zones = []
    for idx, cnt in enumerate(major, start=1):
        x, y, bw, bh = cv2.boundingRect(cnt)
        pct = round((cv2.contourArea(cnt) / total_px) * 100, 2)
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
        v_pos = "North" if (y + bh / 2) < h / 3 else ("South" if (y + bh / 2) > 2 * h / 3 else "Central")
        h_pos = "West" if (x + bw / 2) < w / 3 else ("East" if (x + bw / 2) > 2 * w / 3 else "Mid")
        change_zones.append({
            "Changed Region": f"Zone #{idx} ({v_pos}-{h_pos})",
            "Area Changed": f"{pct}% of frame",
            "Coordinates": f"[{x}, {y}, {x+bw}, {y+bh}]"
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, overlay)

    changed_pct = round((np.count_nonzero(change_mask) / total_px) * 100, 2)
    return {
        "changed_pct": changed_pct,
        "change_zones": change_zones,
        "visual_path": out_path
    }
