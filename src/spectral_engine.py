import os
import base64
import requests
import cv2
import numpy as np

def _describe_whole_scene_vlm(image_path: str, user_prompt: str, stats_summary: str) -> str:
    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        full_prompt = (
            f"Provide a thorough remote-sensing analyst report answering: '{user_prompt}'. "
            f"Ground every claim in these computed metrics: {stats_summary}. "
            "Detail the hydrology/water geometry, urban/road network morphology, vegetation distribution, "
            "and quadrant-by-quadrant layout."
        )
        for model_name in ["qwen2.5vl:3b", "qwen2.5vl", "llava"]:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": model_name, "prompt": full_prompt, "images": [img_b64], "stream": False},
                timeout=20
            )
            if resp.status_code == 200:
                return resp.json().get("response", "").strip()
    except Exception:
        pass
    return ""

def _shannon_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-9)
    prob = prob[prob > 0]
    return round(float(-np.sum(prob * np.log2(prob))), 2)

def analyze_full_image(image_path: str, user_prompt: str = "", out_path: str = "outputs/full_analysis.png") -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    h, w, _ = img.shape
    total_px = h * w
    b, g, r = cv2.split(img.astype(np.float32))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hue, sat, val = cv2.split(hsv)

    # Spectral & Radiometric Proxy Indices
    ndwi_map = (b - g) / (b + g + 1e-5)
    vari_map = (g - r) / (g + r - b + 1e-5)
    ndbi_map = (r - g) / (r + g + 1e-5)

    mean_ndwi = round(float(np.mean(ndwi_map)), 3)
    mean_vari = round(float(np.clip(np.mean(vari_map), -1.0, 1.0)), 3)
    mean_ndbi = round(float(np.mean(ndbi_map)), 3)
    entropy_val = _shannon_entropy(gray)

    # 4-Class Full-Frame Segmentation
    water_mask = (((hue >= 85) & (hue <= 135) & (sat > 35)) | ((val < 58) & (sat < 85))).astype(np.uint8) * 255
    veg_mask = (((hue >= 32) & (hue < 85) & (sat > 28)) & (water_mask == 0)).astype(np.uint8) * 255

    edges = cv2.Canny(gray, 55, 145)
    edge_density_map = cv2.blur((edges > 0).astype(np.float32), (15, 15))
    road_edge_pct = round(float(np.count_nonzero(edges)) / total_px * 100, 2)

    builtup_mask = (((sat <= 48) & (val >= 58) | (edge_density_map > 0.13)) & (water_mask == 0) & (veg_mask == 0)).astype(np.uint8) * 255
    soil_mask = ((water_mask == 0) & (veg_mask == 0) & (builtup_mask == 0)).astype(np.uint8) * 255

    # 3x3 Spatial Quadrant Analysis
    quadrant_summary = []
    v_labels = ["North", "Central", "South"]
    h_labels = ["West", "Mid", "East"]
    dominant_zones = {}

    for r_idx in range(3):
        for c_idx in range(3):
            y0, y1 = int(r_idx * h / 3), int((r_idx + 1) * h / 3)
            x0, x1 = int(c_idx * w / 3), int((c_idx + 1) * w / 3)
            q_area = max(1, (y1 - y0) * (x1 - x0))
            qw = round(np.count_nonzero(water_mask[y0:y1, x0:x1]) / q_area * 100, 1)
            qv = round(np.count_nonzero(veg_mask[y0:y1, x0:x1]) / q_area * 100, 1)
            qb = round(np.count_nonzero(builtup_mask[y0:y1, x0:x1]) / q_area * 100, 1)
            qs = round(max(0.0, 100.0 - (qw + qv + qb)), 1)
            q_name = f"{v_labels[r_idx]}-{h_labels[c_idx]}"
            dom = max([("Water", qw), ("Vegetation", qv), ("Built-Up", qb), ("Open Terrain", qs)], key=lambda x: x[1])
            dominant_zones[q_name] = f"{dom[0]} ({dom[1]}%)"
            quadrant_summary.append({
                "Sector": q_name,
                "Dominant Cover": f"{dom[0]} ({dom[1]}%)",
                "Water": f"{qw}%",
                "Built-Up": f"{qb}%",
                "Vegetation": f"{qv}%"
            })

    # Semantic Overlay + Structural Bounding Boxes
    color_map = np.zeros_like(img)
    color_map[water_mask > 0] = (220, 130, 20)
    color_map[veg_mask > 0] = (40, 160, 50)
    color_map[builtup_mask > 0] = (40, 140, 240)
    color_map[soil_mask > 0] = (90, 115, 145)
    overlay = cv2.addWeighted(img, 0.62, color_map, 0.38, 0)

    detections = []
    for label, mask, box_color in [
        ("Water Body / Coastal Basin", water_mask, (255, 220, 0)),
        ("Built-Up / Urban Cluster", builtup_mask, (0, 180, 255)),
        ("Vegetation / Canopy Patch", veg_mask, (80, 255, 100)),
    ]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        major = sorted([c for c in contours if cv2.contourArea(c) > total_px * 0.012], key=cv2.contourArea, reverse=True)[:5]
        for cnt in major:
            area_px = cv2.contourArea(cnt)
            perim = max(1.0, cv2.arcLength(cnt, True))
            compactness = round(float(4 * np.pi * area_px / (perim ** 2)), 3)
            x, y, bw, bh = cv2.boundingRect(cnt)
            pct = round((area_px / total_px) * 100, 1)
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), box_color, 2)
            v_pos = "North" if (y + bh / 2) < h / 3 else ("South" if (y + bh / 2) > 2 * h / 3 else "Central")
            h_pos = "West" if (x + bw / 2) < w / 3 else ("East" if (x + bw / 2) > 2 * w / 3 else "Mid")
            detections.append({
                "Feature Class": label,
                "Scene Share": f"{pct}%",
                "Sector": f"{v_pos}-{h_pos}",
                "Shape Compactness": f"{compactness} ({'Compact/Block' if compactness > 0.35 else 'Elongated/Irregular'})",
                "Bounding Box": f"[{x}, {y}, {x+bw}, {y+bh}]"
            })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, overlay)

    w_pct = round((np.count_nonzero(water_mask) / total_px) * 100, 1)
    v_pct = round((np.count_nonzero(veg_mask) / total_px) * 100, 1)
    b_pct = round((np.count_nonzero(builtup_mask) / total_px) * 100, 1)
    s_pct = round(max(0.0, 100.0 - (w_pct + v_pct + b_pct)), 1)

    # Generate rich multi-paragraph technical narrative
    if w_pct > 45:
        env_profile = "hydrology-dominated coastal, estuarine, or reservoir interface"
    elif b_pct > 40:
        env_profile = "high-density urbanized settlement and transport corridor"
    elif v_pct > 45:
        env_profile = "vegetated agricultural, forested, or riparian basin"
    else:
        env_profile = "heterogeneous mixed-use landscape combining built infrastructure, vegetation, and surface water"

    detailed_report = (
        f"**1. Scene Classification & Radiometric Profile ({w} × {h} px):** "
        f"This scene represents a **{env_profile}**. Full-frame pixel segmentation accounts for **100% of the raster**: "
        f"**{w_pct}% Surface Water**, **{b_pct}% Built-Up & Impervious Infrastructure**, **{v_pct}% Vegetation/Canopy**, "
        f"and **{s_pct}% Bare Soil/Open Terrain**. Spectral proxy indices register **NDWI = {mean_ndwi}** (water reflectance), "
        f"**VARI = {mean_vari}** (greenness vigor), and **NDBI = {mean_ndbi}** (impervious surface contrast).\n\n"
        f"**2. Spatial Layout & Sector Distribution:** "
        f"Across the 9-sector spatial grid, the **North-West** sector is dominated by **{dominant_zones['North-West']}**, "
        f"the **Central-Mid** core is dominated by **{dominant_zones['Central-Mid']}**, and the **South-East** sector is dominated by "
        f"**{dominant_zones['South-East']}**.\n\n"
        f"**3. Structural Morphology & Network Complexity:** "
        f"Shannon textural entropy is **{entropy_val} bits** ({'high structural heterogeneity typical of dense road grids and multi-story blocks' if entropy_val > 6.8 else 'moderate-to-smooth surface uniformity typical of open water bodies or contiguous terrain'}), "
        f"with linear structural/road edge density measuring **{road_edge_pct}%** across **{len(detections)} major segmented feature zones**."
    )

    stats_str = f"Water: {w_pct}%, Built-Up: {b_pct}%, Vegetation: {v_pct}%, Soil: {s_pct}%, Entropy: {entropy_val}, Edge Density: {road_edge_pct}%"
    vlm_narrative = _describe_whole_scene_vlm(image_path, user_prompt, stats_str)
    final_narrative = f"{vlm_narrative}\n\n{detailed_report}" if vlm_narrative else detailed_report

    return {
        "resolution": f"{w} x {h} px",
        "landcover": {
            "Surface Water": f"{w_pct}%",
            "Built-Up & Road Network": f"{b_pct}%",
            "Vegetation & Cropland": f"{v_pct}%",
            "Bare Soil & Open Terrain": f"{s_pct}%"
        },
        "spectral_indices": {
            "Mean NDWI (Water Index)": str(mean_ndwi),
            "Mean VARI (Vegetation Vigor)": str(mean_vari),
            "Mean NDBI (Built-Up Index)": str(mean_ndbi),
            "Shannon Texture Entropy": f"{entropy_val} bits",
            "Linear / Road Edge Density": f"{road_edge_pct}%"
        },
        "quadrants": quadrant_summary,
        "detections": detections,
        "vlm_narrative": final_narrative,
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

    g1 = cv2.equalizeHist(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY))
    g2 = cv2.equalizeHist(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY))
    diff = cv2.GaussianBlur(cv2.absdiff(g1, g2), (5, 5), 0)
    _, change_mask = cv2.threshold(diff, 45, 255, cv2.THRESH_BINARY)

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
