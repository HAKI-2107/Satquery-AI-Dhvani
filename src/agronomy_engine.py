import os
import cv2
import numpy as np

def analyze_plantation_and_disease(image_path: str, out_path: str = "outputs/agronomy_overlay.png") -> dict:
    """
    Analyzes plantation/canopy coverage, vegetation vigor, and plant disease / chlorosis / stress
    across an entire satellite, drone, or leaf/field image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    h, w, _ = img.shape
    total_px = h * w
    b, g, r = cv2.split(img.astype(np.float32))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)

    # Excess Green Index (ExG) & Green Leaf Index (GLI) for canopy/plantation detection
    exg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    gli = (2.0 * g - r - b) / (2.0 * g + r + b + 1e-5)

    # 1. Healthy Dense Plantation / Canopy (vibrant green hue, positive ExG/GLI)
    healthy_mask = ((hue >= 36) & (hue <= 86) & (sat >= 40) & (exg > 0.06)).astype(np.uint8) * 255

    # 2. Early Crop Stress / Chlorosis (yellow-green hue 22-36, elevated red+green vs blue)
    chlorosis_mask = ((hue >= 20) & (hue < 36) & (sat >= 45) & (val >= 55)).astype(np.uint8) * 255

    # 3. Severe Disease / Necrosis / Blight / Dry Dieback (rust/brown/amber spots adjacent to vegetation)
    necrosis_mask = ((hue >= 8) & (hue < 20) & (sat >= 50) & (val >= 40) & (val <= 200)).astype(np.uint8) * 255

    # 4. Non-Vegetation (Water, Roads, Soil, Buildings)
    non_veg_mask = ((healthy_mask == 0) & (chlorosis_mask == 0) & (necrosis_mask == 0)).astype(np.uint8) * 255

    # Build diagnostic false-color overlay
    overlay = img.copy()
    tint = np.zeros_like(img)
    tint[healthy_mask > 0] = (40, 190, 60)      # Bright Green = Healthy Plantation
    tint[chlorosis_mask > 0] = (0, 225, 255)    # Yellow = Nutrient / Water Stress (Chlorosis)
    tint[necrosis_mask > 0] = (180, 30, 230)    # Magenta = Blight / Necrotic Disease / Dieback
    overlay = cv2.addWeighted(overlay, 0.58, tint, 0.42, 0)

    # Localize major diseased / stressed zones and healthy plantation blocks
    zones = []
    for label, mask, box_color in [
        ("Severe Disease / Necrotic Stress", necrosis_mask, (200, 40, 255)),
        ("Chlorosis / Early Canopy Stress", chlorosis_mask, (0, 230, 255)),
        ("Healthy Plantation / Dense Canopy", healthy_mask, (60, 240, 80)),
    ]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        major = sorted([c for c in contours if cv2.contourArea(c) > total_px * 0.008], key=cv2.contourArea, reverse=True)[:4]
        for cnt in major:
            x, y, bw, bh = cv2.boundingRect(cnt)
            pct = round((cv2.contourArea(cnt) / total_px) * 100, 2)
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), box_color, 2)
            v_pos = "North" if (y + bh / 2) < h / 3 else ("South" if (y + bh / 2) > 2 * h / 3 else "Central")
            h_pos = "West" if (x + bw / 2) < w / 3 else ("East" if (x + bw / 2) > 2 * w / 3 else "Mid")
            zones.append({
                "Diagnostic Class": label,
                "Scene Coverage": f"{pct}%",
                "Sector": f"{v_pos}-{h_pos}",
                "Bounding Box": f"[{x}, {y}, {x+bw}, {y+bh}]"
            })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, overlay)

    h_pct = round(np.count_nonzero(healthy_mask) / total_px * 100, 2)
    c_pct = round(np.count_nonzero(chlorosis_mask) / total_px * 100, 2)
    n_pct = round(np.count_nonzero(necrosis_mask) / total_px * 100, 2)
    veg_total = max(0.01, h_pct + c_pct + n_pct)

    # Plant Health Score (0 - 100) weighted across vegetated pixels
    health_score = round(min(100.0, max(0.0, (h_pct / veg_total) * 100.0 - (n_pct / veg_total) * 35.0)), 1)

    if veg_total < 5.0:
        diagnosis = "Minimal plantation/foliage detected in frame (scene is dominated by water, urban, or bare terrain)."
    elif n_pct / veg_total > 0.22:
        diagnosis = f"ALERT — High Blight / Necrotic Disease Risk ({round(n_pct / veg_total * 100, 1)}% of foliage shows brown/necrotic stress and {round(c_pct / veg_total * 100, 1)}% shows chlorosis)."
    elif c_pct / veg_total > 0.25:
        diagnosis = f"MODERATE STRESS — Early Chlorosis / Moisture Deficit detected across {round(c_pct / veg_total * 100, 1)}% of plantation canopy."
    else:
        diagnosis = f"HEALTHY CANOPY — {round(h_pct / veg_total * 100, 1)}% of detected vegetation exhibits strong chlorophyll vigor with low disease/stress markers."

    return {
        "health_score": health_score,
        "diagnosis": diagnosis,
        "breakdown": {
            "Healthy Dense Plantation": f"{h_pct}%",
            "Early Stress / Chlorosis (Yellowing)": f"{c_pct}%",
            "Severe Disease / Necrosis / Blight": f"{n_pct}%",
            "Non-Vegetated (Soil / Water / Built)": f"{round(max(0.0, 100.0 - (h_pct + c_pct + n_pct)), 2)}%"
        },
        "indices": {
            "Mean Excess Green (ExG)": str(round(float(np.mean(exg)), 3)),
            "Mean Green Leaf Index (GLI)": str(round(float(np.mean(gli)), 3)),
            "Canopy Health Index": f"{health_score} / 100"
        },
        "zones": zones,
        "visual_path": out_path
    }
