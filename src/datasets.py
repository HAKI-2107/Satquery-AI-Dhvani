import os
import json
import cv2
import numpy as np

CATALOG_PATH = "data/catalog.json"

def build_sih_catalog():
    os.makedirs("data/samples", exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Single-Image VQA & Grounding (Hussain Sagar / Hyderabad Urban-Water Scene)
    s1_path = "data/samples/hyderabad_sentinel2_scene.png"
    img1 = np.zeros((512, 512, 3), dtype=np.uint8)
    img1[:] = (48, 88, 52)  # Vegetation / urban greenery (BGR)
    # Add urban blocks
    for x, y, w, h in [(40, 40, 140, 120), (320, 60, 150, 130), (60, 340, 160, 120)]:
        cv2.rectangle(img1, (x, y), (x + w, y + h), (155, 160, 168), -1)
    # Add reservoir / lake water body (high Blue channel for NDWI)
    cv2.ellipse(img1, (265, 265), (95, 75), 15, 0, 360, (165, 85, 25), -1)
    # Add major highway corridor
    cv2.line(img1, (10, 270), (500, 255), (195, 195, 200), 6)
    cv2.imwrite(s1_path, img1)

    # 2. Bi-Temporal Change Detection (CDVQA / Hyderabad ORR Corridor 2021 vs 2026)
    t1_path = "data/samples/orr_corridor_t1_2021.png"
    t2_path = "data/samples/orr_corridor_t2_2026.png"
    t1 = np.zeros((512, 512, 3), dtype=np.uint8)
    t1[:] = (44, 92, 50)  # Agricultural & vegetation baseline
    cv2.line(t1, (0, 256), (512, 256), (170, 170, 175), 8)  # Outer Ring Road
    cv2.rectangle(t1, (70, 80), (160, 160), (150, 155, 160), -1)  # Existing cluster
    cv2.imwrite(t1_path, t1)

    t2 = t1.copy()
    # Add new industrial / built-up expansion in 2026
    cv2.rectangle(t2, (280, 90), (430, 220), (185, 190, 200), -1)
    cv2.rectangle(t2, (295, 290), (445, 410), (175, 180, 195), -1)
    cv2.imwrite(t2_path, t2)

    # 3. Cross-Modal Optical (Cloud-Obscured) + SAR (Cloud-Penetrating) Pair
    opt_path = "data/samples/godavari_flood_optical_cloudy.png"
    sar_path = "data/samples/godavari_flood_sar_vv.png"
    opt = img1.copy()
    # Simulate dense monsoon cloud cover over the flooded basin
    cloud_overlay = opt.copy()
    cv2.circle(cloud_overlay, (265, 265), 145, (240, 242, 245), -1)
    opt = cv2.addWeighted(cloud_overlay, 0.85, opt, 0.15, 0)
    cv2.imwrite(opt_path, opt)

    sar = np.full((512, 512, 3), 115, dtype=np.uint8)  # Radar speckle land backscatter
    noise = rng.integers(-18, 18, size=sar.shape, dtype=np.int16)
    sar = np.clip(sar.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Low backscatter (dark in SAR, high blue-index proxy for our detector) in flooded zone
    cv2.ellipse(sar, (265, 265), (115, 85), 15, 0, 360, (155, 45, 20), -1)
    cv2.imwrite(sar_path, sar)

    catalog = {
        "Hyderabad Lake & Urban VQA (VRSBench / Sentinel-2)": {
            "mode": "Single-Image Observation",
            "dataset_tag": "VRSBench + Sentinel-2 (10m GSD)",
            "default_prompt": "What is observed in this scene? Quantify surface water and built-up structures.",
            "inputs": {"image": s1_path}
        },
        "Hyderabad ORR Urban Expansion (CDVQA 2021 vs 2026)": {
            "mode": "Bi-Temporal Change Analysis",
            "dataset_tag": "CDVQA + BigEarthNet-LoRA",
            "default_prompt": "What changed along the Outer Ring Road corridor between 2021 and 2026?",
            "inputs": {"before": t1_path, "after": t2_path}
        },
        "Monsoon Flood Under Cloud Cover (Sentinel-2 + RISAT/Sentinel-1 SAR)": {
            "mode": "Cross-Modal SAR + Optical",
            "dataset_tag": "BigEarthNet.txt Cross-Modal Pair",
            "default_prompt": "Detect inundated flood extent beneath monsoon cloud cover.",
            "inputs": {"optical": opt_path, "sar": sar_path}
        }
    }

    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
    return catalog

if __name__ == "__main__":
    build_sih_catalog()
    print("SIH26167 catalog generated at data/catalog.json")
