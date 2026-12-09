import os
import json
import torch
from PIL import Image

REF_DIR = "data/reference_tiles"
INDEX_FILE = "data/reference_tiles/embeddings_index.json"

def build_reference_index(model, processor) -> int:
    os.makedirs(REF_DIR, exist_ok=True)
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    entries = []

    for fname in sorted(os.listdir(REF_DIR)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in valid_exts:
            continue
        fpath = os.path.join(REF_DIR, fname)
        # Convert filename like "Hussain_Sagar_Hyderabad.png" -> "Hussain Sagar, Hyderabad"
        clean_name = os.path.splitext(fname)[0].replace("_", " ").strip()
        try:
            img = Image.open(fpath).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            with torch.no_grad():
                feat = model.get_image_features(**inputs)
                feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
            entries.append({
                "place_name": clean_name,
                "file": fpath,
                "embedding": feat[0].tolist()
            })
        except Exception:
            continue

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f)
    return len(entries)

def search_reference_index(image_path: str, model, processor, region_hint: str = ""):
    if not os.path.exists(INDEX_FILE):
        return None
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        entries = json.load(f)
    if not entries:
        return None

    if region_hint:
        scoped = [e for e in entries if region_hint.lower() in e["place_name"].lower()]
        if scoped:
            entries = scoped

    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        q_feat = model.get_image_features(**inputs)
        q_feat = q_feat / q_feat.norm(p=2, dim=-1, keepdim=True)

    ref_matrix = torch.tensor([e["embedding"] for e in entries], dtype=torch.float32)
    sims = torch.matmul(ref_matrix, q_feat[0])
    best_idx = int(torch.argmax(sims).item())
    best_score = float(sims[best_idx].item())

    # Only accept a reference tile match if cosine similarity is strong (> 0.78)
    if best_score >= 0.78:
        return {
            "place_name": entries[best_idx]["place_name"],
            "similarity_pct": round(best_score * 100, 1),
            "matched_file": entries[best_idx]["file"]
        }
    return None
