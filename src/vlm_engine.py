import os
import base64
import requests
import torch
from PIL import Image

_QWEN_MODEL = None
_QWEN_PROCESSOR = None
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

def _get_local_qwen():
    global _QWEN_MODEL, _QWEN_PROCESSOR
    if _QWEN_MODEL is None:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        device_map = "auto" if torch.cuda.is_available() else None

        _QWEN_PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
        _QWEN_MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            device_map=device_map
        )
        _QWEN_MODEL.eval()
    return _QWEN_MODEL, _QWEN_PROCESSOR

def _try_ollama(image_path: str, prompt: str) -> str:
    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        for m in ["qwen2.5vl:3b", "qwen2.5vl:7b", "qwen2.5vl"]:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": m, "prompt": prompt, "images": [img_b64], "stream": False},
                timeout=45
            )
            if resp.status_code == 200:
                return resp.json().get("response", "").strip()
    except Exception:
        pass
    return ""

def run_qwen_vlm(image_path: str, prompt: str, max_new_tokens: int = 340) -> str:
    ollama_out = _try_ollama(image_path, prompt)
    if ollama_out:
        return ollama_out

    model, processor = _get_local_qwen()
    from qwen_vl_utils import process_vision_info

    img = Image.open(image_path).convert("RGB")
    if max(img.size) > 768:
        img.thumbnail((768, 768), Image.Resampling.LANCZOS)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    if torch.cuda.is_available():
        inputs = inputs.to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    return output_text.strip()

def analyze_scene_and_geolocate_vlm(image_path: str, user_prompt: str, gis_context: str = "") -> dict:
    """
    Uses Qwen2.5-VL to generate:
    1) Rich multi-sentence landmark & scene narration in everyday English.
    2) Raven-style ranked geographic leads + visual evidence signals.
    """
    vlm_prompt = (
        "You are an expert visual intelligence and Earth-observation analyst writing in clear, everyday English (no pixel math). "
        f"Examine the ENTIRE image carefully to answer: '{user_prompt}'.\n"
        f"Terrain context: {gis_context}.\n"
        "Respond strictly using these 4 labeled headers:\n"
        "LANDMARKS_DESCRIPTION: Write 4 to 5 vivid, detailed sentences describing every visible landmark, water body, river, bridge, "
        "road network, building style, agricultural field, or mountain range across the top, center, and bottom of the image.\n"
        "TOP_CANDIDATES: List up to 3 ranked real-world locations separated by ' | ' in format 'City, Country' (e.g., 'Kathmandu, Nepal | Pokhara, Nepal | Thimphu, Bhutan'). If completely generic terrain, write 'Unknown'.\n"
        "CONFIDENCE_TIER: Choose one: Exact Landmark | Nearby City | Regional Biome | Unverified Terrain\n"
        "VISUAL_EVIDENCE: List 3 specific visual signals from the pixels (e.g., terraced mountain slopes, roof architecture, river meander, road layout, vegetation type) that point to this location."
    )

    try:
        raw = run_qwen_vlm(image_path, vlm_prompt, max_new_tokens=360)
        parsed = {
            "status": "ok",
            "narrative": raw,
            "candidates": [],
            "confidence_tier": "Regional Biome",
            "visual_evidence": "",
            "engine": MODEL_ID
        }

        lines = raw.splitlines()
        current_key = None
        buf = {"LANDMARKS_DESCRIPTION": [], "TOP_CANDIDATES": [], "CONFIDENCE_TIER": [], "VISUAL_EVIDENCE": []}

        for line in lines:
            clean = line.strip()
            matched_header = False
            for key in buf:
                if clean.upper().startswith(key + ":"):
                    current_key = key
                    val = clean.split(":", 1)[1].strip()
                    if val:
                        buf[key].append(val)
                    matched_header = True
                    break
            if not matched_header and current_key and clean:
                buf[current_key].append(clean)

        if buf["LANDMARKS_DESCRIPTION"]:
            parsed["narrative"] = " ".join(buf["LANDMARKS_DESCRIPTION"])
        if buf["TOP_CANDIDATES"]:
            raw_cands = " ".join(buf["TOP_CANDIDATES"])
            if "unknown" not in raw_cands.lower():
                parsed["candidates"] = [c.strip() for c in raw_cands.split("|") if c.strip()]
        if buf["CONFIDENCE_TIER"]:
            parsed["confidence_tier"] = " ".join(buf["CONFIDENCE_TIER"])
        if buf["VISUAL_EVIDENCE"]:
            parsed["visual_evidence"] = " ".join(buf["VISUAL_EVIDENCE"])

        return parsed
    except Exception as e:
        return {"status": "fallback", "narrative": "", "candidates": [], "confidence_tier": "Low", "visual_evidence": "", "error": str(e)}

def describe_bitemporal_vlm(before_path: str, after_path: str, user_prompt: str) -> str:
    try:
        img1 = Image.open(before_path).convert("RGB").resize((384, 384))
        img2 = Image.open(after_path).convert("RGB").resize((384, 384))
        combined = Image.new("RGB", (768, 384))
        combined.paste(img1, (0, 0))
        combined.paste(img2, (384, 0))
        os.makedirs("outputs", exist_ok=True)
        pair_path = "outputs/tmp_vlm_pair.png"
        combined.save(pair_path)

        vlm_prompt = (
            "The left half is the EARLIER satellite image (Before) and the right half is the NEWER image (After). "
            f"Answer in 4 plain-English sentences: '{user_prompt}'. "
            "Describe every visible change—new buildings, road expansions, water level shifts, or land clearing—between the left and right views."
        )
        return run_qwen_vlm(pair_path, vlm_prompt, max_new_tokens=240)
    except Exception:
        return ""
