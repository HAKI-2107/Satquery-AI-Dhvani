import os
import torch
from PIL import Image

_VLM_MODEL = None
_VLM_PROCESSOR = None
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

def _get_local_vlm():
    global _VLM_MODEL, _VLM_PROCESSOR
    if _VLM_MODEL is None:
        from transformers import AutoProcessor, AutoModelForVision2Seq
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        _VLM_PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
        _VLM_MODEL = AutoModelForVision2Seq.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            _attn_implementation="eager"
        )
        if torch.cuda.is_available():
            _VLM_MODEL = _VLM_MODEL.to("cuda")
        _VLM_MODEL.eval()
    return _VLM_MODEL, _VLM_PROCESSOR

def run_vision_model(image_path: str, prompt: str, max_new_tokens: int = 240) -> tuple[str, str]:
    """Runs self-contained open-weights Vision-Language Model directly on CPU/GPU (Zero APIs)."""
    model, processor = _get_local_vlm()
    img = Image.open(image_path).convert("RGB")
    if max(img.size) > 512:
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text_prompt, images=[img], return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        out_text = processor.batch_decode(generated_ids[:, prompt_len:], skip_special_tokens=True)[0]

    return out_text.strip(), MODEL_ID

def analyze_scene_and_geolocate_vlm(image_path: str, user_prompt: str, gis_context: str = "") -> dict:
    vlm_prompt = (
        "Examine this aerial or satellite image carefully. "
        f"Answer this request: {user_prompt}\n"
        "Respond strictly with these 3 sections:\n"
        "LANDMARKS_DESCRIPTION: Write 3 to 4 concrete sentences describing the specific buildings, roads, rivers, lakes, mountains, or terrain visible in this image.\n"
        "TOP_CANDIDATES: Name the most likely city and country (e.g. 'Kathmandu, Nepal' or 'Hyderabad, India'). If unknown, write 'Unknown'.\n"
        "VISUAL_EVIDENCE: Write 1 sentence explaining the visual clues (terrain, water shape, urban layout) visible in the image."
    )

    try:
        raw, engine_used = run_vision_model(image_path, vlm_prompt, max_new_tokens=250)
        parsed = {
            "status": "ok",
            "narrative": raw,
            "candidates": [],
            "confidence_tier": "Visual Terrain & Landmark Match",
            "visual_evidence": "",
            "engine": engine_used
        }

        buf = {"LANDMARKS_DESCRIPTION": [], "TOP_CANDIDATES": [], "VISUAL_EVIDENCE": []}
        current_key = None
        for line in raw.splitlines():
            clean = line.strip()
            matched = False
            for key in buf:
                if clean.upper().startswith(key + ":"):
                    current_key = key
                    val = clean.split(":", 1)[1].strip()
                    if val:
                        buf[key].append(val)
                    matched = True
                    break
            if not matched and current_key and clean:
                buf[current_key].append(clean)

        if buf["LANDMARKS_DESCRIPTION"]:
            parsed["narrative"] = " ".join(buf["LANDMARKS_DESCRIPTION"])
        if buf["TOP_CANDIDATES"]:
            raw_cands = " ".join(buf["TOP_CANDIDATES"])
            if "unknown" not in raw_cands.lower():
                parsed["candidates"] = [c.strip() for c in raw_cands.split("|") if c.strip()]
        if buf["VISUAL_EVIDENCE"]:
            parsed["visual_evidence"] = " ".join(buf["VISUAL_EVIDENCE"])

        return parsed
    except Exception as e:
        return {"status": "fallback", "narrative": "", "candidates": [], "confidence_tier": "Low", "visual_evidence": "", "error": str(e)}

def describe_bitemporal_vlm(before_path: str, after_path: str, user_prompt: str) -> str:
    try:
        img1 = Image.open(before_path).convert("RGB").resize((256, 256))
        img2 = Image.open(after_path).convert("RGB").resize((256, 256))
        combined = Image.new("RGB", (512, 256))
        combined.paste(img1, (0, 0))
        combined.paste(img2, (256, 0))
        os.makedirs("outputs", exist_ok=True)
        pair_path = "outputs/tmp_vlm_pair.jpg"
        combined.save(pair_path, format="JPEG", quality=88)

        vlm_prompt = (
            "The left half is the earlier image (Before) and the right half is the newer image (After). "
            f"{user_prompt} Describe in 3 clear sentences what new buildings, cleared land, or water changes appeared on the right side compared to the left."
        )
        out, _ = run_vision_model(pair_path, vlm_prompt, max_new_tokens=180)
        return out
    except Exception:
        return ""
