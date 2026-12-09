import os
import base64
import requests
import torch
from PIL import Image

_QWEN_MODEL = None
_QWEN_PROCESSOR = None
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

def _get_secret(name: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        try:
            import streamlit as st
            val = st.secrets.get(name, "")
        except Exception:
            pass
    return val.strip()

def _is_low_ram_cloud() -> bool:
    if os.environ.get("STREAMLIT_SHARING_MODE") or os.path.exists("/mount/src"):
        return True
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) < 3_500_000
    except Exception:
        pass
    return False

def _encode_image_jpeg(image_path: str, max_dim: int = 1024) -> str:
    img = Image.open(image_path).convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    os.makedirs("outputs", exist_ok=True)
    tmp = "outputs/_vlm_input.jpg"
    img.save(tmp, format="JPEG", quality=88)
    with open(tmp, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def _try_gemini_vision(image_path: str, prompt: str) -> str:
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        return ""
    try:
        img_b64 = _encode_image_jpeg(image_path)
        url = f"https://googleapis.com{api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}}
                ]
            }]
        }
        resp = requests.post(url, json=payload, timeout=30)
        if resp.status_code == 200:
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        pass
    return ""

def _try_hf_router(image_path: str, prompt: str) -> str:
    hf_token = _get_secret("HF_TOKEN")
    if not hf_token:
        return ""
    try:
        img_b64 = _encode_image_jpeg(image_path)
        resp = requests.post(
            "https://huggingface.co",
            headers={"Authorization": f"Bearer {hf_token}"},
            json={
                "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                    ]
                }],
                "max_tokens": 420
            },
            timeout=35
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        pass
    return ""

def _try_ollama(image_path: str, prompt: str) -> str:
    try:
        img_b64 = _encode_image_jpeg(image_path, max_dim=768)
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

def _get_local_qwen():
    global _QWEN_MODEL, _QWEN_PROCESSOR
    if _QWEN_MODEL is None:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        device_map = "auto" if torch.cuda.is_available() else None
        _QWEN_PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
        _QWEN_MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=dtype, device_map=device_map
        )
        _QWEN_MODEL.eval()
    return _QWEN_MODEL, _QWEN_PROCESSOR

def run_vision_model(image_path: str, prompt: str) -> tuple[str, str]:
    """Returns (response_text, engine_used)."""
    # 1. Local Ollama if running
    out = _try_ollama(image_path, prompt)
    if out:
        return out, "Ollama (Qwen2.5-VL)"

    # 2. Cloud Vision APIs (Zero RAM — works on Streamlit Cloud & local)
    out = _try_hf_router(image_path, prompt)
    if out:
        return out, "Qwen2.5-VL-7B (HF Cloud)"

    out = _try_gemini_vision(image_path, prompt)
    if out:
        return out, "Gemini-2.5-Flash Vision"

    # 3. Local HuggingFace Qwen2.5-VL-3B (if machine has >= 4GB RAM)
    if not _is_low_ram_cloud():
        model, processor = _get_local_qwen()
        from qwen_vl_utils import process_vision_info

        img = Image.open(image_path).convert("RGB")
        if max(img.size) > 768:
            img.thumbnail((768, 768), Image.Resampling.LANCZOS)

        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.to("cuda")

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=380, do_sample=False)
            trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip(), MODEL_ID

    return "", "None (Add HF_TOKEN or GEMINI_API_KEY in Streamlit Secrets for Cloud Vision)"

def analyze_scene_and_geolocate_vlm(image_path: str, user_prompt: str, gis_context: str = "") -> dict:
    vlm_prompt = (
        "You are an expert visual intelligence and satellite imagery analyst. Look carefully at the ACTUAL pixels of this image—do NOT guess blindly.\n"
        f"User Question: '{user_prompt}'\n"
        "Respond strictly using these 4 labeled sections:\n"
        "LANDMARKS_DESCRIPTION: Write 4 to 5 concrete, specific sentences describing exactly what is visible in this image (buildings, roofs, road shapes, bridges, water bodies, coastlines, mountain peaks, terrain colors, vehicles, or landmarks). Only describe things you actually see.\n"
        "TOP_CANDIDATES: List up to 3 real-world places separated by ' | ' in format 'Specific Landmark or City, Country' (e.g., 'Pokhara, Nepal | Kathmandu, Nepal'). If you genuinely cannot identify the geographic location from the visual evidence, write 'Unknown'.\n"
        "CONFIDENCE_TIER: Choose one: Exact Landmark | Nearby City | Regional Area | Unverified\n"
        "VISUAL_EVIDENCE: Explain in 2 sentences the specific visual clues in the image (architecture, terrain, water shape, road markings, vegetation) that support your location conclusion."
    )

    try:
        raw, engine_used = run_vision_model(image_path, vlm_prompt)
        if not raw:
            return {"status": "no_vlm", "narrative": "", "candidates": [], "confidence_tier": "Low", "visual_evidence": "", "engine": engine_used}

        parsed = {
            "status": "ok",
            "narrative": raw,
            "candidates": [],
            "confidence_tier": "Regional Area",
            "visual_evidence": "",
            "engine": engine_used
        }

        buf = {"LANDMARKS_DESCRIPTION": [], "TOP_CANDIDATES": [], "CONFIDENCE_TIER": [], "VISUAL_EVIDENCE": []}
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
        if buf["CONFIDENCE_TIER"]:
            parsed["confidence_tier"] = " ".join(buf["CONFIDENCE_TIER"])
        if buf["VISUAL_EVIDENCE"]:
            parsed["visual_evidence"] = " ".join(buf["VISUAL_EVIDENCE"])

        return parsed
    except Exception as e:
        return {"status": "fallback", "narrative": "", "candidates": [], "confidence_tier": "Low", "visual_evidence": "", "error": str(e)}

def describe_bitemporal_vlm(before_path: str, after_path: str, user_prompt: str) -> str:
    try:
        img1 = Image.open(before_path).convert("RGB").resize((450, 450))
        img2 = Image.open(after_path).convert("RGB").resize((450, 450))
        combined = Image.new("RGB", (900, 450))
        combined.paste(img1, (0, 0))
        combined.paste(img2, (450, 0))
        os.makedirs("outputs", exist_ok=True)
        pair_path = "outputs/tmp_vlm_pair.jpg"
        combined.save(pair_path, format="JPEG", quality=88)

        vlm_prompt = (
            "The left half is the EARLIER image (Before) and the right half is the NEWER image (After). "
            f"Answer in 4 specific plain-English sentences: '{user_prompt}'. "
            "Describe exact differences visible between the left and right images—such as new structures, cleared land, road changes, or water-level shifts."
        )
        out, _ = run_vision_model(pair_path, vlm_prompt)
        return out
    except Exception:
        return ""
