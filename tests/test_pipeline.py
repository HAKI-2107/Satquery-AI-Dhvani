import os
import json
import subprocess
import sys
from src.world_db import init_world_database, search_world_place, find_nearby_places
from src.agent import run_agentic_pipeline

def test_world_gazetteer_db():
    init_world_database()
    assert os.path.exists("data/world_places.db")

    hyd = search_world_place("Hyderabad, India")
    assert hyd is not None
    assert hyd["country_code"] == "IN"

    ktm = search_world_place("Kathmandu, Nepal")
    assert ktm is not None
    assert ktm["country_code"] == "NP"

    nearby = find_nearby_places(17.385, 78.4867, limit=3)
    assert len(nearby) > 0

def test_single_image_observation_and_place_finder():
    res = run_agentic_pipeline(
        prompt="What is observed in this image and where is this place?",
        inputs={"image": "sample_pack/Kathmandu_Valley_Nepal.png"}
    )
    assert res["status"] == "success"
    report = res["observation_report"]
    assert len(report["headline"]) > 20
    assert os.path.exists(report["visual_evidence"])
    assert "Nepal" in report["geolocation"]["identified_place"]

def test_bitemporal_change_detection():
    res = run_agentic_pipeline(
        prompt="What changed between 2021 and 2026?",
        inputs={
            "before": "sample_pack/Urban_Change_Before_2021.png",
            "after": "sample_pack/Urban_Change_After_2026.png"
        }
    )
    assert res["status"] == "success"
    assert res["auditable_trace"]["selected_task"] == "bitemporal_change"
    assert res["observation_report"]["metrics"]["changed_pct"] > 0.0

def test_invalid_file_format_rejected():
    res = run_agentic_pipeline(
        prompt="Analyze this",
        inputs={"image": "README.md"}
    )
    assert res["status"] == "failed"
    assert len(res["errors"]) > 0

def test_cli_json_execution():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["STREAMLIT_SHARING_MODE"] = "1"  # Keep CI fast without downloading 6GB VLM weights
    proc = subprocess.run(
        [
            sys.executable, "src/cli.py", "ask",
            "--image", "sample_pack/Hussain_Sagar_Hyderabad.png",
            "--prompt", "Observe scene",
            "--json"
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "success"
    assert "auditable_trace" in payload
