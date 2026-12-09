import gradio as gr
from src.agent import run_agentic_pipeline

def analyze(image_path, prompt):
    if not image_path:
        return "Please upload an image.", None
    res = run_agentic_pipeline(prompt, {"image": image_path})
    if res["status"] != "success":
        return str(res["errors"]), None
    report = res["observation_report"]
    geo = report["geolocation"]
    summary = (
        f"### Key Finding\n{report['headline']}\n\n"
        f"**Location:** {geo['identified_place']} ({geo['confidence']})\n"
        f"**Clues:** {geo['visual_clues']}"
    )
    return summary, report["visual_evidence"]

demo = gr.Interface(
    fn=analyze,
    inputs=[
        gr.Image(type="filepath", label="Upload Satellite / Aerial Image"),
        gr.Textbox(value="Analyze the entire image and identify the place", label="Query")
    ],
    outputs=[
        gr.Markdown(label="Analysis Report"),
        gr.Image(label="Grounded Feature Map")
    ],
    title="SATQUERY-AI by DHVANI"
)

demo.launch()
