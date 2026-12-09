import os
import sys
import json
from typing import Optional
import typer
from rich.console import Console
from rich.panel import Panel
from src.agent import run_agentic_pipeline
from src.geolocator import get_clip
from src.place_index import build_reference_index, REF_DIR

app = typer.Typer(help="SATQUERY-AI by DHVANI — Remote Sensing & Visual Geolocalization CLI")
console = Console(stderr=True)

CLI_SAMPLES = {
    "kathmandu": {"image": "sample_pack/Kathmandu_Valley_Nepal.png"},
    "hyderabad": {"image": "sample_pack/Hussain_Sagar_Hyderabad.png"},
    "change": {
        "before": "sample_pack/Urban_Change_Before_2021.png",
        "after": "sample_pack/Urban_Change_After_2026.png"
    },
    "sar": {
        "optical": "sample_pack/Godavari_Flood_Optical_Cloudy.png",
        "sar": "sample_pack/Godavari_Flood_SAR_VV.png"
    }
}

@app.callback()
def main():
    """SATQUERY-AI by DHVANI."""
    pass

@app.command("index-places")
def index_places():
    """Index all labeled satellite images inside data/reference_tiles/ for exact visual matching."""
    os.makedirs(REF_DIR, exist_ok=True)
    console.print(f"[cyan]Indexing reference satellite tiles in {REF_DIR}...[/cyan]")
    model, processor = get_clip()
    count = build_reference_index(model, processor)
    console.print(f"[bold green]Indexed {count} reference tiles.[/bold green]")

@app.command()
def ask(
    sample: Optional[str] = typer.Option(None, "--sample", "-s", help="Built-in sample: kathmandu | hyderabad | change | sar"),
    image: Optional[str] = typer.Option(None, "--image", "-i", help="Single satellite/aerial image"),
    before: Optional[str] = typer.Option(None, "--before", help="Before image (T1)"),
    after: Optional[str] = typer.Option(None, "--after", help="After image (T2)"),
    optical: Optional[str] = typer.Option(None, "--optical", help="Optical image"),
    sar: Optional[str] = typer.Option(None, "--sar", help="SAR image"),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Natural-language query"),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON audit trace")
):
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt:
        prompt = "What is observed in this image and where is this place?"

    if sample:
        key = sample.strip().lower()
        if key not in CLI_SAMPLES:
            console.print(f"[bold red]Unknown sample '{sample}'.[/bold red] Choose from: {', '.join(CLI_SAMPLES.keys())}")
            raise typer.Exit(code=1)
        inputs = CLI_SAMPLES[key]
    else:
        inputs = {"image": image, "before": before, "after": after, "optical": optical, "sar": sar}

    result = run_agentic_pipeline(prompt, inputs)

    if result.get("status") != "success":
        console.print(f"[bold red]Error:[/bold red] {result.get('errors')}")
        raise typer.Exit(code=1)

    if as_json:
        print(json.dumps(result, indent=2))
        return

    report = result["observation_report"]
    geo = report["geolocation"]
    console.print(Panel(report["headline"], title="SATQUERY-AI by DHVANI — Plain-English Summary", border_style="green"))
    console.print(f"[bold cyan]Identified Place:[/bold cyan] {geo['identified_place']} ({geo['confidence']})")
    console.print(f"[bold cyan]Visual Evidence:[/bold cyan] {report['visual_evidence']}")

if __name__ == "__main__":
    app()
