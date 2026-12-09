def _describe_extent(pct: float) -> str:
    if pct >= 55:
        return "dominates most of the area"
    elif pct >= 30:
        return "covers a large portion of the view"
    elif pct >= 12:
        return "is clearly visible across several sections"
    elif pct >= 3:
        return "appears in smaller pockets"
    return "is barely present"

def narrate_observation(metrics: dict, geo: dict) -> dict:
    lc = metrics.get("landcover", {})
    # Parse numeric percentages safely
    def _val(key):
        raw = lc.get(key, "0%").replace("%", "").strip()
        try:
            return float(raw)
        except ValueError:
            return 0.0

    b_pct = _val("Built-Up & Road Network")
    v_pct = _val("Vegetation & Cropland")
    w_pct = _val("Surface Water")
    s_pct = _val("Bare Soil & Open Terrain")

    # Sort classes from largest to smallest to build a natural sentence
    classes = [
        ("buildings, roads, and urban structures", b_pct),
        ("greenery, trees, or farmland", v_pct),
        ("water bodies such as a lake, river, or reservoir", w_pct),
        ("open ground or dry soil", s_pct),
    ]
    classes.sort(key=lambda x: x[1], reverse=True)
    primary_name, primary_pct = classes[0]
    secondary_name, secondary_pct = classes[1]

    # Sentence 1: Overall landscape story
    s1 = (
        f"This satellite view shows a landscape where {primary_name} {_describe_extent(primary_pct)}, "
        f"alongside {secondary_name} which {_describe_extent(secondary_pct)}."
    )

    # Sentence 2: Specific highlights (water & infrastructure)
    highlights = []
    if w_pct >= 5:
        highlights.append("a noticeable water body or river channel")
    if b_pct >= 25:
        highlights.append("dense road networks and man-made structures")
    if v_pct >= 25:
        highlights.append("healthy green cover or agricultural fields")

    if highlights:
        s2 = "Looking closely across the frame, you can clearly spot " + ", ".join(highlights[:-1]) + (
            f" and {highlights[-1]}." if len(highlights) > 1 else f"{highlights[0]}."
        )
    else:
        s2 = "The terrain across the scene appears fairly uniform without isolated landmarks."

    # Sentence 3: Spatial distribution from detected zones
    detections = metrics.get("detections", [])
    if detections:
        regions = list(dict.fromkeys([d["Region in Frame"] for d in detections[:3]]))
        s3 = f"The most prominent features are concentrated around the {', '.join(regions)} parts of the image."
    else:
        s3 = ""

    # Sentence 4: Place identification in everyday words
    place = geo.get("identified_place", "an unidentified location")
    method = geo.get("method", "")
    if "Unresolved" not in place and "Unknown" not in place:
        if "OCR" in method:
            s4 = f"Based on map labels visible inside the image, this location corresponds to {place}."
        elif "Reference Tile" in method:
            s4 = f"Visual comparison against your indexed satellite tiles matches this scene to {place}."
        elif "GeoTIFF" in method or "EXIF" in method:
            s4 = f"Embedded satellite GPS coordinates pinpoint this exact area at {place}."
        else:
            s4 = f"Based on the shape of the terrain, roads, and water features, this area most closely resembles {place}."
    else:
        s4 = "No readable map labels or GPS tags were found in the file, so an exact address could not be confirmed."

    full_paragraph = " ".join(part for part in [s1, s2, s3, s4] if part)

    bullet_takeaways = [
        f"**Main Landscape:** Mostly {primary_name} with secondary {secondary_name}.",
        f"**Key Sightings:** {s2}",
        f"**Where It Is:** {s4}"
    ]
    return {"paragraph": full_paragraph, "takeaways": bullet_takeaways}

def narrate_change(metrics: dict, geo: dict) -> dict:
    pct = metrics.get("changed_pct", 0.0)
    zones = metrics.get("change_zones", [])

    if pct < 2.0:
        level = "almost no major change—the landscape looks nearly identical between the two dates"
    elif pct < 10.0:
        level = "localized development, with a few specific areas undergoing construction or terrain shifts"
    elif pct < 25.0:
        level = "noticeable transformation across several parts of the region"
    else:
        level = "widespread, large-scale transformation across much of the scene"

    s1 = f"Comparing the earlier image with the newer one reveals {level}."

    if zones:
        zone_locs = [z["Changed Region"] for z in zones[:3]]
        s2 = (
            f"The red highlighted outlines mark {len(zones)} distinct areas where new buildings, roads, or land clearing appeared—"
            f"most prominently in {', '.join(zone_locs)}."
        )
    else:
        s2 = "No large clusters of new construction or land clearing crossed the detection threshold."

    place = geo.get("identified_place", "")
    s3 = f"This monitored area is located near {place}." if place and "Unresolved" not in place else ""

    full_paragraph = " ".join(part for part in [s1, s2, s3] if part)
    bullet_takeaways = [
        f"**Overall Shift:** {s1}",
        f"**Where Changes Happened:** {s2}",
        f"**Location Context:** {s3 if s3 else 'Upload a labeled screenshot or GeoTIFF to pin the exact neighborhood.'}"
    ]
    return {"paragraph": full_paragraph, "takeaways": bullet_takeaways}
