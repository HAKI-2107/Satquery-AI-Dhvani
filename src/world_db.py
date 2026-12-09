import os
import math
import sqlite3
import geonamescache

DB_PATH = "data/world_places.db"

def init_world_database():
    """Builds a local SQLite database of all countries & 24,000+ world cities offline."""
    if os.path.exists(DB_PATH):
        return
    os.makedirs("data", exist_ok=True)
    gc = geonamescache.GeonamesCache()
    countries = gc.get_countries()
    cities = gc.get_cities()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS places (
            geonameid INTEGER PRIMARY KEY,
            name TEXT,
            ascii_name TEXT,
            country_code TEXT,
            country_name TEXT,
            admin1 TEXT,
            latitude REAL,
            longitude REAL,
            population INTEGER,
            timezone TEXT
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_name ON places(name COLLATE NOCASE)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ascii ON places(ascii_name COLLATE NOCASE)")

    rows = []
    for cid, c in cities.items():
        cc = c.get("countrycode", "")
        cname = countries.get(cc, {}).get("name", cc)
        rows.append((
            int(cid),
            c.get("name", ""),
            c.get("asciiname", ""),
            cc,
            cname,
            c.get("admin1code", ""),
            float(c.get("latitude", 0.0)),
            float(c.get("longitude", 0.0)),
            int(c.get("population", 0)),
            c.get("timezone", "")
        ))

    cur.executemany("INSERT OR REPLACE INTO places VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

def search_world_place(query: str) -> dict | None:
    """Looks up any city/place worldwide in the local SQLite database (ordered by population)."""
    init_world_database()
    if not query or len(query.strip()) < 2:
        return None

    # Clean phrases like "Kathmandu Valley, Nepal" -> try full parts
    tokens = [t.strip() for t in query.split(",") if t.strip()]
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    for token in tokens:
        # Remove words like "Valley", "City", "District", "Lake" for broader city hit
        clean = token.replace("Valley", "").replace("District", "").replace("Metropolitan", "").strip()
        if len(clean) < 3:
            continue
        cur.execute(
            "SELECT * FROM places WHERE name LIKE ? OR ascii_name LIKE ? ORDER BY population DESC LIMIT 1",
            (clean, clean)
        )
        row = cur.fetchone()
        if row:
            conn.close()
            return dict(row)

    conn.close()
    return None

def find_nearby_places(lat: float, lon: float, limit: int = 4) -> list[dict]:
    """Finds the nearest major cities/towns worldwide to any (lat, lon) coordinate."""
    init_world_database()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    # Bounding box pre-filter (~2 degrees ~ 220km) for instant query speed
    cur.execute(
        "SELECT * FROM places WHERE latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?",
        (lat - 2.0, lat + 2.0, lon - 2.0, lon + 2.0)
    )
    candidates = cur.fetchall()
    conn.close()

    def haversine(lat1, lon1, lat2, lon2):
        r = 6371.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.asin(math.sqrt(a))

    scored = []
    for row in candidates:
        d = haversine(lat, lon, row["latitude"], row["longitude"])
        item = dict(row)
        item["distance_km"] = round(d, 1)
        scored.append(item)

    scored.sort(key=lambda x: x["distance_km"])
    return scored[:limit]
