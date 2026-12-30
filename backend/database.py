"""SQLite persistence for real scan history, contamination tracking, and institutional audit logs."""
import json
import sqlite3
from datetime import datetime, timezone
from typing import Dict, Any, List
from backend.config import DB_PATH


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT,
                mode TEXT NOT NULL DEFAULT 'household',
                language TEXT NOT NULL DEFAULT 'en',
                engine_used TEXT NOT NULL,
                total_items INTEGER NOT NULL DEFAULT 0,
                recyclable_items INTEGER NOT NULL DEFAULT 0,
                organic_items INTEGER NOT NULL DEFAULT 0,
                hazardous_items INTEGER NOT NULL DEFAULT 0,
                contaminated_items INTEGER NOT NULL DEFAULT 0,
                approx_weight_kg REAL NOT NULL DEFAULT 0.0,
                approx_co2e_saved_kg REAL NOT NULL DEFAULT 0.0,
                items_json TEXT NOT NULL,
                summary_en TEXT,
                summary_ta TEXT
            )
            """
        )
        conn.commit()


def save_scan(result: Dict[str, Any], filename: str, mode: str, language: str) -> int:
    items = result.get("items", [])
    total = len(items)
    recyclable = sum(1 for i in items if i.get("recyclable"))
    organic = sum(1 for i in items if i.get("is_food_or_organic"))
    hazardous = sum(1 for i in items if i.get("bin_code") == "hazardous_ewaste")
    contaminated = sum(1 for i in items if i.get("contaminated"))
    weight = round(sum(float(i.get("approx_weight_kg", 0)) for i in items), 3)
    co2e = round(sum(float(i.get("approx_co2e_saved_kg", 0)) for i in items), 3)

    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO scans (
                created_at, filename, mode, language, engine_used,
                total_items, recyclable_items, organic_items, hazardous_items,
                contaminated_items, approx_weight_kg, approx_co2e_saved_kg,
                items_json, summary_en, summary_ta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                filename or "capture.jpg",
                mode,
                language,
                result.get("engine_used", "local"),
                total,
                recyclable,
                organic,
                hazardous,
                contaminated,
                weight,
                co2e,
                json.dumps(items, ensure_ascii=False),
                result.get("summary_en", ""),
                result.get("summary_ta", ""),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_history(limit: int = 25) -> List[Dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["items"] = json.loads(d.pop("items_json"))
        except Exception:
            d["items"] = []
        out.append(d)
    return out


def get_analytics() -> Dict[str, Any]:
    with _conn() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(total_items), 0) AS total_items,
                COALESCE(SUM(recyclable_items), 0) AS recyclable_items,
                COALESCE(SUM(organic_items), 0) AS organic_items,
                COALESCE(SUM(hazardous_items), 0) AS hazardous_items,
                COALESCE(SUM(contaminated_items), 0) AS contaminated_items,
                COALESCE(SUM(approx_weight_kg), 0) AS total_weight_kg,
                COALESCE(SUM(approx_co2e_saved_kg), 0) AS total_co2e_saved_kg
            FROM scans
            """
        ).fetchone()
        rows = conn.execute("SELECT items_json, mode FROM scans ORDER BY id DESC").fetchall()

    category_counts: Dict[str, int] = {}
    bin_counts: Dict[str, int] = {}
    mode_counts: Dict[str, int] = {"household": 0, "institution": 0}
    for r in rows:
        m = r["mode"] or "household"
        mode_counts[m] = mode_counts.get(m, 0) + 1
        try:
            for item in json.loads(r["items_json"]):
                cls = item.get("label_en", item.get("normalized_class", "Unknown"))
                category_counts[cls] = category_counts.get(cls, 0) + 1
                bc = item.get("bin_code", "sanitary_reject")
                bin_counts[bc] = bin_counts.get(bc, 0) + 1
        except Exception:
            pass

    t = dict(totals)
    total_items = t["total_items"] or 0
    recyclable_count = t["recyclable_items"] or 0
    contam_rate = round((t["contaminated_items"] / recyclable_count) * 100, 1) if recyclable_count > 0 else 0.0
    diversion_rate = round(((t["recyclable_items"] + t["organic_items"]) / total_items) * 100, 1) if total_items > 0 else 0.0

    return {
        "total_scans": t["total_scans"],
        "total_items": total_items,
        "recyclable_items": recyclable_count,
        "organic_items": t["organic_items"],
        "hazardous_items": t["hazardous_items"],
        "contaminated_items": t["contaminated_items"],
        "contamination_rate_pct": contam_rate,
        "diversion_potential_pct": diversion_rate,
        "approx_total_weight_kg": round(float(t["total_weight_kg"]), 3),
        "approx_total_co2e_saved_kg": round(float(t["total_co2e_saved_kg"]), 3),
        "category_counts": category_counts,
        "bin_counts": bin_counts,
        "mode_counts": mode_counts,
        "disclaimer": "All scan counts are real entries from your local SQLite database. Weight and CO2e figures are approximate educational estimates per detected item, not certified carbon audits.",
    }
