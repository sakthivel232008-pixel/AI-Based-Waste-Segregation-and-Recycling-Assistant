"""
EcoSort AI — FastAPI Backend Server.
Serves both the REST API and the modern bilingual web frontend.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import backend.runtime  # noqa: F401

import csv
import io
import json
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from backend.config import (
    ENV_PATH,
    FRONTEND_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
    MODEL_METRICS_PATH,
    DATASET_SUMMARY_PATH,
    get_gemini_model,
)
from backend.database import init_db, save_scan, get_history, get_analytics
from backend.detector import detector_engine
from backend.gemini_service import (
    is_gemini_configured,
    analyze_with_gemini_vision,
    chat_bilingual,
)
from backend.tts_service import synthesize_speech_mp3
from backend.knowledge_base import BINS, WASTE_GUIDE

init_db()

app = FastAPI(
    title="EcoSort AI — Waste Segregation & Recycling Assistant",
    version="1.0.0",
    description="Multi-object waste detection, food-contamination alert system, bilingual Tamil/English voice assistant, and optional Gemini Vision integration.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount reports & sample images so UI displays REAL charts and REAL test images
if REPORTS_DIR.exists():
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


class ChatRequest(BaseModel):
    message: str
    language: str = "en"
    mode: str = "household"
    scan_context: Optional[dict] = None


class TTSRequest(BaseModel):
    text: str
    language: str = "en"


@app.get("/api/health")
def health(x_gemini_key: Optional[str] = Header(default=None)):
    return {
        "status": "ok",
        "models": detector_engine.status(),
        "gemini_configured": is_gemini_configured(x_gemini_key),
        "gemini_model": get_gemini_model(),
        "env_file_path": str(ENV_PATH),
        "has_trained_metrics": MODEL_METRICS_PATH.exists(),
        "has_dataset_summary": DATASET_SUMMARY_PATH.exists(),
    }


@app.get("/api/samples")
def list_samples():
    meta_path = SAMPLES_DIR / "samples_meta.json"
    if not meta_path.exists():
        return {"samples": []}
    try:
        items = json.loads(meta_path.read_text(encoding="utf-8"))
        for it in items:
            it["url"] = f"/samples/{it['filename']}"
        return {"samples": items}
    except Exception:
        return {"samples": []}


@app.get("/api/guide")
def get_guide():
    return {"bins": BINS, "items": WASTE_GUIDE}


@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    mode: str = Form("household"),
    language: str = Form("en"),
    confidence: float = Form(0.25),
    use_gemini: bool = Form(True),
    x_gemini_key: Optional[str] = Header(default=None),
):
    if mode not in ("household", "institution"):
        mode = "household"
    conf = max(0.10, min(0.85, float(confidence)))

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file. Please upload JPG, PNG, or WEBP.")

    # Step 1: Run local dual-YOLO multi-object detector + MobileNetV3 contamination classifier + spatial IoU check
    result = detector_engine.detect(pil_img, conf_threshold=conf, mode=mode)

    # Step 2: Optionally enrich with Gemini Vision if API key is configured
    gemini_result = None
    if use_gemini and is_gemini_configured(x_gemini_key):
        gemini_result = analyze_with_gemini_vision(pil_img, result, mode=mode, override_key=x_gemini_key)
        if gemini_result and not gemini_result.get("error"):
            result["engine_used"] += f" + Gemini ({gemini_result.get('model', 'flash')})"
            # Upgrade scene summary & contamination flag if Gemini spots subtle grease/food!
            if gemini_result.get("food_contamination_detected"):
                result["has_food_contamination_alert"] = True
    result["gemini_analysis"] = gemini_result
    result["gemini_configured"] = is_gemini_configured(x_gemini_key)

    # Step 3: Persist real scan into SQLite
    scan_id = save_scan(result, file.filename or "upload.jpg", mode=mode, language=language)
    result["scan_id"] = scan_id
    return JSONResponse(result)


@app.post("/api/analyze-sample/{sample_name}")
def analyze_sample(
    sample_name: str,
    mode: str = "household",
    language: str = "en",
    confidence: float = 0.25,
    use_gemini: bool = True,
    x_gemini_key: Optional[str] = Header(default=None),
):
    safe_name = Path(sample_name).name
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    pil_img = Image.open(sample_path).convert("RGB")
    conf = max(0.10, min(0.85, float(confidence)))

    result = detector_engine.detect(pil_img, conf_threshold=conf, mode=mode)
    gemini_result = None
    if use_gemini and is_gemini_configured(x_gemini_key):
        gemini_result = analyze_with_gemini_vision(pil_img, result, mode=mode, override_key=x_gemini_key)
        if gemini_result and not gemini_result.get("error"):
            result["engine_used"] += f" + Gemini ({gemini_result.get('model', 'flash')})"
            if gemini_result.get("food_contamination_detected"):
                result["has_food_contamination_alert"] = True
    result["gemini_analysis"] = gemini_result
    result["gemini_configured"] = is_gemini_configured(x_gemini_key)
    scan_id = save_scan(result, safe_name, mode=mode, language=language)
    result["scan_id"] = scan_id
    return JSONResponse(result)


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest, x_gemini_key: Optional[str] = Header(default=None)):
    return chat_bilingual(
        message=req.message,
        language=req.language,
        mode=req.mode,
        scan_context=req.scan_context,
        override_key=x_gemini_key,
    )


@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest):
    try:
        audio = await synthesize_speech_mp3(req.text, language=req.language)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neural TTS unavailable: {e}")


@app.get("/api/history")
def history_endpoint(limit: int = 25):
    return {"scans": get_history(limit=max(1, min(100, limit)))}


@app.get("/api/analytics")
def analytics_endpoint():
    return get_analytics()


@app.get("/api/export-csv")
def export_csv():
    scans = get_history(limit=500)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "scan_id", "timestamp_utc", "filename", "mode", "engine_used",
        "total_items", "recyclable_items", "organic_items", "hazardous_items",
        "contaminated_items", "approx_weight_kg", "approx_co2e_saved_kg", "summary_en",
    ])
    for s in scans:
        writer.writerow([
            s["id"], s["created_at"], s["filename"], s["mode"], s["engine_used"],
            s["total_items"], s["recyclable_items"], s["organic_items"], s["hazardous_items"],
            s["contaminated_items"], s["approx_weight_kg"], s["approx_co2e_saved_kg"], s["summary_en"],
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ecosort_audit_report.csv"},
    )


@app.get("/api/model-info")
def model_info():
    dataset = {}
    metrics = {}
    if DATASET_SUMMARY_PATH.exists():
        try:
            dataset = json.loads(DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    if MODEL_METRICS_PATH.exists():
        try:
            metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    available_plots = []
    if REPORTS_DIR.exists():
        for fname in [
            "dataset_eda.png",
            "contamination_cls_eval.png",
            "yolo_train_results.svg",
            "yolo_test_confusion_matrix_normalized.svg",
            "yolo_test_BoxPR_curve.svg",
            "yolo_train_results.png",
            "yolo_test_confusion_matrix_normalized.png",
            "yolo_test_BoxPR_curve.png",
        ]:
            if (REPORTS_DIR / fname).exists():
                available_plots.append({"name": fname, "url": f"/reports/{fname}"})

    return {
        "dataset": dataset,
        "metrics": metrics,
        "plots": available_plots,
    }


# Serve Frontend Static Assets
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "EcoSort AI API is running. Frontend index.html missing."})
    return FileResponse(str(index_path))
