"""Central configuration and path management for EcoSort AI."""
from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
YOLO_DATA_DIR = DATA_DIR / "yolo_dataset"
CONTAM_DATA_DIR = DATA_DIR / "contamination_dataset"
REPORTS_DIR = DATA_DIR / "reports"
SAMPLES_DIR = DATA_DIR / "samples"
DB_PATH = DATA_DIR / "app.db"

MODELS_DIR = BASE_DIR / "models"
PRETRAINED_YOLO_PATH = MODELS_DIR / "pretrained" / "yolov8n-waste-12cls-best.pt"
TRAINED_YOLO_DIR = MODELS_DIR / "trained" / "waste_yolo"
TRAINED_YOLO_PATH = TRAINED_YOLO_DIR / "weights" / "best.pt"
CONTAM_MODEL_PATH = MODELS_DIR / "trained" / "contamination_cls.pt"
MODEL_METRICS_PATH = MODELS_DIR / "trained" / "model_metrics.json"
DATASET_SUMMARY_PATH = REPORTS_DIR / "dataset_summary.json"

FRONTEND_DIR = BASE_DIR / "frontend"

# Ensure runtime directories exist
for d in [DATA_DIR, REPORTS_DIR, SAMPLES_DIR, MODELS_DIR / "trained"]:
    d.mkdir(parents=True, exist_ok=True)


def get_gemini_api_key() -> str:
    """Read live GEMINI_API_KEY from environment or .env file."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_gemini_model() -> str:
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    return os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"


# Fallback list if a configured model name is not enabled or busy
GEMINI_MODEL_FALLBACKS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]
