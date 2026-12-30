"""Bootstrap runtime paths strictly onto project drive (D:) and register .pydeps."""
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = Path("D:/requirement/cache")
PYDEPS_DIR = BASE_DIR / ".pydeps"

for sub in ["tmp", "yolo", "torch", "matplotlib"]:
    (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(CACHE_DIR / "tmp"))
os.environ.setdefault("TEMP", str(CACHE_DIR / "tmp"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "yolo"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("ULTRALYTICS_HOME", str(CACHE_DIR / "yolo"))

if PYDEPS_DIR.exists() and str(PYDEPS_DIR) not in sys.path:
    sys.path.insert(0, str(PYDEPS_DIR))
