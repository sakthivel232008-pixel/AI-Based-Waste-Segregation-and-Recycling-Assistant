# EcoSort AI — AI-Based Waste Segregation & Recycling Assistant

**Problem Statement:** *Develop an AI solution that identifies waste items and recommends the appropriate disposal category, helping households and institutions improve waste segregation.*

---

## 🌟 Key Winning Features

1. **Multi-Object Waste Detection (Single Image → Multiple Items)**
   - Detects **multiple waste items simultaneously** in a single uploaded photo or live webcam capture with color-coded bounding boxes matching **India's Solid Waste Management (SWM) Rules 2016** bin standard (`Green` = Wet/Organic, `Blue` = Dry/Recyclable, `Red` = Hazardous/E-Waste, `Black` = Reject, `Purple` = Textile/Reuse).
   - Combines **two local YOLOv8n detectors**:
     - Our **locally fine-tuned 6-class YOLOv8n** (`models/trained/waste_yolo/weights/best.pt`)
     - Pretrained **12-class YOLOv8n** (`kendrickfff/waste-classification-yolov8-ken`, CC BY 4.0) adding `battery` (e-waste), `clothes`, `shoes`, `trash`, and color-sorted glass (`brown/green/white-glass`).

2. **Food-Contamination Detection & "Rinse Before Recycle" Alert System**
   - Uses **3 complementary signals** to detect whether recyclables contain or touch food waste:
     1. **Spatial Overlap / Proximity Check (IoU)** between detected `food/organic` boxes and recyclable boxes (`plastic`, `paper`, `cardboard`, `metal`, `glass`) in the same image.
     2. **Locally Trained PyTorch MobileNetV3-Small Classifier** (`models/trained/contamination_cls.pt`) trained on real cropped object patches (`food_organic` vs `clean_recyclable`).
     3. **Optional Gemini Vision Deep Check** (when `GEMINI_API_KEY` is added) to spot subtle oil/grease stains (like greasy pizza boxes) or leftover liquid inside containers.
   - Enforces material-specific rules: **rinse & dry** plastic/metal/glass before Blue bin; **tear clean half for Blue, oily/greasy half for Green** for paper/cardboard.

3. **Bilingual Voice Assistant (Tamil தமிழ் & English)**
   - Speak using the microphone (`ta-IN` / `en-IN` via Web Speech API) or type questions grounded in your latest scan.
   - Plays back natural **Neural TTS** in both **Tamil (`ta-IN-PallaviNeural`)** and **English (`en-IN-NeerjaNeural`)** via `edge-tts` (with automatic browser `speechSynthesis` fallback if offline).

4. **Household vs. Institution Mode**
   - Toggle live between **Household Mode** (kitchen/home tips, composting, kabadiwala prep) and **Institution Mode** (campus/office/canteen segregation, audit logs, CSV export).

5. **100% Real Dataset & Transparent Metrics (Zero Fake Data)**
   - Real dataset downloaded from Hugging Face: **`keremberke/garbage-object-detection`** (Roboflow *GARBAGE CLASSIFICATION 3*, **CC BY 4.0**, **10,464 images**, **74,090 bounding boxes**, **5,383 multi-object images**).
   - Live **Dataset & Models** tab displays exact computed counts, real EDA charts, training curves, confusion matrix, and Precision-Recall curves.
   - Live **Audit Dashboard** persists every real scan in local SQLite (`data/app.db`) with CSV export.

---

## 🔑 Where to Attach Your Gemini API Key

EcoSort AI works **100% offline/locally without any API key**. To enable **Gemini Vision Deep Check** and **full conversational Tamil & English AI answers**:

### Option A — Permanent (Recommended)
Open this file in the project root:
```
d:\CONTRIBUTION-REPO\waste segregation 3\.env
```
Paste your key (get one at [Google AI Studio](https://aistudio.google.com/apikey)) on line 6:
```env
GEMINI_API_KEY=AIzaSyYourActualKeyHere
```
Save the file and restart `run_app.bat` (or the `uvicorn` server).

### Option B — Live Browser Session (No Restart Needed)
Click the **`Local AI (Add Key)`** badge in the top-right corner of the app, paste your key into the modal, and click **Save & Test**. (Stored only in your browser's `localStorage` and sent via header per request.)

---

## 🚀 How to Run the Application

### One-Click Start (Windows)
Double-click **`run_app.bat`** — then open:
```
http://127.0.0.1:8000
```

### Manual Start (PowerShell)
```powershell
$env:TMP = "d:\CONTRIBUTION-REPO\waste segregation 3\.cache\tmp"
$env:TEMP = "d:\CONTRIBUTION-REPO\waste segregation 3\.cache\tmp"
$env:YOLO_CONFIG_DIR = "d:\CONTRIBUTION-REPO\waste segregation 3\.cache\yolo"
$env:TORCH_HOME = "d:\CONTRIBUTION-REPO\waste segregation 3\.cache\torch"
$env:MPLCONFIGDIR = "d:\CONTRIBUTION-REPO\waste segregation 3\.cache\matplotlib"
& "C:\Users\KiTE\venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

---

## 🧪 Reproducing the Data Pipeline & Training

```powershell
# 1. Extract dataset, convert COCO -> YOLO, build real crop dataset, generate EDA charts
& "C:\Users\KiTE\venv\Scripts\python.exe" scripts\01_prepare_dataset.py

# 2. Train PyTorch MobileNetV3-Small Food/Organic Contamination Classifier
& "C:\Users\KiTE\venv\Scripts\python.exe" scripts\02_train_contamination.py

# 3. Fine-tune YOLOv8n Multi-Object Waste Detector & evaluate on held-out split
& "C:\Users\KiTE\venv\Scripts\python.exe" scripts\03_train_yolo.py
```

### Honest Dataset Note
While preparing the downloaded Roboflow `GARBAGE CLASSIFICATION 3` zip splits (`train.zip` / `valid.zip` / `test.zip`), we verified that the upstream `test.zip` split is non-stratified (missing `glass` annotations and containing only `20 cardboard` and `49 biodegradable` boxes; `valid.zip` contains only `33 paper` boxes). Therefore:
- For the **Food/Organic Contamination Classifier**, crops were re-split **70/15/15 strictly grouped by source image ID** (zero leakage across splits, balanced evaluation).
- For the **YOLOv8n detector**, we report **real per-class evaluation metrics** directly from `ultralytics` so judges can see exact strengths and limitations honestly.
- Weight and CO₂e numbers shown in the dashboard are clearly labeled **approximate educational estimates**, not certified carbon audits.

---

## 📁 Project Structure

```
waste segregation 3/
├── .env                          # <-- Add your GEMINI_API_KEY here
├── .env.example
├── run_app.bat                   # One-click Windows launcher
├── requirements.txt
├── backend/
│   ├── runtime.py                # Keeps caches & .pydeps cleanly on D: drive
│   ├── config.py                 # Paths & live .env config
│   ├── knowledge_base.py         # Bilingual EN/Tamil SWM 2016 disposal guide
│   ├── detector.py               # Dual-YOLO + MobileNetV3 + Spatial IoU contamination check
│   ├── gemini_service.py         # Optional Gemini Vision + bilingual chat (graceful fallback)
│   ├── tts_service.py            # Neural Tamil & English TTS (edge-tts)
│   ├── database.py               # SQLite real scan logs & analytics
│   └── main.py                   # FastAPI REST API + static frontend server
├── frontend/
│   ├── index.html                # Sleek dark eco-tech bilingual UI
│   ├── styles.css
│   └── app.js                    # Camera, upload, bbox view, voice mic, TTS, charts
├── scripts/
│   ├── 01_prepare_dataset.py
│   ├── 02_train_contamination.py
│   └── 03_train_yolo.py
├── data/
│   ├── raw/                      # Downloaded HF zips & extracted COCO data
│   ├── yolo_dataset/             # YOLO format images/labels + data.yaml
│   ├── contamination_dataset/    # Real object crops (food_organic / clean_recyclable)
│   ├── reports/                  # Real EDA, training, & evaluation plots + summary JSON
│   ├── samples/                  # 6 real multi-object food+recyclable demo test images
│   └── app.db                    # SQLite scan audit log
└── models/
    ├── pretrained/               # yolov8n-waste-12cls-best.pt (CC BY 4.0)
    └── trained/
        ├── contamination_cls.pt  # Our trained MobileNetV3-Small weights
        ├── waste_yolo/           # Our fine-tuned YOLOv8n weights & plots
        └── model_metrics.json    # Real evaluation metrics JSON
```
