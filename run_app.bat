@echo off
title EcoSort AI — Smart Waste Segregation Assistant
cd /d "%~dp0"
set TMP=D:\requirement\cache\tmp
set TEMP=D:\requirement\cache\tmp
set YOLO_CONFIG_DIR=D:\requirement\cache\yolo
set TORCH_HOME=D:\requirement\cache\torch
set MPLCONFIGDIR=D:\requirement\cache\matplotlib
echo Starting EcoSort AI on http://127.0.0.1:8000 ...
echo Press Ctrl+C to stop.
"C:\Users\KiTE\venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
