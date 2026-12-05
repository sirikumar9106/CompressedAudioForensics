@echo off
title VoxTrace - local server
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
if not exist models mkdir models
echo === Checking web server packages ===
".venv\Scripts\python.exe" -m pip install -q fastapi "uvicorn[standard]" python-multipart joblib transformers
rem The old lab model (method F) is only needed when neither VoxTrace model is in models\
if not exist models\exp010_sc_wavlm_ft.pt if not exist models\exp010_wavlm_ft.pt if not exist models\compressed_forensics_F.joblib (
  echo === No VoxTrace model found in models\ - see README "Download the models" ===
  echo === Trying the old lab model from EXP-005 features ===
  ".venv\Scripts\python.exe" -m src.app.model_store
)
echo === Starting server: http://127.0.0.1:7860  (close this window to stop) ===
start "" http://127.0.0.1:7860
".venv\Scripts\python.exe" -m uvicorn src.app.server:app --host 127.0.0.1 --port 7860
pause
