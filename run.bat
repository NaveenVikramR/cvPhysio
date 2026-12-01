@echo off
rem One-click launcher for the cvPhysio Streamlit app (Windows).
rem Usage: run.bat            -> opens the app in your browser
rem        run.bat -- --scorer classifier   (extra args go to app.py)
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [cvPhysio] No virtual environment found at .venv\
  echo Create it first ^(docs\laptop_setup.md, steps 1-2^):
  echo     python -m venv .venv
  echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
  exit /b 1
)
if not exist "models\pose_landmarker_lite.task" (
  echo [cvPhysio] Missing models\pose_landmarker_lite.task ^(~5.8 MB^).
  echo Download it from:
  echo     https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
  echo and save it as models\pose_landmarker_lite.task ^(docs\laptop_setup.md, step 3^).
  exit /b 1
)

echo [cvPhysio] Starting... the app opens in your browser (default http://localhost:8501)
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false %*
