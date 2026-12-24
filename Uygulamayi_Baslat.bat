@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run uygulama.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
pause
