@echo off
cd /d "%~dp0"
echo Starting local manual test-set labeler...
echo URL: http://127.0.0.1:8765/  (a browser window should open automatically)
echo Press Ctrl+C in this window to stop the labeler.
echo.
if exist "..\..\.venv\Scripts\python.exe" (
    "..\..\.venv\Scripts\python.exe" label_server.py
) else (
    python label_server.py
)
pause
