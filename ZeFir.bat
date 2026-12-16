@echo off
REM Starts the ZeFir interface (run install_windows.bat once before).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo ZeFir is not installed yet: double-click install_windows.bat first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m zefir.gui
