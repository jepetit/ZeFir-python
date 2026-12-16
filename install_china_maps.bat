@echo off
REM Adds the official boundaries of China (cnmaps package, about 450 MB) to an existing
REM ZeFir installation (run install_windows.bat first).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ZeFir is not installed yet: double-click install_windows.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install cnmaps || (echo cnmaps could not be installed. & pause & exit /b 1)
echo.
echo Done. In ZeFir: Trajectories tab, Map background, tick "China - official boundaries (cnmaps)".
pause
