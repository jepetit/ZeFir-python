@echo off
REM ---------------------------------------------------------------------------
REM  ZeFir (Python) - installation for Windows, without Spyder or Anaconda.
REM  Requirement: Python 3.9 or newer from https://www.python.org
REM  (tick "Add python.exe to PATH" during its installation).
REM  Double-click this file once. It creates a private Python environment in the
REM  ".venv" folder next to this file and installs ZeFir and its libraries in it.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version >nul 2>nul || (
    echo Python was not found. Install it from https://www.python.org and tick "Add python.exe to PATH".
    pause
    exit /b 1
)
echo Creating the environment in "%~dp0.venv" ...
%PY% -m venv .venv || (echo Could not create the environment. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing ZeFir and its libraries (numpy, scipy, pandas, matplotlib, Qt) ...
python -m pip install -e ".[gui]" || (echo Installation failed. & pause & exit /b 1)
echo Installing optional libraries (map backgrounds, Excel files) ...
python -m pip install cartopy openpyxl scikit-learn || echo Optional libraries not installed: maps will have no coastlines.
echo.
echo Optional: official boundaries of China (national boundary with the South China Sea,
echo provinces) from the cnmaps package. About 450 MB on disk.
set /p CNMAPS="Install the Chinese boundaries (cnmaps)? [y/N] "
if /i "%CNMAPS%"=="y" (
    python -m pip install cnmaps || echo cnmaps could not be installed: run install_china_maps.bat later to retry.
)
echo.
echo Installation finished. Double-click "ZeFir.bat" to start ZeFir.
pause
