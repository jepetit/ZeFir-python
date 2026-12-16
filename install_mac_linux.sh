#!/bin/sh
# ZeFir (Python) - installation for macOS / Linux, without Spyder or Anaconda.
# Requirement: Python 3.9 or newer. Run once:  sh install_mac_linux.sh
# Then start ZeFir with:  .venv/bin/zefir-gui
cd "$(dirname "$0")" || exit 1
python3 -m venv .venv || { echo "Could not create the environment"; exit 1; }
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gui]" || { echo "Installation failed"; exit 1; }
python -m pip install cartopy openpyxl scikit-learn || echo "Optional libraries not installed: maps will have no coastlines."
printf "Install the official boundaries of China (cnmaps, about 450 MB)? [y/N] "
read -r CNMAPS
case "$CNMAPS" in
    [yY]*) python -m pip install cnmaps || echo "cnmaps could not be installed: run '.venv/bin/pip install cnmaps' later." ;;
esac
echo "Installation finished. Start ZeFir with:  $(pwd)/.venv/bin/zefir-gui"
