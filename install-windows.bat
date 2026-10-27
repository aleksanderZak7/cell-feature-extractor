@echo off
echo [1/3] Creating virtual environment...
py -3.10 -m venv .cellfex

echo [2/3] Activating and installing dependencies...
call .cellfex\Scripts\activate
pip install -e .

echo [3/3] Installing pyradiomics...
pip install pyradiomics==3.0.1 --no-build-isolation

echo.
echo Done! Run ".\.cellfex\Scripts\activate" to activate the environment.