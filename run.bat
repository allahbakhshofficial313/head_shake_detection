@echo off
echo Installing required libraries...
python -m pip install -r requirements.txt

echo.
echo Starting the app...
python apps.py

pause