@echo off
cd /d "%~dp0"
echo AMS-FracNet prototipi baslatiliyor... Tarayici birazdan acilacak. Kapatmak icin bu pencereyi kapatin.
"..\kod\.venv\Scripts\python.exe" app.py
pause
