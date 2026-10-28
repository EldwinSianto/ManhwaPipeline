@echo off
rem Klik dua kali untuk menyalakan aplikasi anotasi (http://localhost:8765). Tutup jendela ini untuk mematikannya.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
start "" http://localhost:8765/
python -u annotate.py --blind ch173 --no-browser
pause
