@echo off
setlocal
title VFI Action Clip Studio - Interactive Cutter
echo =======================================================
echo Memulai VFI Action Clip Studio (Port: 8505)...
echo =======================================================

python "%~dp0scripts\00_interactive_cutter.py" --open-browser
set "cutter_exit=%ERRORLEVEL%"
pause
exit /b %cutter_exit%
