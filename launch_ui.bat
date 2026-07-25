@echo off
cd /d "%~dp0"
py ui.py
if errorlevel 1 pause
