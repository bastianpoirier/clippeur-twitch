@echo off
rem Glisser une video sur ce fichier : les clips arrivent dans output\
cd /d "%~dp0"
.\.venv\Scripts\python.exe -m clippeur_twitch clipper %1
pause
