@echo off
rem Double-cliquer : donner le nom d'une chaine Twitch, le clippeur fait le reste.
rem (dernier live termine, telechargement, clips, puis ouverture du dossier des clips)
cd /d "%~dp0"
set PYTHONUTF8=1
echo.
echo   CLIPPEUR TWITCH
echo   Nom de la chaine Twitch, par exemple vlad_cka
echo   (plusieurs chaines : separees par un espace ; Entree seule = les memes que la derniere fois)
echo.
set "CHAINES="
set /p "CHAINES=  Chaine : "
echo.
.\.venv\Scripts\python.exe -m clippeur_twitch automatique %CHAINES%
echo.
if exist output start "" "%~dp0output"
pause
