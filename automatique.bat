@echo off
rem Mode automatique : dernier live termine de la chaine, clips, envoi en brouillon sur TikTok.
rem Exemple : automatique.bat vlad_cka --envoyer
rem Le journal de chaque lancement est ajoute a output\automatique.log.
cd /d "%~dp0"
if not exist output mkdir output
set PYTHONUTF8=1
.\.venv\Scripts\python.exe -m clippeur_twitch automatique %* >> output\automatique.log 2>&1
