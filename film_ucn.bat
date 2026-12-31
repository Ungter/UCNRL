@echo off
rem Films your nights in Ultimate Custom Night. Leave this window open and play; Ctrl+C (or closing the game and then this window) ends it.
title UCN film
cd /d "%~dp0"
.venv\Scripts\python.exe -m ucnrl.bridge.film %*
pause
