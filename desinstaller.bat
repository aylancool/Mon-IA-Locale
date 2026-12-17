@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title Desinstallation de Mon IA Locale

echo Ce programme va supprimer ce que lancer.bat a installe :
echo   - l'environnement virtuel .venv ^(gradio, ollama, numpy, libzim^)
echo   - le dossier polices
echo Vos dossiers textes et zims ne seront PAS touches.
echo.
choice /c ON /m "Continuer ? O = oui, N = non"
if errorlevel 2 exit /b 0

echo.
echo Suppression de l'environnement virtuel...
if exist ".venv" rmdir /s /q ".venv"
echo Suppression des polices...
if exist "polices" rmdir /s /q "polices"

echo.
where ollama >nul 2>nul
if errorlevel 1 goto python
choice /c ON /m "Supprimer aussi les modeles Ollama llama3.1 et nomic-embed-text ? O = oui, N = non"
if errorlevel 2 goto python
ollama list >nul 2>nul
if errorlevel 1 (
    start "" /min ollama serve
    timeout /t 6 /nobreak >nul
)
ollama rm llama3.1
ollama rm nomic-embed-text

:python
echo.
if not exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" goto fin
echo Python 3.12 est installe pour votre compte. Ne le supprimez pas s'il sert a autre chose.
choice /c ON /m "Desinstaller Python 3.12 ? O = oui, N = non"
if errorlevel 2 goto fin
where curl >nul 2>nul
if errorlevel 1 (
    echo curl est introuvable : desinstallez Python depuis Parametres, Applications.
    goto fin
)
echo Telechargement de l'outil de desinstallation...
curl -fsSL --max-time 600 -o "%TEMP%\python-uninstall.exe" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
if errorlevel 1 (
    echo Echec du telechargement : desinstallez Python depuis Parametres, Applications.
    goto fin
)
echo Desinstallation de Python 3.12...
start "" /wait "%TEMP%\python-uninstall.exe" /uninstall /quiet
del "%TEMP%\python-uninstall.exe" >nul 2>nul

:fin
echo.
echo Termine. Ollama lui-meme n'est pas desinstalle : utilisez Parametres, Applications si besoin.
pause
exit /b 0
