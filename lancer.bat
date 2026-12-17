@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title Mon IA Locale
set PYTHONUTF8=1

rem --- 1. Python (de preference une version recente mais stable : libzim n'a pas toujours de paquet pour les toutes dernieres) ---
set "PY="
call :chercher_python
if defined PY goto python_ok

echo Python est introuvable sur cet ordinateur.
choice /c ON /m "Voulez-vous l'installer automatiquement (environ 25 Mo, sans droits administrateur) ? O = oui, N = non"
if errorlevel 2 (
    echo Installez Python depuis https://www.python.org/downloads/ en cochant "Add python.exe to PATH", puis relancez ce fichier.
    pause
    exit /b 1
)
call :installer_python
call :chercher_python
if not defined PY (
    echo L'installation de Python a echoue. Installez-le depuis https://www.python.org/downloads/
    echo en cochant "Add python.exe to PATH", puis relancez ce fichier.
    pause
    exit /b 1
)
:python_ok

rem --- 2. Environnement virtuel ---
if not exist ".venv\Scripts\python.exe" (
    echo Creation de l'environnement virtuel...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Impossible de creer l'environnement virtuel.
        pause
        exit /b 1
    )
)
call ".venv\Scripts\activate.bat"

rem --- 3. Dependances (installees une seule fois, ou si requirements.txt change) ---
if not exist ".venv\requirements.installe" goto installer
fc /b requirements.txt ".venv\requirements.installe" >nul 2>nul
if errorlevel 1 goto installer
goto ollama

:installer
echo Installation des dependances (quelques minutes la premiere fois)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Echec de l'installation des dependances.
    pause
    exit /b 1
)
copy /y requirements.txt ".venv\requirements.installe" >nul

rem --- 4. Ollama et modeles ---
:ollama
where ollama >nul 2>nul
if errorlevel 1 (
    echo Ollama est introuvable. Installez-le depuis https://ollama.com/download puis relancez ce fichier.
    pause
    exit /b 1
)
ollama list >nul 2>nul
if errorlevel 1 (
    echo Demarrage d'Ollama...
    start "" /min ollama serve
    timeout /t 6 /nobreak >nul
)
ollama list | findstr /i /c:"llama3.1" >nul
if errorlevel 1 (
    echo Telechargement du modele llama3.1...
    ollama pull llama3.1
)
ollama list | findstr /i /c:"nomic-embed-text" >nul
if errorlevel 1 (
    echo Telechargement du modele nomic-embed-text...
    ollama pull nomic-embed-text
)

rem --- 5. Dossiers et polices (Poppins et Inter Black, telechargees une seule fois) ---
if not exist "textes" mkdir "textes"
if not exist "zims" mkdir "zims"
if not exist "polices" mkdir "polices"
set "BASE=https://raw.githubusercontent.com/google/fonts/main/ofl"
call :police "Poppins-Regular.ttf"  "%BASE%/poppins/Poppins-Regular.ttf"
call :police "Poppins-Italic.ttf"   "%BASE%/poppins/Poppins-Italic.ttf"
call :police "Poppins-Medium.ttf"   "%BASE%/poppins/Poppins-Medium.ttf"
call :police "Poppins-SemiBold.ttf" "%BASE%/poppins/Poppins-SemiBold.ttf"
call :police "Poppins-Bold.ttf"     "%BASE%/poppins/Poppins-Bold.ttf"
call :police "Inter-Black.ttf"      "%BASE%/inter/Inter[opsz,wght].ttf"

rem --- 6. Lancement ---
echo Lancement de Mon IA Locale...
python chatbot_web.py
if errorlevel 1 (
    echo.
    echo Le programme s'est arrete avec une erreur.
)
pause
exit /b 0

rem --- Sous-programme : telecharge une police si elle n'est pas deja dans "polices" ---
:police
if exist "polices\%~1" exit /b 0
where curl >nul 2>nul
if errorlevel 1 (
    echo curl est introuvable : la police %~1 n'a pas pu etre telechargee. Une police par defaut sera utilisee.
    exit /b 1
)
echo Telechargement de la police %~1...
curl -gfsSL --max-time 120 -o "polices\%~1.tmp" "%~2"
if errorlevel 1 (
    echo   Echec du telechargement de %~1. Une police par defaut sera utilisee.
    del "polices\%~1.tmp" >nul 2>nul
    exit /b 1
)
move /y "polices\%~1.tmp" "polices\%~1" >nul
exit /b 0

rem --- Sous-programme : cherche un Python utilisable (3.10 ou plus) et le range dans la variable PY ---
:chercher_python
set "PY="
where py >nul 2>nul
if not errorlevel 1 (
    for %%v in (3.13 3.12 3.11 3.10) do (
        if not defined PY (
            py -%%v -c "import sys" >nul 2>nul
            if not errorlevel 1 set "PY=py -%%v"
        )
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
exit /b 0

rem --- Sous-programme : telecharge et installe Python 3.12 pour l'utilisateur courant (sans droits administrateur) ---
:installer_python
where curl >nul 2>nul
if errorlevel 1 exit /b 1
set "INSTALLEUR=%TEMP%\python-3.12.10-amd64.exe"
echo Telechargement de Python 3.12...
curl -fsSL --max-time 600 -o "%INSTALLEUR%" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
if errorlevel 1 (
    echo Echec du telechargement de Python.
    del "%INSTALLEUR%" >nul 2>nul
    exit /b 1
)
echo Installation de Python 3.12 (patientez, cela peut prendre une minute)...
start "" /wait "%INSTALLEUR%" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_launcher=1
del "%INSTALLEUR%" >nul 2>nul
exit /b 0
