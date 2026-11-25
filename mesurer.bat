@echo off
rem Mesure un detecteur (rappel, precision, AP50, cout) sur les matchs de validation, dans Docker.
rem Usage (console cmd, depuis le dossier du depot) : mesurer chemin\du\modele.onnx [options du script]
rem Exemple : mesurer models\yolov8n_soccertrack.onnx --controle
rem Docker Desktop doit etre lance. Les donnees sont cherchees dans ..\data\SoccerTrackV2\mot.
setlocal
rem Dossier du depot, lu avant les shift (shift decale aussi %0)
set DEPOT=%~dp0
if "%~1"=="" (
  echo Usage : mesurer chemin\du\modele.onnx [options]
  exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Desktop n'est pas lance : ouvre-le, attends une trentaine de secondes, puis relance.
  exit /b 1
)
set MODELE=%~1
set MODELE=%MODELE:\=/%
set RESTE=
:boucle
shift
if "%~1"=="" goto lancer
set RESTE=%RESTE% %1
goto boucle
:lancer
pushd "%DEPOT%"
rem Commit du code, avec +modifs si src, scripts ou calibrations ont des modifications non commitees
set COMMIT=inconnu
for /f %%i in ('git rev-parse --short HEAD 2^>nul') do set COMMIT=%%i
git diff --quiet HEAD -- src scripts calibrations 2>nul
if errorlevel 1 set COMMIT=%COMMIT%+modifs
if not "%COMMIT:+modifs=%"=="%COMMIT%" echo Attention : code non commite, la mesure sera notee %COMMIT%
echo docker run ... python src/reference_detection.py --modele %MODELE% --commit %COMMIT%%RESTE%
docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/reference_detection.py --modele %MODELE% --commit %COMMIT%%RESTE%
popd
endlocal
