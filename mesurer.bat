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
echo docker run ... python src/reference_detection.py --modele %MODELE%%RESTE%
docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/reference_detection.py --modele %MODELE%%RESTE%
popd
endlocal
