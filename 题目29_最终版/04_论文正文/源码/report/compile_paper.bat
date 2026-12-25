@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined TECTONIC_BIN set "TECTONIC_BIN=tectonic"
where "%TECTONIC_BIN%" >nul 2>nul
if errorlevel 1 if exist "%USERPROFILE%\.workbuddy\binaries\tectonic\current\tectonic.exe" set "TECTONIC_BIN=%USERPROFILE%\.workbuddy\binaries\tectonic\current\tectonic.exe"
"%TECTONIC_BIN%" paper_xpinn_multiphysics.tex
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
