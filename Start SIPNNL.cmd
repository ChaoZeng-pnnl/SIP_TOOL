@echo off
set "SIPNNL_APP=%~dp0dist_studio\SIPNNL\SIPNNL.exe"
if not exist "%SIPNNL_APP%" (
  echo Build SIPNNL first, or install requirements.txt and run python run.py.
  pause
  exit /b 1
)
"%SIPNNL_APP%" %*
