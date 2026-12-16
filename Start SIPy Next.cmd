@echo off
set "SIPY_PYTHON=%~dp0..\work\python310\python.exe"
if not exist "%SIPY_PYTHON%" (
  echo Local Python runtime missing. Install requirements.txt and run python run.py.
  pause
  exit /b 1
)
"%SIPY_PYTHON%" "%~dp0run.py" %*
