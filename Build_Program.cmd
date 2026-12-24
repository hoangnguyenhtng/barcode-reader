@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create .venv and install requirements.txt and requirements-build.txt first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m PyInstaller --noconfirm CodeReader_Studio.spec
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" tools\package_portable.py
if errorlevel 1 exit /b 1
echo Ready: CodeReader_Studio_Portable.zip
