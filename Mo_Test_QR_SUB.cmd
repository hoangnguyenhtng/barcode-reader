@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0dist\QRSub_Update\CodeReader_Studio\CodeReader_Studio.exe" (
    start "" "%~dp0dist\QRSub_Update\CodeReader_Studio\CodeReader_Studio.exe" --open "%~dp0Test QR SUB" %*
) else if exist "%~dp0dist\CodeReader_Studio\CodeReader_Studio.exe" (
    start "" "%~dp0dist\CodeReader_Studio\CodeReader_Studio.exe" --open "%~dp0Test QR SUB" %*
) else if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0read_code_gui.py" --open "%~dp0Test QR SUB"
) else (
    echo Python environment .venv was not found.
    echo Run: python -m venv .venv
    echo Then: .venv\Scripts\python.exe -m pip install -r requirements-modern.txt -c constraints-modern.txt
    pause
    exit /b 1
)
