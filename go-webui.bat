@echo off
chcp 65001 >nul
setlocal
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"
set "PATH=%SCRIPT_DIR%;%SCRIPT_DIR%\runtime;%PATH%"
if defined LIBTORCH set "PATH=%LIBTORCH%\lib;%PATH%"
set "NVC_EXE=%SCRIPT_DIR%\nvc.exe"
if not exist "%NVC_EXE%" set "NVC_EXE=%SCRIPT_DIR%\target\release\nvc.exe"
if not exist "%NVC_EXE%" (
    echo Build nvc.exe first according to README.md.
    pause
    exit /b 1
)
"%NVC_EXE%" serve --port 7897 --open %*
set "NVC_STATUS=%ERRORLEVEL%"
pause
exit /b %NVC_STATUS%
