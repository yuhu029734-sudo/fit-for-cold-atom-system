@echo off
setlocal
rem Launch Fit for Cold Atom System (Unified Launcher Hub).
set "SCRIPT_DIR=%~dp0"
set "SELECTED_PY="

for %%P in (
    "%SCRIPT_DIR%.venv\Scripts\python.exe"
    "%SCRIPT_DIR%..\.venv-sequenceui\Scripts\python.exe"
    "C:\ProgramData\Anaconda3\envs\weiyi\python.exe"
    "E:\ProgramData\Anaconda3\envs\weiyi\python.exe"
    "E:\weiyi\.venv-local\Scripts\python.exe"
) do (
    if exist "%%~P" (
        set "SELECTED_PY=%%~P"
        goto found
    )
)

for /f "delims=" %%I in ('where python.exe 2^>nul') do (
    echo %%I | findstr /i "WindowsApps" >nul
    if errorlevel 1 (
        set "SELECTED_PY=%%I"
        goto found
    )
)

echo ERROR: Could not find a usable Python environment with numpy/scipy/matplotlib/Pillow/tkinter.
pause
exit /b 2

:found
for %%D in ("%SELECTED_PY%") do set "PY_DIR=%%~dpD"
if exist "%PY_DIR%conda-meta" (
    set "PATH=%PY_DIR%;%PY_DIR%Library\mingw-w64\bin;%PY_DIR%Library\bin;%PY_DIR%DLLs;%PATH%"
)
echo Python: %SELECTED_PY%
set "PYTHONIOENCODING=utf-8"
cd /d "%SCRIPT_DIR%"
"%SELECTED_PY%" -B -X utf8 -m cold_atom_fit %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
