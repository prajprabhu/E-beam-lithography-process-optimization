@echo off
rem Launch the interactive Bayesian-optimisation dashboard (Windows).
rem
rem   launch_app.bat                    http://localhost:8050, opens in the default browser
rem   launch_app.bat --port 8060        any option of "python -m bo.app" is passed through
rem
rem Uses the conda environment named in TWINLITHO_ENV (default: twinlitho) if conda is available,
rem otherwise the python already on the PATH. Double-click it, or run it from a terminal
rem (Anaconda Prompt works best). Stop the dashboard with Ctrl+C.
setlocal

cd /d "%~dp0code"

if "%TWINLITHO_ENV%"=="" set "TWINLITHO_ENV=twinlitho"
where conda >nul 2>nul
if %ERRORLEVEL%==0 (
    call conda activate %TWINLITHO_ENV% >nul 2>nul
    if errorlevel 1 echo Conda environment %TWINLITHO_ENV% not found; using the python on the PATH.
)

where python
python -m bo.app --open %*
if errorlevel 1 pause
endlocal
