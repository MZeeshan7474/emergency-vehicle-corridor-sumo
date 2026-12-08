@echo off
rem Opens the SUMO window and runs the learned policy, using the project environment.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The environment does not exist yet. Run setup_env.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_demo.py --method learned
pause
