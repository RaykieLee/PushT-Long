@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
py -3.12 -c "import sys;sys.exit(sys.maxsize<2**32)" >nul 2>&1
if not errorlevel 1 (
    py -3.12 setup_demo.py %*
    goto done
)
py -3.11 -c "import sys;sys.exit(sys.maxsize<2**32)" >nul 2>&1
if not errorlevel 1 (
    py -3.11 setup_demo.py %*
    goto done
)
python setup_demo.py %*
:done
if errorlevel 1 (
   echo Please use 64-bit Python 3.11 or 3.12. See README.md for details.
   pause
   exit /b 1
)
exit /b 0
