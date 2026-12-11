@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
set PYTHONUTF8=1
cd /d D:\Projects\rtchat
.venv-julia2\Scripts\python.exe scripts\bench_julia2.py
