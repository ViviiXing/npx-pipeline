@echo off
rem Short command for the pipeline, e.g.:  .\run --step status
"%~dp0.venv\Scripts\python.exe" "%~dp0pipeline.py" %*
