@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\streamlit.exe (
  echo Project environment not found. Follow the setup steps in README.md first.
  pause
  exit /b 1
)
.venv\Scripts\streamlit.exe run app.py
