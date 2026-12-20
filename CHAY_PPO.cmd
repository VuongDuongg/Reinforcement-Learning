@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul 2>&1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo ==============================================================================
echo       XE TU LAI NE VAT CAN CAO TOC - THUAT TOAN PPO (NGUYEN HONG THAI)
echo ==============================================================================

if not exist ".venv-highway\Scripts\python.exe" (
    echo.
    echo [THONG BAO] Chua tim thay moi truong ao Python .venv-highway!
    echo Vui long chay file CAI_DAT_MOI_TRUONG.cmd truoc.
    echo.
    pause
    exit /b 1
)

if not exist "highway_project\models\ppo_model.pth" (
    echo.
    echo [KHOI TAO] Chua co checkpoint PPO. Dang tu dong huan luyen mo hinh moi...
    ".venv-highway\Scripts\python.exe" -m highway_project.train_ppo --episodes 30
    if errorlevel 1 goto failed
)

echo.
echo [DANG KHOI DONG] Dang mo giao dien mo phong voi thuat toan PPO-Clip...
if "%~1"=="" (
    ".venv-highway\Scripts\python.exe" -m highway_project.run --algo ppo --mode agent --auto-reset
) else (
    ".venv-highway\Scripts\python.exe" -m highway_project.run --algo ppo --mode agent --auto-reset %*
)
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo [LOI] Chuong trinh gap su co trong qua trinh thuc thi.
pause
exit /b 1
