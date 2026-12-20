@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-highway\Scripts\python.exe" goto missing
if not exist "highway_project\models\reinforce_model.pth" (
    echo Chua co mo hinh REINFORCE, dang huan luyen...
    ".venv-highway\Scripts\python.exe" -m highway_project.train_reinforce
    if errorlevel 1 goto failed
)
echo Dang khoi dong AI REINFORCE (Monte-Carlo Policy-Gradient)...
".venv-highway\Scripts\python.exe" -m highway_project.run --algo reinforce --mode agent --auto-reset %*
if errorlevel 1 goto failed
exit /b
:missing
echo Chua cai moi truong. Chay CAI_DAT_MOI_TRUONG.cmd truoc.
:failed
pause
exit /b 1
