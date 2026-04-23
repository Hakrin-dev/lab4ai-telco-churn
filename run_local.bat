@echo off
setlocal enabledelayedexpansion

set VENV_DIR=.venv
set OUT_DIR=outputs

echo ==> Creating venv: %VENV_DIR%
python -m venv %VENV_DIR%
if errorlevel 1 exit /b 1

set PY=%VENV_DIR%\Scripts\python.exe

echo ==> Upgrading pip
"%PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1

echo ==> Installing requirements (local minimal)
"%PY%" -m pip install -r requirements-local.txt
if errorlevel 1 exit /b 1

echo ==> Training + predicting
"%PY%" scripts\train_and_predict.py --train_csv train.csv --test_csv test.csv --submit_sample_csv submit_sample.csv --out_dir %OUT_DIR% --cv_folds 5 --threshold_step 0.001
if errorlevel 1 exit /b 1

echo ==> Done. Submission: %OUT_DIR%\submission.csv
endlocal
