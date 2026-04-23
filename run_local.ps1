param(
  [string]$PythonExe = "python",
  [string]$VenvDir = ".venv",
  [string]$OutDir = "outputs",
  [int]$CvFolds = 5,
  [double]$ThresholdStep = 0.001
)

$ErrorActionPreference = "Stop"

Write-Host "==> Creating venv: $VenvDir"
& $PythonExe -m venv $VenvDir

$venvPython = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "==> Upgrading pip"
& $venvPython -m pip install --upgrade pip

Write-Host "==> Installing requirements (local minimal)"
& $venvPython -m pip install -r requirements-local.txt

Write-Host "==> Training + predicting"
& $venvPython scripts/train_and_predict.py `
  --train_csv train.csv `
  --test_csv test.csv `
  --submit_sample_csv submit_sample.csv `
  --out_dir $OutDir `
  --cv_folds $CvFolds `
  --threshold_step $ThresholdStep

Write-Host "==> Done. Submission: $OutDir\submission.csv"
