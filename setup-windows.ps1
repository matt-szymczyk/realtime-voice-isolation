param(
    [ValidateSet("runtime", "train")]
    [string]$Mode = "runtime",
    [string]$Model = ""
)

$ErrorActionPreference = "Stop"
$python = Get-Command py -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python launcher 'py' was not found. Install Python 3.12 first."
}

$version = & py -3.12 -c "import sys; print('.'.join(map(str, sys.version_info[:2])))"
if ($version -ne "3.12") {
    throw "Python 3.12 is required; detected $version."
}

if (-not (Test-Path .venv)) {
    & py -3.12 -m venv .venv
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
$extra = if ($Mode -eq "train") { ".[dev,train]" } else { ".[dev,stream]" }
& $venvPython -m pip install -e $extra

& $venvPython -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
if ($Model) {
    & (Join-Path $PSScriptRoot ".venv\Scripts\rvi.exe") doctor-stream --model $Model
}

Write-Host "RVI $Mode environment is ready."
