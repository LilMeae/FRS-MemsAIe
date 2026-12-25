# Sets up everything the bots need. Safe to run again.
#   -DriverOnly   leave PyTorch out: enough for `--model driver`, not for training or AI models
#   -Cpu   install PyTorch without GPU support
#   -Venv  where to put the Python environment (keep it short: long paths break PyTorch on Windows)
param([switch]$DriverOnly, [switch]$Cpu, [string]$Venv = "$HOME\.frs-venv")
$ErrorActionPreference = "Stop"

function Invoke-Checked { param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed" }
}

$py = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    $base = Get-Command python -ErrorAction SilentlyContinue
    if (-not $base) { throw "Python 3.11 or newer is needed: https://www.python.org/downloads/" }
    Invoke-Checked $base.Source @("-m", "venv", $Venv)
}
Invoke-Checked $py @("-c", "import sys; sys.exit(sys.version_info < (3, 11))")

& $py -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('torch') is None)"
if ($LASTEXITCODE -ne 0 -and -not $DriverOnly) {
    $gpu = -not $Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    $build = if ($gpu) { "cu128" } else { "cpu" }
    "Installing PyTorch ($build); the GPU version is a download of about 3 GB."
    Invoke-Checked $py @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/$build")
}
Invoke-Checked $py @("-m", "pip", "install", "numpy", "playwright>=1.50", "pytest")

$env:FRS_VENV = $Venv
& "$PSScriptRoot\frs-ai.cmd" check
if ($LASTEXITCODE -ne 0) { exit 1 }
if ($DriverOnly) { "Ready. Next: .\frs-ai play --model driver" } else { "Ready. Next: .\frs-ai train" }
