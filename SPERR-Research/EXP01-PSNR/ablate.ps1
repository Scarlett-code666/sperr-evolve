param([string]$Field="Uf48.bin.f32")
$ErrorActionPreference="Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $py=Join-Path $HOME ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
    & $py run.py --out ablate-A --fields $Field --cases A1,A2,A3,A4,A5 --psnr 55,65,70,75,85 --bpp ""
    if($LASTEXITCODE){throw "ablation failed"}
} finally {Pop-Location}
