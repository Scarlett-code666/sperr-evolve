param([string]$Field="Uf48.bin.f32")
$ErrorActionPreference="Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $py=Join-Path $HOME ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
    & $py run.py --out ablate-B --fields $Field --cases B1,B23,B4,B5 --bpp 0.25,0.5,0.75,1,2 --psnr ""
    if($LASTEXITCODE){throw "ablation failed"}
} finally {Pop-Location}
