param([string]$Field="Uf48.bin.f32")
$ErrorActionPreference="Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $py=Join-Path $HOME ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
    & $py run.py --out ablate-C --fields $Field --cases stock,Profile,C1,C2,C3,C4,C5,CPU,GPU,Hybrid --psnr 70 --bpp 0.75
    if($LASTEXITCODE){throw "ablation failed"}
} finally {Pop-Location}
