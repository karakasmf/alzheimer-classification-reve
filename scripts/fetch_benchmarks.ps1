# Clone the foundation-model repositories used by the benchmarks at the commits the
# wrappers were written against. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_benchmarks.ps1
$ErrorActionPreference = "Stop"

function Clone-At([string]$Url, [string]$Dir, [string]$Commit) {
    if (Test-Path (Join-Path $Dir ".git")) {
        Write-Host "[skip] $Dir already exists"
    } else {
        git clone $Url $Dir
        if ($LASTEXITCODE -ne 0) { throw "git clone failed: $Url" }
    }
    git -C $Dir checkout --quiet $Commit
    if ($LASTEXITCODE -ne 0) { throw "git checkout failed: $Dir @ $Commit" }
    Write-Host "[ok] $Dir @ $Commit"
}

Clone-At "https://github.com/ycq091044/BIOT"    "benchmark/BIOT/repo"   "d138e32634e52ae9fa6ec98ac9c4087b14ca869a"
Clone-At "https://github.com/935963004/LaBraM" "benchmark/LaBraM/repo" "c431221e6cfd23dbfa9950e0180682fb322b0548"
Clone-At "https://github.com/DL4mHealth/LEAD"  "benchmark/LEAD/repo"   "ec35aadb1bc068fcacdcd8d036964514ca2a708f"

Write-Host ""
Write-Host "Checkpoints:"
Write-Host "  BIOT   : included in the BIOT repository (pretrained-models/EEG-six-datasets-18-channels.ckpt)"
Write-Host "  LaBraM : included in the LaBraM repository (checkpoints/labram-base.pth)"
Write-Host "  LEAD   : download the LEADv2 P-Base checkpoint as described in the LEAD repository README"
Write-Host "           and save it as benchmark/LEAD/checkpoints/checkpoint.pth (or set LEAD_CKPT)"
