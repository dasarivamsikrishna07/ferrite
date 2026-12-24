# Experiment 01: which "modern" transformer upgrades matter at small scale?
#
# Runs every variant of the ablation one after another with train_char, then copies each run's
# log.csv / run.txt / samples.txt into data/ next to this script (runs/ itself is git-ignored).
#
#   powershell -File docs/experiments/01-modern-upgrades/run.ps1 [-Steps 2500] [-Only baseline-s1337,rope]
#
# Runs can go in parallel lanes (each its own -Only list); set RAYON_NUM_THREADS per lane. Thread count
# does not change results: every kernel sums in a fixed order (checked: 4 vs 12 threads give
# byte-identical checkpoints).
#
# Safe to re-run at any time: train_char resumes each run from runs/a01/<id>/ckpt.safetensors and a
# finished run is skipped, so a run killed by the OS (memory pressure) just continues.

param(
    [int]$Steps = 2000,
    [string[]]$Only = @(),
    [string]$Exe = "target-agent\release\examples\train_char.exe"
)
# not "Stop": in Windows PowerShell a native program's stderr line would abort the loop
$ErrorActionPreference = "Continue"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
# "-Only a,b" arrives as one string under powershell -File: split it
$Only = @($Only | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$data = Join-Path $PSScriptRoot "data"
New-Item -ItemType Directory -Force $data, "runs\a01" | Out-Null

# id -> extra train_char flags. Every run: same data order, steps, batch 16x128, LR schedule;
# --match-params sizes the MLP so each variant has the baseline's parameter count (within 0.6%).
$runs = [ordered]@{
    "baseline-s1337" = @()
    "baseline-s1"    = @("--seed", "1")
    "baseline-s2"    = @("--seed", "2")
    "rmsnorm"        = @("--norm", "rms")
    "rope"           = @("--pos", "rope")
    "swiglu"         = @("--mlp", "swiglu")
    "gqa"            = @("--kv-heads", "2")
    "llama"          = @("--llama", "--kv-heads", "2")
}

# Work queue: several copies of this script ("lanes") can run at once; each claims the next free run
# with runs\a01\<id>.claim (holding its PID). A claim whose process is gone is taken over.
function Claim([string]$id) {
    $claim = "runs\a01\$id.claim"
    for ($try = 0; $try -lt 2; $try++) {
        try {
            $fs = [IO.File]::Open((Join-Path $root $claim), "CreateNew", "Write")
            $b = [Text.Encoding]::ASCII.GetBytes("$PID"); $fs.Write($b, 0, $b.Length); $fs.Close()
            return $true
        } catch {
            $owner = Get-Content $claim -ErrorAction SilentlyContinue
            if ($owner -and (Get-Process -Id ([int]$owner) -ErrorAction SilentlyContinue)) { return $false }
            Remove-Item $claim -Force -ErrorAction SilentlyContinue  # stale: its lane died
        }
    }
    return $false
}

foreach ($id in $runs.Keys) {
    if ($Only.Count -and -not ($Only -contains $id)) { continue }
    $done = "runs\a01\$id\log.csv"
    if ((Test-Path $done) -and (Get-Content $done -Tail 1).Split(",")[0] -eq "$Steps") {
        foreach ($f in "log.csv", "run.txt", "samples.txt") { Copy-Item "runs\a01\$id\$f" (Join-Path $data "$id.$f") -Force }
        continue
    }
    if (-not (Claim $id)) { Write-Host "=== $id is claimed by another lane"; continue }
    $out = "runs\a01\$id"
    $flags = @("data\django_docs.txt", "--steps", "$Steps", "--out", $out, "--match-params") + $runs[$id]
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        Write-Host "=== $id (attempt $attempt): train_char $($flags -join ' ')"
        & $Exe @flags 2>&1 | Tee-Object -Append -FilePath "runs\a01\$id.console.log"
        $last = if (Test-Path "$out\log.csv") { (Get-Content "$out\log.csv" -Tail 1).Split(",")[0] } else { "0" }
        if ($last -eq "$Steps") { break }
        Write-Host "=== $id stopped at step $last; resuming"
    }
    foreach ($f in "log.csv", "run.txt", "samples.txt") {
        if (Test-Path "$out\$f") { Copy-Item "$out\$f" (Join-Path $data "$id.$f") -Force }
    }
}
