# Build the RecordME installer: PyInstaller bundle -> licensed-content check -> Inno Setup.
# Run from anywhere:  pwsh installer/build.ps1  [-SkipPyInstaller]
# Output: dist/installer/RecordME-Setup-<version>.exe
param([switch]$SkipPyInstaller)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root ".venv\Scripts\python.exe"
$version = (& $py -c "import recordme; print(recordme.__version__)").Trim()

if (-not $SkipPyInstaller) {
    & $py -m PyInstaller recordme.spec --noconfirm
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
}

$bundle = Join-Path $root "dist\RecordME"
if (-not (Test-Path (Join-Path $bundle "RecordME.exe"))) { throw "dist\RecordME\RecordME.exe missing" }

# Licensed or user content must never ship: VS3 presets (.fst), the VS3 folder, audio files,
# user presets. Fail the build if any is found in the bundle.
$bad = Get-ChildItem $bundle -Recurse -File | Where-Object {
    $_.Extension -in ".fst", ".wav", ".mp3", ".flac" -or
    $_.FullName -match "VOCAL SAUCE|\\presets\\"
}
if ($bad) {
    $bad | ForEach-Object { Write-Host "licensed/user content in bundle: $($_.FullName)" }
    throw "bundle check failed"
}
if (Get-ChildItem $bundle -Recurse -Directory | Where-Object { $_.Name -in "librosa", "numba", "llvmlite" }) {
    throw "librosa stack found in bundle"
}

$iscc = @(
    (Get-Command iscc -ErrorAction SilentlyContinue).Source,
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 (ISCC.exe) not found. Install it from jrsoftware.org." }

& $iscc "/DAppVersion=$version" (Join-Path $PSScriptRoot "RecordME.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC failed" }
Get-Item (Join-Path $root "dist\installer\RecordME-Setup-$version.exe") |
    ForEach-Object { "{0}  {1:N1} MB" -f $_.FullName, ($_.Length / 1MB) }
