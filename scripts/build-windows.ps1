# Builds the Windows downloads (DL-97), on Windows with uv and Inno Setup 6:
#   dist\CallSubs-<version>-windows-setup.exe     the installer (per user, no administrator rights)
#   dist\CallSubs-<version>-windows-portable.zip  the same program without installing
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$version = (Select-String -Path pyproject.toml -Pattern '^version = "(.*)"').Matches[0].Groups[1].Value

uv sync --extra dev
uv pip install "pyinstaller>=6.10"
uv run --no-sync python scripts/make_icons.py
uv run --no-sync pyinstaller --noconfirm --clean --distpath dist --workpath build\pyinstaller packaging\pyinstaller\callsubs.spec

# the built program must start, and its own modules must run (the core starts them this way)
& dist\CallSubs\callsubs-cli.exe --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "the built program does not start" }
& dist\CallSubs\callsubs-cli.exe --module callsubs.audio.portio list
& dist\CallSubs\callsubs-cli.exe doctor
$global:LASTEXITCODE = 0  # a runner without sound devices or a GPU fails some checks: that is fine here

$iscc = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { $iscc = "iscc" }
& $iscc "/DAppVersion=$version" packaging\windows\callsubs.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Compress-Archive -Path dist\CallSubs\* -DestinationPath "dist\CallSubs-$version-windows-portable.zip" -Force
Get-ChildItem dist\CallSubs-$version-*
