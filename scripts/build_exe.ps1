<#
.SYNOPSIS
    Build a Windows executable (relay.exe) using PyInstaller.
.EXAMPLE
    .\scripts\build_exe.ps1
    .\scripts\build_exe.ps1 -OneDir
#>
param(
    [switch]$OneDir,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if (-not $PythonExe) {
    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) {
        $PythonExe = $venvPy
    } else {
        $PythonExe = "python"
    }
}

$pyinstallerCheck = & $PythonExe -m PyInstaller --version 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is not installed in '$PythonExe'. Install it first with: `"$PythonExe`" -m pip install pyinstaller"
}
Write-Host "Using PyInstaller $pyinstallerCheck ($PythonExe)"

$modeFlag = if ($OneDir) { "--onedir" } else { "--onefile" }
$entryScript = Join-Path $RepoRoot "scripts\relay_main.py"

$argsList = @(
    "-m", "PyInstaller",
    "--name", "relay",
    $modeFlag,
    "--console",
    "--clean",
    "--noconfirm",
    "--collect-submodules", "Relay",
    "--collect-submodules", "keyring.backends",
    "--collect-data", "rich",
    "--add-data", "Relay\agent\prompts;Relay\agent\prompts",
    "--add-data", "Relay\providers\capabilities.toml;Relay\providers",
    "--add-data", "Relay\storage\migrations;Relay\storage\migrations",
    $entryScript
)

& $PythonExe @argsList
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE."
}

$artifact = if ($OneDir) {
    Join-Path $RepoRoot "dist\relay\relay.exe"
} else {
    Join-Path $RepoRoot "dist\relay.exe"
}

if (-not (Test-Path $artifact)) {
    throw "Expected build output missing at '$artifact'."
}

Write-Host "Built executable: $artifact"
Write-Host "Run .\scripts\install_windows.ps1 to install it and add it to your User PATH."
