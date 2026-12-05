<#
.SYNOPSIS
    Install relay.exe into per-user LocalAppData and configure Windows User PATH.
.EXAMPLE
    .\scripts\install_windows.ps1
    .\scripts\install_windows.ps1 -Uninstall
#>
param(
    [string]$SourcePath = "",
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Relay"),
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Get-UserPathEntries {
    $raw = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $raw) {
        return @()
    }
    return @($raw -split ";" | Where-Object { $_ -and $_.Trim() -ne "" })
}

if ($Uninstall) {
    $entries = Get-UserPathEntries
    $filtered = @($entries | Where-Object { $_.TrimEnd("\") -ine $InstallDir.TrimEnd("\") })
    if ($filtered.Count -ne $entries.Count) {
        [Environment]::SetEnvironmentVariable("Path", ($filtered -join ";"), "User")
        Write-Host "Removed '$InstallDir' from User PATH."
    } else {
        Write-Host "'$InstallDir' was not present in User PATH."
    }
    if (Test-Path $InstallDir) {
        Remove-Item -Recurse -Force $InstallDir
        Write-Host "Removed directory '$InstallDir'."
    }
    Write-Host "Relay uninstalled."
    exit 0
}

if (-not $SourcePath) {
    $oneFile = Join-Path $RepoRoot "dist\relay.exe"
    $oneDir = Join-Path $RepoRoot "dist\relay"
    if (Test-Path $oneFile -PathType Leaf) {
        $SourcePath = $oneFile
    } elseif (Test-Path (Join-Path $oneDir "relay.exe") -PathType Leaf) {
        $SourcePath = $oneDir
    } else {
        throw "No build artifact found in 'dist\'. Run .\scripts\build_exe.ps1 first or pass -SourcePath."
    }
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

if (Test-Path $SourcePath -PathType Container) {
    Copy-Item -Path (Join-Path $SourcePath "*") -Destination $InstallDir -Recurse -Force
} elseif (Test-Path $SourcePath -PathType Leaf) {
    Copy-Item -Path $SourcePath -Destination (Join-Path $InstallDir "relay.exe") -Force
} else {
    throw "Source artifact not found at '$SourcePath'."
}

$installedExe = Join-Path $InstallDir "relay.exe"
if (-not (Test-Path $installedExe)) {
    throw "Expected installed binary not found at '$installedExe'."
}

$entries = Get-UserPathEntries
$alreadyPresent = $entries | Where-Object { $_.TrimEnd("\") -ine "" -and $_.TrimEnd("\") -ieq $InstallDir.TrimEnd("\") }
if (-not $alreadyPresent) {
    $updated = (@($entries) + $InstallDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $updated, "User")
    Write-Host "Added '$InstallDir' to User PATH."
} else {
    Write-Host "'$InstallDir' is already in User PATH."
}

$sessionEntries = @($env:Path -split ";" | Where-Object { $_ -and $_.Trim() -ne "" })
if (-not ($sessionEntries | Where-Object { $_.TrimEnd("\") -ieq $InstallDir.TrimEnd("\") })) {
    $env:Path = "$env:Path;$InstallDir"
}

Write-Host "Installed relay.exe -> $installedExe"
Write-Host "Open a new terminal (or run 'relay --version' here) to verify."
