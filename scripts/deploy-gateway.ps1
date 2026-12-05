<#
.SYNOPSIS
    Deploys prebuilt aimee-gateway artifacts from dist/linux-x86_64/ to the target VPS.
    Never runs cargo on the VPS.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$HostName,
    [string]$RemoteDir = "/opt/aimee",
    [ValidateSet("binary", "docker-image")]
    [string]$Mode = "binary",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $RepoRoot "dist\linux-x86_64"

if ($Mode -eq "binary") {
    $binPath = Join-Path $DistDir "aimee-gateway"
    $shaPath = Join-Path $DistDir "aimee-gateway.sha256"
    if (-not (Test-Path $binPath) -or -not (Test-Path $shaPath)) {
        throw "Missing prebuilt binary or checksum in $DistDir. Run .\scripts\build-gateway.ps1 first."
    }

    if ($DryRun) {
        Write-Host "[dry-run] Would upload $binPath and $shaPath -> ${HostName}:${RemoteDir}/bin/ and verify sha256sum + ldd"
        exit 0
    }

    ssh $HostName "mkdir -p '$RemoteDir/bin'"
    scp $binPath $shaPath "${HostName}:${RemoteDir}/bin/"
    ssh $HostName "cd '$RemoteDir/bin' && chmod +x aimee-gateway && sha256sum -c aimee-gateway.sha256 && ldd ./aimee-gateway"
}
elseif ($Mode -eq "docker-image") {
    $imgTar = Join-Path $DistDir "aimee-gateway-image.tar"
    if (-not (Test-Path $imgTar)) {
        throw "Missing $imgTar. Run .\scripts\build-gateway.ps1 -PackageDockerImage first."
    }

    if ($DryRun) {
        Write-Host "[dry-run] Would upload $imgTar -> ${HostName}:${RemoteDir}/ and run docker load"
        exit 0
    }

    ssh $HostName "mkdir -p '$RemoteDir'"
    scp $imgTar "${HostName}:${RemoteDir}/aimee-gateway-image.tar"
    ssh $HostName "docker load -i '$RemoteDir/aimee-gateway-image.tar' && rm -f '$RemoteDir/aimee-gateway-image.tar'"
}
