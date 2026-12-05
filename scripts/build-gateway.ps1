<#
.SYNOPSIS
    Offline / Dev-machine Release builder for aimee-gateway targeting Ubuntu 24.04 x86_64.
    Never run `cargo build` directly on the 4C4G VPS.
#>
[CmdletBinding()]
param(
    [ValidateSet("wsl", "docker")]
    [string]$Backend = "wsl",
    [string]$WslDistro = "Ubuntu-24.04",
    [switch]$Matrix,
    [switch]$Offline,
    [switch]$Vendor,
    [switch]$BootstrapRust,
    [switch]$PackageDockerImage
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $RepoRoot "dist\linux-x86_64"

if ($Backend -eq "wsl") {
    $drive = $RepoRoot.Substring(0, 1).ToLowerInvariant()
    $rest = ($RepoRoot.Substring(2) -replace "\\", "/")
    $wslRepo = "/mnt/$drive$rest"

    $flags = @()
    if ($Matrix) { $flags += "--matrix" }
    if ($Offline) { $flags += "--offline" }
    if ($Vendor) { $flags += "--vendor" }
    if ($BootstrapRust) { $flags += "--bootstrap-rust" }
    $flagStr = $flags -join " "

    Write-Host "[build-gateway] Building Linux x86_64 release in WSL ($WslDistro)..."
    # Strip CRLF on the fly when invoking bash from Windows checkouts
    $cmd = "tr -d '\r' < '$wslRepo/scripts/build-gateway.sh' > /tmp/aimee-build-gateway.sh && AIMEE_REPO_ROOT='$wslRepo' bash /tmp/aimee-build-gateway.sh $flagStr"
    wsl -d $WslDistro -- bash -lc $cmd
    if ($LASTEXITCODE -ne 0) {
        throw "WSL release build failed with exit code $LASTEXITCODE"
    }
}
elseif ($Backend -eq "docker") {
    New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
    $featuresArg = if ($Matrix) { "--features matrix" } else { "" }

    Write-Host "[build-gateway] Building Linux x86_64 image via Docker..."
    docker build `
        --platform linux/amd64 `
        --build-arg "CARGO_FEATURES=$featuresArg" `
        -t aimee-gateway:latest `
        (Join-Path $RepoRoot "gateway")
    if ($LASTEXITCODE -ne 0) {
        throw "Docker build failed"
    }

    $cid = docker create aimee-gateway:latest
    try {
        docker cp "${cid}:/usr/local/bin/aimee-gateway" (Join-Path $DistDir "aimee-gateway")
    }
    finally {
        docker rm $cid | Out-Null
    }
}

if ($PackageDockerImage) {
    $tarPath = Join-Path $DistDir "aimee-gateway-image.tar"
    Write-Host "[build-gateway] Packaging runtime Docker image -> $tarPath"
    docker build --platform linux/amd64 -f (Join-Path $RepoRoot "gateway\Dockerfile.prebuilt") -t aimee-gateway:latest $RepoRoot
    if ($LASTEXITCODE -ne 0) { throw "Prebuilt Docker image packaging failed" }
    docker save -o $tarPath aimee-gateway:latest
    if ($LASTEXITCODE -ne 0) { throw "docker save failed" }
}
