param(
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [string]$Output = "dist\rvi-stream-tse-alpha.zip"
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$modelPath = Resolve-Path $Model
$staging = Join-Path $root "dist\rvi-stream-tse-alpha"
$outputPath = Join-Path $root $Output

if (-not (Test-Path (Join-Path $modelPath "checksums.json"))) {
    throw "The selected model is not an exported Stream-TSE package."
}

& (Join-Path $root ".venv\Scripts\rvi.exe") doctor-stream --model $modelPath
if (Test-Path $staging) {
    Remove-Item -LiteralPath $staging -Recurse -Force
}
New-Item -ItemType Directory -Path $staging | Out-Null
New-Item -ItemType Directory -Path (Join-Path $staging "model") | Out-Null

Copy-Item -LiteralPath (Join-Path $root "pyproject.toml") -Destination $staging
Copy-Item -LiteralPath (Join-Path $root "README.md") -Destination $staging
Copy-Item -LiteralPath (Join-Path $root "LICENSE") -Destination $staging
Copy-Item -LiteralPath (Join-Path $root "THIRD_PARTY_NOTICES.md") -Destination $staging
Copy-Item -LiteralPath (Join-Path $root "setup-windows.ps1") -Destination $staging
Copy-Item -LiteralPath (Join-Path $root "src") -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $root "configs") -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $root "docs") -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $root "sbom") -Destination $staging -Recurse
Copy-Item -Path (Join-Path $modelPath "*") -Destination (Join-Path $staging "model") -Recurse

$outputDirectory = Split-Path -Parent $outputPath
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
if (Test-Path $outputPath) {
    Remove-Item -LiteralPath $outputPath -Force
}
Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $outputPath -CompressionLevel Optimal
Write-Host "Created $outputPath"
