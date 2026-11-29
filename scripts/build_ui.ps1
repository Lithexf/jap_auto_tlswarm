<#
.SYNOPSIS
Builds and publishes the .NET 10 WinForms desktop application to JP_EN_Translator.exe at the repo root.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$DistDir = Join-Path $RepoRoot "ui\dist"
dotnet publish ui/JltDesktop/JltDesktop.csproj -c Release -r win-x64 --no-self-contained -o "$DistDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item (Join-Path $DistDir "JP_EN_Translator.exe") (Join-Path $RepoRoot "JP_EN_Translator.exe") -Force
Remove-Item "$DistDir" -Recurse -Force

Write-Host "Built: $(Join-Path $RepoRoot 'JP_EN_Translator.exe')"
