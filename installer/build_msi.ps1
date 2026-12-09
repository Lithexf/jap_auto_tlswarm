<#
.SYNOPSIS
Builds the EnKami JP-EN Literary Translator Windows Installer (.msi) without modifying or deleting any repo files.
Stages ONLY the exact runtime files needed to run the application, builds both JP_EN_Translator.exe and
EnKami_Setup_Wizard.exe (self-contained .NET 10 WinForms), generates clean white MSI artwork, and compiles the MSI via WiX 5.
#>
param(
    [switch]$FrameworkDependent,
    [switch]$KeepStage,
    [string]$Version = "1.0.0.0"
)

$ErrorActionPreference = "Stop"
$InstallerRoot = $PSScriptRoot
$RepoRoot = Split-Path -Parent $InstallerRoot
$StageDir = Join-Path $InstallerRoot "stage"
$DistDir = Join-Path $InstallerRoot "dist"
$WixDir = Join-Path $InstallerRoot "wix"
$WixExe = Join-Path $InstallerRoot ".tools\wix.exe"
$MsiOut = Join-Path $DistDir "EnKami_JP_EN_Translator_Setup.msi"

Write-Host "=== EnKami MSI Installer Build ===" -ForegroundColor Cyan

# 1. Ensure WiX 5.0.2 CLI & UI extension are available locally in installer\.tools
if (-not (Test-Path $WixExe)) {
    Write-Host "[1/5] Installing WiX 5.0.2 locally..."
    dotnet tool install --tool-path (Join-Path $InstallerRoot ".tools") --version 5.0.2 wix
    if ($LASTEXITCODE -ne 0) { throw "Failed to install WiX 5.0.2" }
}
& $WixExe extension add -g WixToolset.UI.wixext/5.0.2 2>$null | Out-Null

# 2. Generate crisp classic white MSI bitmaps (493x58 banner, 493x312 dialog) using System.Drawing
Write-Host "[2/5] Generating classic white MSI wizard graphics..."
Add-Type -AssemblyName System.Drawing
$IconPath = Join-Path $RepoRoot "assets\jp_logo.ico"
$AppIcon = if (Test-Path $IconPath) { New-Object System.Drawing.Icon($IconPath, 64, 64) } else { $null }

# Top Banner (493 x 58, pure white with 1px gray divider + right-side app icon)
$banner = New-Object System.Drawing.Bitmap(493, 58)
$g1 = [System.Drawing.Graphics]::FromImage($banner)
$g1.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g1.Clear([System.Drawing.Color]::White)
$penGray = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(210, 215, 222), 1)
$g1.DrawLine($penGray, 0, 57, 493, 57)
if ($AppIcon) { $g1.DrawIcon($AppIcon, (New-Object System.Drawing.Rectangle(442, 9, 38, 38))) }
$g1.Dispose()
$banner.Save((Join-Path $WixDir "banner.bmp"), [System.Drawing.Imaging.ImageFormat]::Bmp)
$banner.Dispose()

# Welcome/Finish Dialog Background (493 x 312, white right + subtle light-gray left sidebar with app icon)
$dialog = New-Object System.Drawing.Bitmap(493, 312)
$g2 = [System.Drawing.Graphics]::FromImage($dialog)
$g2.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g2.Clear([System.Drawing.Color]::White)
$brushSide = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(245, 247, 250))
$g2.FillRectangle($brushSide, 0, 0, 164, 312)
$g2.DrawLine($penGray, 164, 0, 164, 312)
if ($AppIcon) { $g2.DrawIcon($AppIcon, (New-Object System.Drawing.Rectangle(50, 74, 64, 64))) }
$fontTitle = New-Object System.Drawing.Font("Segoe UI", 11, [System.Drawing.FontStyle]::Bold)
$fontSub = New-Object System.Drawing.Font("Segoe UI", 8.5, [System.Drawing.FontStyle]::Regular)
$brushDark = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(30, 34, 40))
$brushMuted = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(100, 110, 124))
$sf = New-Object System.Drawing.StringFormat
$sf.Alignment = [System.Drawing.StringAlignment]::Center
$g2.DrawString("EnKami", $fontTitle, $brushDark, (New-Object System.Drawing.RectangleF(8, 152, 148, 26)), $sf)
$g2.DrawString("JP -> EN Literary`nTranslator", $fontSub, $brushMuted, (New-Object System.Drawing.RectangleF(8, 178, 148, 42)), $sf)
$g2.Dispose()
$dialog.Save((Join-Path $WixDir "dialog.bmp"), [System.Drawing.Imaging.ImageFormat]::Bmp)
$dialog.Dispose()
$penGray.Dispose()
$brushSide.Dispose()
$fontTitle.Dispose()
$fontSub.Dispose()
$brushDark.Dispose()
$brushMuted.Dispose()
$sf.Dispose()
if ($AppIcon) { $AppIcon.Dispose() }

# 3. Clean & populate staging directory with ONLY exact runtime files
Write-Host "[3/5] Staging required runtime files into installer\stage\..."
if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

# Publish both EXEs cleanly into temporary publish folders (never touches root JP_EN_Translator.exe!)
$SelfContainedArg = if ($FrameworkDependent) { "--no-self-contained" } else { "--self-contained" }
$PubApp = Join-Path $InstallerRoot "_pub_app"
$PubWiz = Join-Path $InstallerRoot "_pub_wiz"
if (Test-Path $PubApp) { Remove-Item $PubApp -Recurse -Force }
if (Test-Path $PubWiz) { Remove-Item $PubWiz -Recurse -Force }

Write-Host "  Publishing JP_EN_Translator.exe ($SelfContainedArg)..."
dotnet publish (Join-Path $RepoRoot "ui\JltDesktop\JltDesktop.csproj") -c Release -r win-x64 $SelfContainedArg -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true -o $PubApp | Out-Null
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed for JP_EN_Translator" }
Copy-Item (Join-Path $PubApp "JP_EN_Translator.exe") (Join-Path $StageDir "JP_EN_Translator.exe") -Force

Write-Host "  Publishing EnKami_Setup_Wizard.exe ($SelfContainedArg)..."
dotnet publish (Join-Path $InstallerRoot "SetupWizard\EnKamiSetupWizard.csproj") -c Release -r win-x64 $SelfContainedArg -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true -o $PubWiz | Out-Null
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed for EnKami_Setup_Wizard" }
Copy-Item (Join-Path $PubWiz "EnKami_Setup_Wizard.exe") (Join-Path $StageDir "EnKami_Setup_Wizard.exe") -Force

Remove-Item $PubApp, $PubWiz -Recurse -Force

# Copy core root runtime files
foreach ($f in @("translate.py", "config.yaml", "requirements.txt", "pyproject.toml")) {
    Copy-Item (Join-Path $RepoRoot $f) (Join-Path $StageDir $f) -Force
}

# Copy Python source tree (src/jlt/**/*.py only — no __pycache__)
$SrcFiles = Get-ChildItem (Join-Path $RepoRoot "src\jlt") -Recurse -File -Filter "*.py"
foreach ($sfItem in $SrcFiles) {
    $rel = $sfItem.FullName.Substring($RepoRoot.Length + 1)
    $dst = Join-Path $StageDir $rel
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item $sfItem.FullName $dst -Force
}

# Copy runtime data files (glossaries, knowledge DBs & YAML mirrors, JLPT kanji table)
$DataGlobs = @(
    "data\glossaries\*.yaml",
    "data\knowledge\official_tm.db",
    "data\knowledge\knowledge.db",
    "data\knowledge\learned_glossary.yaml",
    "data\knowledge\phrase_memory.yaml",
    "data\vocab\JLPT_kanji_ALL.json",
    "assets\jp_logo.ico"
)
foreach ($pattern in $DataGlobs) {
    $matches = Get-ChildItem (Join-Path $RepoRoot $pattern) -File -ErrorAction SilentlyContinue
    foreach ($m in $matches) {
        $rel = $m.FullName.Substring($RepoRoot.Length + 1)
        $dst = Join-Path $StageDir $rel
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
        Copy-Item $m.FullName $dst -Force
    }
}

# Produce a clean, WAL-flushed snapshot of knowledge.db in StageDir (never leaves uncheckpointed WAL pages out)
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$LiveKbDb = Join-Path $RepoRoot "data\knowledge\knowledge.db"
$StagedKbDb = Join-Path $StageDir "data\knowledge\knowledge.db"
if ((Test-Path $VenvPy) -and (Test-Path $LiveKbDb)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $StagedKbDb) | Out-Null
    Remove-Item "$StagedKbDb*" -Force -ErrorAction SilentlyContinue
    & $VenvPy -c "import sqlite3, sys; src = sqlite3.connect(sys.argv[1]); dst = sqlite3.connect(sys.argv[2]); src.backup(dst); dst.execute('PRAGMA journal_mode=DELETE'); dst.close(); src.close()" $LiveKbDb $StagedKbDb
    if ($LASTEXITCODE -ne 0) { throw "Failed to snapshot knowledge.db cleanly for MSI staging." }
}

$StagedFiles = Get-ChildItem $StageDir -Recurse -File
$StagedMb = [math]::Round((($StagedFiles | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "  Staged $($StagedFiles.Count) required runtime files ($StagedMb MB)." -ForegroundColor Green

# 4. Run Setup Wizard layout self-test (Start-Process -Wait required because SetupWizard is a WinExe)
Write-Host "[4/5] Verifying EnKami_Setup_Wizard.exe UI layout..."
$wizProc = Start-Process -FilePath (Join-Path $StageDir "EnKami_Setup_Wizard.exe") -ArgumentList "--test-layout" -Wait -PassThru
if ($wizProc.ExitCode -ne 0) { throw "SetupWizard layout self-test failed with exit code $($wizProc.ExitCode)!" }
Write-Host "  Setup Wizard layout self-test PASSED." -ForegroundColor Green

# 5. Build MSI via WiX 5
Write-Host "[5/5] Compiling MSI package with WiX 5..."
if (Test-Path $MsiOut) { Remove-Item $MsiOut -Force }
& $WixExe build (Join-Path $WixDir "Package.wxs") `
    -ext WixToolset.UI.wixext `
    -arch x64 `
    -d "RepoRoot=$RepoRoot" `
    -d "StageDir=$StageDir" `
    -d "WixDir=$WixDir" `
    -d "ProductVersion=$Version" `
    -o $MsiOut
if ($LASTEXITCODE -ne 0) { throw "WiX MSI build failed with exit code $LASTEXITCODE" }

if (-not $KeepStage -and (Test-Path $StageDir)) {
    Remove-Item $StageDir -Recurse -Force
}

$MsiInfo = Get-Item $MsiOut
$MsiMb = [math]::Round($MsiInfo.Length / 1MB, 1)
Write-Host ""
Write-Host "SUCCESS! Built MSI installer:" -ForegroundColor Green
Write-Host "  $($MsiInfo.FullName) ($MsiMb MB)" -ForegroundColor White
