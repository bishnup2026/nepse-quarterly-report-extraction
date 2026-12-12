$ErrorActionPreference = "Stop"

$tesseract = Get-Command tesseract.exe -ErrorAction SilentlyContinue
if (-not $tesseract) {
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "Tesseract is not installed and winget is unavailable. Install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki, then rerun this script."
    }

    & $winget.Source install --id UB-Mannheim.TesseractOCR --exact --silent `
        --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) {
        throw "winget failed to install Tesseract (exit code $LASTEXITCODE)."
    }
}

$candidates = @(
    (Get-Command tesseract.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "$env:ProgramFiles\Tesseract-OCR\tesseract.exe",
    "${env:ProgramFiles(x86)}\Tesseract-OCR\tesseract.exe",
    "$env:LOCALAPPDATA\Programs\Tesseract-OCR\tesseract.exe"
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

$exe = $candidates | Select-Object -First 1
if (-not $exe) {
    throw "Tesseract was installed but tesseract.exe was not found. Open a new PowerShell window and rerun this script."
}

$installDir = Split-Path -Parent $exe
$tessdata = Join-Path $env:LOCALAPPDATA "Tesseract-OCR\tessdata"
New-Item -ItemType Directory -Force -Path $tessdata | Out-Null
$env:TESSDATA_PREFIX = $tessdata
[Environment]::SetEnvironmentVariable("TESSDATA_PREFIX", $tessdata, "User")

foreach ($language in @("eng", "nep")) {
    $target = Join-Path $tessdata "$language.traineddata"
    $uri = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/$language.traineddata"
    Write-Host "Downloading $language traineddata..."
    Invoke-WebRequest -Uri $uri -OutFile $target
    if ((Get-Item -LiteralPath $target).Length -lt 100KB) {
        throw "Downloaded $language traineddata is unexpectedly small: $target"
    }
}

$currentPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathEntries = @($currentPath -split ";" | Where-Object { $_ })
if ($pathEntries -notcontains $installDir) {
    [Environment]::SetEnvironmentVariable("Path", (($pathEntries + $installDir) -join ";"), "User")
}
$env:Path = "$installDir;$env:Path"

$languages = & $exe --list-langs 2>&1
if ($LASTEXITCODE -ne 0 -or $languages -notmatch "(?m)^\s+eng\s*$" -or $languages -notmatch "(?m)^\s+nep\s*$") {
    $languages | Write-Host
    throw "Tesseract did not verify both eng and nep. Check $tessdata and rerun this script."
}

Write-Host "Tesseract and both language models are installed and verified:"
& $exe --version | Select-Object -First 1
$languages | Write-Host
Write-Host "Close and reopen PowerShell before running the batch extractor."
