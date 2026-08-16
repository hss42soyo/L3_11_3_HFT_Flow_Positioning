param(
    [string]$Python = "python",

    # Point this to either a csv.gz file or a folder containing csv.gz files.
    # Folder mode is recommended because monthly subfolders are supported.
    [string]$TaqPath = "E:\Data_HFT\Flow_Positioning_HFT_Input",

    # Match these to the number of symbols in the aggregated file.
    [int]$UniverseSize = 5,
    [int]$MinSymbolsPerDay = 5,

    # Reduce these for a fast smoke test.
    [int]$BootstrapPaths = 2000,
    [int]$StressBootstrapPaths = 500,
    [int]$SampleMonths = 36,

    # Short local samples need smaller history requirements.
    # For a full multi-month run, you can raise these toward the Python defaults:
    # MinTraining=126, TrainingWindow=252, CrowdingWindow=126, CrowdingMinObs=26.
    [int]$MinTraining = 10,
    [int]$TrainingWindow = 15,
    [int]$CrowdingWindow = 10,
    [int]$CrowdingMinObs = 5,
    [int]$ParameterRefreshStep = 5,
    [int]$MinObservationsPerSymbol = 10,

    # Use $true unless you want the script to touch Obsidian staging paths.
    [bool]$NoStageObsidian = $true
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path -LiteralPath $TaqPath)) {
    Write-Error "TaqPath does not exist: $TaqPath"
    exit 2
}

$ArgsList = @(
    ".\project\L3_11_3_flow_positioning_hft_overlay.py",
    "--mode", "local_real",
    "--taq-path", $TaqPath,
    "--universe-size", [string]$UniverseSize,
    "--min-symbols-per-day", [string]$MinSymbolsPerDay,
    "--bootstrap-paths", [string]$BootstrapPaths,
    "--stress-bootstrap-paths", [string]$StressBootstrapPaths,
    "--sample-months", [string]$SampleMonths,
    "--min-training", [string]$MinTraining,
    "--training-window", [string]$TrainingWindow,
    "--crowding-window", [string]$CrowdingWindow,
    "--crowding-min-obs", [string]$CrowdingMinObs,
    "--parameter-refresh-step", [string]$ParameterRefreshStep,
    "--min-observations-per-symbol", [string]$MinObservationsPerSymbol
)

if ($NoStageObsidian) {
    $ArgsList += "--no-stage-obsidian"
}

Write-Host "Running flow_positioning_hft_overlay.py..."
Write-Host "TaqPath:              $TaqPath"
Write-Host "UniverseSize:         $UniverseSize"
Write-Host "MinSymbolsPerDay:     $MinSymbolsPerDay"
Write-Host "BootstrapPaths:       $BootstrapPaths"
Write-Host "StressBootstrapPaths: $StressBootstrapPaths"
Write-Host "SampleMonths:         $SampleMonths"
Write-Host "MinTraining:          $MinTraining"
Write-Host "TrainingWindow:       $TrainingWindow"
Write-Host "CrowdingWindow:       $CrowdingWindow"
Write-Host "CrowdingMinObs:       $CrowdingMinObs"
Write-Host "ParameterRefreshStep: $ParameterRefreshStep"
Write-Host "MinObsPerSymbol:      $MinObservationsPerSymbol"
Write-Host "NoStageObsidian:      $NoStageObsidian"

& $Python @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "flow_positioning_hft_overlay.py failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Run completed."
Write-Host "Outputs are under: .\project\outputs\chapter_build"
