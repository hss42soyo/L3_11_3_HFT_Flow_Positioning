param(
    [string]$Python = "python",
    [string]$ScriptPath = ".\project\L3_11_3_china_l2_flow_positioning_overlay.py"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path -LiteralPath $ScriptPath)) {
    Write-Error "ScriptPath does not exist: $ScriptPath"
    exit 2
}

Write-Host "Running China L2 flow-positioning overlay..."
Write-Host "ScriptPath: $ScriptPath"
Write-Host "Python:     $Python"
Write-Host ""
Write-Host "Edit the parameter block near the top of the Python script to change DATA_ROOT, OUTPUT_ROOT, MONTHS, SYMBOLS, MAX_SYMBOLS, cache, cost, or rebalancing settings."
Write-Host ""

& $Python $ScriptPath
if ($LASTEXITCODE -ne 0) {
    throw "China L2 flow-positioning overlay failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Run completed. Default outputs are under E:\Output_HFT\China_L2_Flow_Positioning_Overlay_Output"
