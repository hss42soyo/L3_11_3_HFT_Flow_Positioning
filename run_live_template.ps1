param(
    [string]$Python = "python",
    [string]$TaqPath = "E:\Data_HFT\Flow_Positioning_HFT_Input\Intraday Indicators by WRDS\2026-03\miwy0bstv3xy8plv.csv.gz"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
if ([string]::IsNullOrWhiteSpace($TaqPath) -or -not (Test-Path -LiteralPath $TaqPath)) {
    Write-Error "Provide -TaqPath pointing to WRDS TAQ or equivalent live tick/trade data."
    exit 2
}
New-Item -ItemType Directory -Force -Path (Join-Path $Root "outputs\live") | Out-Null
& $Python .\project\run_example.py --run-live-taq --taq-path $TaqPath --output-dir .\outputs\live
if ($LASTEXITCODE -ne 0) { throw "Live run failed with exit code $LASTEXITCODE" }
