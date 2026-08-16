param(
    [string]$Python = "python",
    [string]$QuoteRoot = "E:\Data_HFT\Input\Quote_1_parquet_metrics",
    [string]$TradeRoot = "E:\Data_HFT\Input\Trade_1_parquet_metrics",
    [string]$Output = "E:\Data_HFT\Input\Flow_Positioning_HFT_Input\Intraday Indicators by WRDS\all\TAQ.csv.gz",

    # Leave empty for all symbols, or set like: @("AAPL", "MSFT", "NVDA")
    [string[]]$Symbols = @(),

    # Leave empty for full date range. Format: YYYY-MM-DD
    [string]$StartDate = "",
    [string]$EndDate = "",

    # Leave $null for all days. Useful for a quick smoke test, e.g. 3.
    [Nullable[int]]$MaxDays = $null
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path -LiteralPath $QuoteRoot)) {
    Write-Error "QuoteRoot does not exist: $QuoteRoot"
    exit 2
}

if (-not (Test-Path -LiteralPath $TradeRoot)) {
    Write-Error "TradeRoot does not exist: $TradeRoot"
    exit 2
}

$OutputParent = Split-Path -Parent $Output
if (-not [string]::IsNullOrWhiteSpace($OutputParent)) {
    New-Item -ItemType Directory -Force -Path $OutputParent | Out-Null
}

$ArgsList = @(
    ".\project\data_generation\aggregate_hft_parquet_to_taq_intraday.py",
    "--quote-root", $QuoteRoot,
    "--trade-root", $TradeRoot,
    "--output", $Output
)

if ($Symbols.Count -gt 0) {
    $ArgsList += "--symbols"
    $ArgsList += $Symbols
}

if (-not [string]::IsNullOrWhiteSpace($StartDate)) {
    $ArgsList += @("--start-date", $StartDate)
}

if (-not [string]::IsNullOrWhiteSpace($EndDate)) {
    $ArgsList += @("--end-date", $EndDate)
}

if ($null -ne $MaxDays) {
    $ArgsList += @("--max-days", [string]$MaxDays)
}

Write-Host "Running HFT parquet aggregation..."
Write-Host "QuoteRoot: $QuoteRoot"
Write-Host "TradeRoot: $TradeRoot"
Write-Host "Output:    $Output"
if ($Symbols.Count -gt 0) { Write-Host "Symbols:   $($Symbols -join ', ')" } else { Write-Host "Symbols:   all" }
if ($StartDate) { Write-Host "StartDate: $StartDate" } else { Write-Host "StartDate: earliest" }
if ($EndDate) { Write-Host "EndDate:   $EndDate" } else { Write-Host "EndDate:   latest" }
if ($null -ne $MaxDays) { Write-Host "MaxDays:   $MaxDays" } else { Write-Host "MaxDays:   all" }

& $Python @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "Aggregation failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Aggregation completed."
Write-Host "Next command:"
Write-Host "python .\project\flow_positioning_hft_overlay.py --mode local_real --taq-path `"$Output`" --universe-size 5 --min-symbols-per-day 5 --no-stage-obsidian"
