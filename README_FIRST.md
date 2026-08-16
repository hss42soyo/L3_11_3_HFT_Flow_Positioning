# 11.3 Flow and Positioning-Based Factor Forecasts for HFT

This is a ready-to-extract project distribution rebuilt on 20260605_125238_41600.

## Root Layout

- `project/`: code required to run this example.
- `data/` or `sample_data/`: packaged sample inputs and any approved partner export material.
- `live_contract_template/`: instructions for live or licensed data that is not included.
- `outputs/`: sample and live run outputs.
- `provenance/`: manifests, wrapper metadata, and source-package documentation.
- `requirements.txt`: Python package requirements.
- `run_sample.ps1`: sample-mode execution script.
- `run_live_template.ps1`: live-mode template for licensed or external data.

## First Steps

- Run the sample HFT overlay package.
- Review required tick, quote, timestamp, spread, and volume fields.
- Confirm market hours, timezone, symbol, and quote-cleaning conventions.

## Run Sample Mode

Open PowerShell in this project root and run:

```powershell
.
run_sample.ps1
```

## Live Data Contract

Place WRDS TAQ, FirstRate, or other licensed high-frequency trade/quote files in the live data folder. The sample run uses synthetic or small packaged inputs.

## Next Steps

- Download or stage TAQ-equivalent live files.
- Run live mode with the target TAQ path.
- Compare flow/positioning forecasts against realized intraday returns and execution costs.

## Safety Notes

The sample mode is intended to run immediately after unzip once Python dependencies are available. Live mode is explicit:
it requires the recipient to point the script at a documented contract folder rather than silently searching local drives.
