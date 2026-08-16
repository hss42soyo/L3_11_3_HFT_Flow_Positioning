# Live Contract Template

Project: 11.3 Flow and Positioning-Based Factor Forecasts for HFT

Place WRDS TAQ, FirstRate, or other licensed high-frequency trade/quote files in the live data folder. The sample run uses synthetic or small packaged inputs.

Use this folder as the place to document live or licensed inputs. If the data are too large or restricted for the zip,
put only a manifest, schema, and field mapping here. The `run_live_template.ps1` script requires an explicit path
argument so the code does not guess where licensed data live.
