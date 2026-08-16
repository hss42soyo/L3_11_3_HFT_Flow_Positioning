# 11.3 HFT Real Data Download And Calibration Plan

## Purpose

Example 11.3 currently uses real TAQ-derived market microstructure data, but the live-data result is a daily desk-control result, not a full queue-level HFT result. The chapter asks whether flow and positioning variables can improve a high-frequency trading decision process. The current answer is narrower: TAQ-derived flow and positioning states help decide when a market-making desk should reduce inventory, widen quotes, or become less aggressive.

This plan describes how to move from that daily-control result toward a stronger real-data HFT example. It separates three evidence levels:

1. **TAQ daily or intraday indicator evidence.** This supports daily or interval-level market-making controls, such as quote width, inventory budget, and risk state.
2. **Full trade-and-quote evidence.** This supports intraday spread, depth, realized-spread, price-impact, and markout analysis, but still may not identify queue priority.
3. **Full order-book or message-level evidence.** This is the standard needed for a true HFT claim, because it can support queue imbalance, cancellation intensity, simulated fill probability, and latency-sensitive delay decay.

The immediate goal is not to make the chapter larger for its own sake. The goal is to make the evidence match the claim. If we only extend TAQ, the chapter should say it validates a daily market-making control overlay. If we obtain message-level or order-book data, the chapter can test a stronger HFT mechanism.

## Current 11.3 Status

The current Python implementation is:

`D:\dev\ECR Capital Management\Book2\repo\examples\Chapter 11\Flow and Positioning-Based Factor Forecasts for High Frequency Trading (HFT)\flow_positioning_hft_overlay.py`

The current wrapper is:

`D:\dev\ECR Capital Management\Book2\repo\examples\Chapter 11\Flow and Positioning-Based Factor Forecasts for High Frequency Trading (HFT)\run_example.py`

The current real-data input is configured as:

`D:\data\WRDS\NYSE ICE TAQ\Intraday Indicators by WRDS\miwy0bstv3xy8plv.csv.gz`

The current manuscript describes this correctly as a TAQ-derived desk-control example. The important limitation is that the real-data sample is short and the data are aggregated to symbol-day state variables. That is useful for a market-making risk overlay, but it is not enough to prove a queue-level HFT alpha signal.

The current data fields include quoted spread, quoted depth, effective spread, realized spread, price impact, intraday volatility, buy/sell trades, buy/sell volume, buy/sell dollar volume, total trades, total volume, and total dollar value. The current feature families include absolute order-flow imbalance, quoted spread, inverse depth, price impact, and intraday volatility.

## Target Data Root

All raw and staged HFT data should live under `D:\data` or the current external staging drive, not in the client-facing code repository.

Recommended structure:

```text
D:\data\HFT\Chapter11\
  raw\
    wrds_taq\
    lobster\
    nasdaq_itch\
    databento\
    polygon_or_other_nbbo\
  normalized\
  analytics\
  reconciliation\
  metadata\

D:\data\Book2\Chapter11\HFT\
  live_contract\
  python_outputs\
  matlab_outputs\
  configs\
```

If the active staging drive is external, mirror the same structure under that drive first, then copy only verified normalized files into `D:\data`.

## Target Data Sources

### Tier 1: WRDS TAQ Extension

This is the fastest way to improve the existing chapter without changing the claim. It should extend the current TAQ-derived panel across more symbols and more dates.

Target files:

- WRDS Intraday Indicators by WRDS.
- NYSE Daily TAQ or Millisecond TAQ, if available.
- Quote and trade fields sufficient to compute spread, depth, effective spread, realized spread, price impact, trade imbalance, volume imbalance, and intraday volatility.

Use this tier if the chapter remains a market-making control-overlay example. Do not describe it as queue-level HFT unless the data include order-book messages or enough book depth to simulate queue priority.

### Tier 2: LOBSTER Order-Book Data

LOBSTER is the cleanest classroom path for a queue-level upgrade. It provides message files and limit-order-book files for selected symbols and dates. The data structure is simpler than raw exchange ITCH feeds and is easier to reconcile in Python and MATLAB.

Target fields:

- Timestamp.
- Event type.
- Order ID.
- Size.
- Price.
- Direction.
- Top 1 to top 10 bid and ask prices.
- Top 1 to top 10 bid and ask sizes.

Recommended initial sample:

- 10 liquid Nasdaq names.
- 60 to 120 trading days.
- Regular trading hours only.
- A mix of calm days, high-volatility days, earnings/event days, and broad market stress days.

Use this tier if the goal is to demonstrate queue imbalance, cancellation intensity, fill probability, and delay decay at intraday horizons.

### Tier 3: Nasdaq TotalView-ITCH Or Databento MBO

Raw ITCH or Databento market-by-order data is closer to production HFT data. It can support full order-book reconstruction and queue-position simulation, but it requires more engineering.

Target fields:

- Sequence number.
- Timestamp.
- Add-order messages.
- Order-execute messages.
- Order-cancel and order-delete messages.
- Replace messages.
- Trade messages.
- Order ID.
- Side.
- Price.
- Size.
- Venue or publisher code.

Use this tier if the chapter needs a more realistic HFT implementation. It is heavier than LOBSTER and should be staged only after the LOBSTER or TAQ extension is working.

### Tier 4: Polygon, Alpaca, Or Other Quote/Trade Feeds

These feeds can be useful if cost or access prevents message-level data. They can support spread, trade imbalance, markout, volatility, and price-impact analysis. They generally cannot support queue-priority claims.

Use this tier only as a fallback for intraday quote-and-trade analytics.

## Target Universe

Start with a small, liquid, easy-to-reconcile universe. A good first test set is:

- `AAPL`
- `MSFT`
- `NVDA`
- `AMD`
- `AMZN`
- `META`
- `TSLA`
- `GOOGL`
- `QQQ`, if available from the source
- `SPY`, if available from the source

The first production sample should have at least 60 trading days. A stronger manuscript result should have at least 1 to 3 years, multiple market regimes, and enough symbols to make the conclusion less dependent on one stock.

Exclude or flag:

- Split days.
- Halt days.
- Days with missing opening or closing data.
- Symbols with incomplete book reconstruction.
- Days where the spread becomes negative after reconstruction.
- Days with unexplained volume or trade-count mismatches.

## Target Analytics

Most HFT analytics will be computed internally. Vendor analytics may be available from some platforms, but they should be treated as reconciliation targets, not as a substitute for our own code.

### Core Market Microstructure Analytics

Compute these for each symbol and day:

- Quoted spread.
- Effective spread.
- Realized spread.
- Price impact.
- Top-of-book depth.
- Multi-level depth.
- Intraday volatility.
- Trade-sign imbalance.
- Dollar-volume imbalance.
- Order-flow imbalance.
- Quote update intensity.
- Cancellation intensity.
- Depth replenishment after marketable flow.

### Order-Book Analytics

Compute these if order-book or message-level data are available:

- Queue imbalance at level 1.
- Queue imbalance across levels 1 to 5.
- Microprice.
- Distance from midprice for each depth level.
- Order-add rate.
- Order-cancel rate.
- Market-order rate.
- Same-side queue depletion.
- Opposite-side replenishment.
- Simulated fill probability.
- Fill probability conditional on queue position.
- Fill probability conditional on latency.

### Forecast And Control Analytics

These analytics connect the data to the chapter's trading-control question:

- Markouts at 10 milliseconds, 100 milliseconds, 1 second, 10 seconds, and 60 seconds.
- Realized spread at the same horizons.
- Price impact at the same horizons.
- Delay-decay curves for the signal.
- Policy P&L after fees and slippage.
- Inventory drawdown.
- Tail loss.
- Turnover.
- Days where the overlay correctly reduces risk.
- Days where the overlay incorrectly reduces risk.

## Normalized Data Contract

The real-data work should produce a stable contract that both Python and MATLAB can read.

### `symbol_day_state.csv`

This file extends the current code path and supports the daily-control claim.

Required columns:

```text
date
symbol
open_price
close_price
total_trades
total_volume
total_dollar_volume
quoted_spread_pct
quoted_spread_dollar
top_depth_shares
top_depth_dollar
effective_spread_dollar
realized_spread_dollar
price_impact_dollar
intraday_volatility
buy_volume
sell_volume
buy_trades
sell_trades
buy_dollar_volume
sell_dollar_volume
```

Derived columns:

```text
abs_volume_imbalance
abs_trade_imbalance
inverse_depth
impact_state
spread_state
fragility_score
next_day_return
next_day_realized_spread
next_day_price_impact
next_day_intraday_volatility
```

### `interval_state.parquet`

This file supports intraday HFT tests.

Required columns:

```text
date
symbol
session_time
interval_start_ns
interval_end_ns
interval_seconds
midprice
quoted_spread_bps
best_bid_price
best_ask_price
best_bid_size
best_ask_size
depth_bid_1_to_5
depth_ask_1_to_5
microprice
order_flow_imbalance
queue_imbalance_1
queue_imbalance_1_to_5
cancel_rate
add_rate
market_order_rate
trade_sign_imbalance
volatility
markout_10ms
markout_100ms
markout_1s
markout_10s
markout_60s
realized_spread_1s
realized_spread_10s
price_impact_1s
price_impact_10s
```

If Parquet support is inconvenient for MATLAB, export a small CSV version of the same contract for the manuscript sample.

### `queue_event_panel.parquet`

This file is required only if message-level data are available.

Required columns:

```text
date
symbol
timestamp_ns
event_type
order_id
side
price
size
best_bid_before
best_ask_before
queue_ahead_before
queue_size_before
queue_imbalance_before
microprice_before
event_midprice_before
event_midprice_after
simulated_fill
simulated_fill_latency_ms
markout_after_fill
```

### `source_metadata.json`

Required fields:

```text
source_name
source_vendor
download_date
entitlement_or_account
raw_file_paths
date_range
symbols
timezone
trading_session_filter
price_scale
size_scale
corporate_action_handling
known_missing_dates
known_bad_symbols
normalization_script
normalization_script_hash
```

## Download Workflow

### Step 1: Decide Evidence Level

Before downloading, decide whether the immediate 11.3 target is:

- A stronger daily-control TAQ result.
- A true queue-level HFT result.
- Both, with the queue-level result introduced as an extension.

The safest path is to first extend WRDS TAQ because it directly supports the existing code. Then add LOBSTER or another order-book source for a smaller queue-level demonstration.

### Step 2: Download WRDS TAQ Extension

Use WRDS to download a longer and wider TAQ sample into:

`D:\data\HFT\Chapter11\raw\wrds_taq\`

Minimum fields:

- Date.
- Symbol.
- Price.
- Bid.
- Ask.
- Bid size.
- Ask size.
- Trade size.
- Trade direction or Lee-Ready fields, if available.
- Effective spread.
- Realized spread.
- Price impact.
- Intraday volatility.

The download should cover enough names and dates to test whether the current result survives beyond the short smoke-audit sample.

### Step 3: Download Order-Book Data

If using LOBSTER, download message and order-book files into:

`D:\data\HFT\Chapter11\raw\lobster\`

If using ITCH or Databento MBO, download raw message files into:

`D:\data\HFT\Chapter11\raw\nasdaq_itch\`

or:

`D:\data\HFT\Chapter11\raw\databento\`

Keep the raw files unchanged. Write normalized copies into:

`D:\data\HFT\Chapter11\normalized\`

### Step 4: Build Reconciliation Reports

For each source, produce:

```text
D:\data\HFT\Chapter11\reconciliation\coverage_by_symbol_date.csv
D:\data\HFT\Chapter11\reconciliation\book_reconstruction_checks.csv
D:\data\HFT\Chapter11\reconciliation\spread_depth_sanity_checks.csv
D:\data\HFT\Chapter11\reconciliation\python_matlab_parity_checks.csv
D:\data\HFT\Chapter11\reconciliation\vendor_analytics_comparison.csv
```

The reconciliation files should be treated as part of the evidence, not temporary files.

## Python Implementation Plan

Do not replace the current TAQ implementation. Add a second real-data path.

Recommended scripts:

```text
scripts\stage_wrds_taq_hft_contract.py
scripts\stage_lobster_hft_contract.py
scripts\stage_itch_hft_contract.py
scripts\run_orderbook_hft_overlay.py
scripts\compare_hft_python_matlab_outputs.py
```

Recommended code changes:

- Add `--contract-root`.
- Add `--mode orderbook_real`.
- Add `--run-live-orderbook` to `run_example.py`.
- Keep `--run-live-taq` for the current TAQ path.
- Keep synthetic fallback for public-safe smoke tests.
- Write all live outputs outside the client-facing repository first.
- Copy only final figures, summary CSVs, and compact diagnostics into the book-output workflow.

The current TAQ command pattern should remain available:

```powershell
python flow_positioning_hft_overlay.py `
  --mode local_real `
  --taq-path "D:\data\WRDS\NYSE ICE TAQ\Intraday Indicators by WRDS\<new_wrds_file>.csv.gz" `
  --sample-months 60 `
  --universe-size 50 `
  --no-stage-obsidian
```

A future order-book path should look like:

```powershell
python scripts\stage_lobster_hft_contract.py `
  --raw-root "D:\data\HFT\Chapter11\raw\lobster" `
  --output-root "D:\data\Book2\Chapter11\HFT\live_contract" `
  --symbols AAPL,MSFT,NVDA,AMD,AMZN,META,TSLA,GOOGL `
  --regular-hours-only

python scripts\run_orderbook_hft_overlay.py `
  --contract-root "D:\data\Book2\Chapter11\HFT\live_contract" `
  --output-root "D:\data\Book2\Chapter11\HFT\python_outputs"
```

## MATLAB Implementation Plan

MATLAB should be used as an independent implementation check, not as a second wrapper around the same Python output.

Recommended files:

```text
Matlab\run_hft_orderbook_live.m
Matlab\compute_hft_ofi.m
Matlab\compute_hft_markouts.m
Matlab\run_hft_policy_overlay.m
Matlab\compare_hft_python_outputs.m
```

MATLAB should recompute:

- Quoted spread.
- Queue imbalance.
- Order-flow imbalance.
- Markouts.
- Realized spread.
- Price impact.
- The policy overlay return series.
- The key risk metrics.

If MATLAB cannot efficiently read the full Parquet files, export a compact CSV sample for parity testing.

A MATLAB run should produce:

```text
D:\data\Book2\Chapter11\HFT\matlab_outputs\hft_summary_metrics.csv
D:\data\Book2\Chapter11\HFT\matlab_outputs\hft_python_matlab_parity.csv
D:\data\Book2\Chapter11\HFT\matlab_outputs\hft_figure_inputs.csv
```

## Calibration Plan

The calibration should use the vendor or reconstructed analytics only to set realistic ranges, not to overfit the final result.

### Current Daily-Control Calibration

Use the longer TAQ panel to calibrate:

- Fragility threshold.
- Overlay slope.
- Minimum inventory multiplier.
- Turnover cap.
- Transaction-cost assumption.
- Stress haircut.

The main outcome should be whether the overlay improves risk-adjusted performance, tail loss, and inventory control in out-of-sample data.

### Order-Book Calibration

Use order-book data to calibrate:

- Queue-imbalance thresholds.
- OFI thresholds.
- Spread filter.
- Depth filter.
- Cancellation-intensity filter.
- Fill-probability model.
- Latency penalty.
- Fee and rebate assumptions.
- Markout horizon.

The main outcome should be whether the signal remains useful at realistic execution horizons after latency, fees, and fill uncertainty.

## Acceptance Criteria

### Daily-Control Claim

The daily-control version is successful if:

- The sample covers multiple symbols and market regimes.
- The result is out-of-sample.
- The overlay improves risk-adjusted performance or reduces tail loss without relying on unrealistic turnover.
- The result survives fee, spread, volatility, and delay stress tests.
- The narrative clearly says this is a desk-control result, not a queue-level HFT alpha result.

### Queue-Level HFT Claim

The queue-level version is successful only if:

- The data include order-book or message-level information.
- The code reconstructs top-of-book and depth consistently.
- Queue imbalance and OFI predict markouts at short horizons.
- The edge decays when delay is added.
- Fill probability is explicitly modeled.
- Fees, rebates, and latency are included.
- Python and MATLAB agree on the core analytics for a sample.
- The result remains positive or operationally useful after execution costs.

If these conditions fail, the chapter should keep the daily-control claim and discuss the queue-level result as a limitation or future extension.

## Manuscript Update Plan

Update these files after the data work:

```text
D:\dev\ObsidianVault2026\Book2\Book2\💡L3 11.3 Flow and Positioning‑Based Factor Forecasts for High Frequency Trading (HFT) (Supplemental).md
D:\dev\ObsidianVault2026\Book2\Book2\L5 11.3.2.6 FAPBFFHFT (Data and Estimation).md
D:\dev\ObsidianVault2026\Book2\Book2\L5 11.3.2.9 FAPBFFHFT (Implementation and Calibration).md
D:\dev\ObsidianVault2026\Book2\Book2\L5 11.3.2.10 FAPBFFHFT (Results Summary).md
D:\dev\ObsidianVault2026\Book2\Book2\L5 11.3.2.12 FAPBFFHFT (References).md
```

If only the WRDS TAQ extension is completed, write:

> The example uses real market microstructure data to calibrate a daily market-making control overlay. It does not claim to recover queue priority or prove a latency-sensitive HFT alpha signal.

If order-book data are completed, write:

> The extension uses message-level or order-book data to test whether queue imbalance and order-flow imbalance survive realistic fill, latency, and fee assumptions.

## Required Figures And Tables

The upgraded chapter should include:

- Data inventory table.
- Source coverage table.
- Feature dictionary table.
- Reconciliation table.
- Python/MATLAB parity table.
- Daily-control performance figure.
- Queue-imbalance or OFI mechanism figure.
- Delay-decay figure.
- Stress-test figure.
- Result classification table: daily-control evidence, intraday evidence, queue-level evidence.

## References And Source Links

Candidate source documentation:

- LOBSTER: `https://lobsterdata.com/`
- LOBSTER data structure: `https://lobsterdata.com/info/DataStructure.php`
- Nasdaq TotalView-ITCH: `https://www.nasdaqtrader.com/Trader.aspx?id=TotalViewITCH`
- Databento: `https://databento.com/`
- Polygon stocks documentation: `https://polygon.io/docs/stocks`
- WRDS TAQ and NYSE TAQ documentation through WRDS entitlement pages.

The final reference file should include the exact data documentation used for the chosen source, not every possible source listed here.

## Practical Next Step

The practical next step is to extend the WRDS TAQ panel first because the current code already supports it. That gives the chapter a stronger real-data foundation quickly. In parallel, request or purchase a small LOBSTER sample for 5 to 10 liquid symbols and 60 to 120 trading days. That sample is the cleanest path to a true HFT extension because it directly supports queue imbalance, fill probability, and latency tests.
