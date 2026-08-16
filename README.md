# L3 11.3 HFT Flow-Positioning Overlay Project

This project studies high-frequency flow positioning, order-book state, liquidity fragility, and inventory control. It currently has two related research tracks:

- A U.S. TAQ / NASDAQ L1-style track, where raw quote and trade ticks are converted into a symbol-day intraday-indicator panel and then processed by `flow_positioning_hft_overlay.py`.
- A China A-share CSI1000 Level 2 track, where monthly order-book snapshots and trade ticks are read directly in a notebook to build a flow-positioning overlay strategy.

This README documents the project layout, the data under `E:\Data_HFT`, the generated input structure, the data-generation scripts, the two main strategy files, and the expected outputs.

## Project Structure

```text
D:\Columbia\SummerProject\L3_11_3_HFT_Flow_Positioning
  project\
    flow_positioning_hft_overlay.py
    L3_11_3_china_l2_flow_positioning_overlay.py
    data_generation\
      Database_Quote.py
      Database_Trade.py
      aggregate_hft_parquet_to_taq_intraday.py
    notebooks\
      L3_11_3_china_l2_flow_positioning_overlay.ipynb
      L3_11_3_flow_positioning_hft_overlay.ipynb
      L3_11_3_flow_positioning_hft.ipynb
  run_aggregate_hft_to_flow_input.ps1
  run_flow_positioning_hft_overlay.ps1
  run_china_l2_flow_positioning_overlay.ps1
  run_live_template.ps1
  run_sample.ps1
  requirements.txt
  outputs\
  sample_data\
  provenance\
```

Main entry points:

- U.S. TAQ / L1 overlay group: `project/flow_positioning_hft_overlay.py`, `project/notebooks/L3_11_3_flow_positioning_hft_overlay.ipynb`, and `run_flow_positioning_hft_overlay.ps1`.
- China L2 overlay group: `project/notebooks/L3_11_3_china_l2_flow_positioning_overlay.ipynb`, `project/L3_11_3_china_l2_flow_positioning_overlay.py`, and `run_china_l2_flow_positioning_overlay.ps1`.
- `project/data_generation/`: conversion and aggregation utilities for the U.S. quote/trade pipeline.
- `run_aggregate_hft_to_flow_input.ps1`: PowerShell wrapper for building the TAQ-like symbol-day input file.

## Data Under E:\Data_HFT

The current local data root is:

```text
E:\Data_HFT
  Quote_1\
  Trade_1\
  Input\
    Quote_1_parquet_metrics\
    Trade_1_parquet_metrics\
    Flow_Positioning_HFT_Input\
  Data_L2_China\
```

## U.S. Quote and Trade Data

`E:\Data_HFT\Quote_1` and `E:\Data_HFT\Trade_1` contain the raw U.S. quote and trade CSV files. The conversion scripts currently expect:

```text
E:\Data_HFT\Quote_1\quote_5stocks.csv
E:\Data_HFT\Trade_1\trade_5stocks.csv
```

The raw quote file follows a TAQ-like quote schema. The fields needed by this project are:

- Date and time: `DATE`, `TIME_M`
- Symbol: `SYM_ROOT`
- Best quote: `BID`, `ASK`, `BIDSIZ`, `ASKSIZ`
- Optional metadata: `QU_SEQNUM`, `QU_COND`, `BIDEX`, `ASKEX`, `QU_SOURCE`, etc.

The raw trade file follows a TAQ-like trade schema. The fields needed by this project are:

- Date and time: `DATE`, `TIME_M`
- Symbol: `SYM_ROOT`
- Trade price and size: `PRICE`, `SIZE`
- Optional metadata: `TR_SEQNUM`, `TR_SCOND`, `TR_CORR`, `TR_SOURCE`, etc.

## Input Folder

`E:\Data_HFT\Input` is the processed input area used by the U.S. TAQ / L1 strategy pipeline.

```text
E:\Data_HFT\Input
  Quote_1_parquet_metrics\
    symbol=AAPL\
      date=2026-03-02\
        part-*.parquet
    symbol=AMD\
    symbol=AMZN\
    symbol=MSFT\
    symbol=NVDA\
    sample_first_chunk.csv
    _conversion_progress.json

  Trade_1_parquet_metrics\
    symbol=AAPL\
      date=2026-03-02\
        part-*.parquet
    ...
    sample_first_chunk.csv
    _conversion_progress.json

  Flow_Positioning_HFT_Input\
    Intraday Indicators by WRDS\
      all\
        TAQ.csv.gz
        miwy0bstv3xy8plv.csv.gz
      2026-03\
        miwy0bstv3xy8plv.csv.gz
```

`Quote_1_parquet_metrics` and `Trade_1_parquet_metrics` are partitioned by `symbol` and `date`. They are produced by `Database_Quote.py` and `Database_Trade.py`.

Quote parquet structure:

- Partition fields: `symbol`, `date`
- Time field: `timestamp`
- Raw quote fields: `BID`, `ASK`, `BIDSIZ`, `ASKSIZ`
- Derived quote metrics: `quoted_spread`, `relative_spread`, `midquote`, `microprice`, `order_book_imbalance`, `is_valid_quote`

Trade parquet structure:

- Partition fields: `symbol`, `date`
- Time field: `timestamp`
- Raw trade fields: `PRICE`, `SIZE`, `TR_SCOND`, `TR_SEQNUM`
- Derived trade metrics: `trade_volume`, `trade_count`, `dollar_volume`, `log_price`, `is_valid_trade`

`Flow_Positioning_HFT_Input` contains the symbol-day panel consumed by `flow_positioning_hft_overlay.py`. Its columns are compatible with the script's WRDS Intraday Indicators reader, but the file may be generated locally from quote/trade parquet rather than downloaded from WRDS.

Representative columns:

- Prices: `Price_1pm`, `Price_4pm`, `Price_M`, `CPrc`, `CPrc2`, `VWAP_tot`
- Quote liquidity: `QSpreadDollar_TW_m`, `QSpreadPct_TW_m`, `TOfrDollar_TW_m`, `TBidDollar_TW_m`
- Effective spread, realized spread, and price impact: `ESpreadDollar_Avg1`, `RSpreadDollar_Avg1`, `PriceImpactDollar_Avg1`
- Intraday volatility: `IVol_t_b`, `IVol_t_m`, `IVol_q_m`, `IVol_q_a`
- Buy/sell flow: `BuyNumTrades_LR1`, `SellNumTrades_LR1`, `BuyVol_LR1`, `SellVol_LR1`, `BuyDollar_LR1`, `SellDollar_LR1`
- Activity and size: `NumTrades_t`, `MFCount`, `SumVolume_t`, `SumValue_t`

## China Level 2 Data

`E:\Data_HFT\Data_L2_China` contains the China A-share CSI1000 Level 2 data.

```text
E:\Data_HFT\Data_L2_China
  top50\
    l2_YYYYMM.csv.gz
    l2tick_YYYYMM.csv.gz
  bottom50\
    l2_YYYYMM.csv.gz
    l2tick_YYYYMM.csv.gz
  csi1000_lob_dataset_report.md
  csi1000_lob_schema.json
  impact.md
```

The dataset covers monthly files from `201801` to `202512`, split into `top50` and `bottom50` buckets. Each bucket has two file families:

- `l2_YYYYMM.csv.gz`: 10-level market-by-price order-book snapshots.
- `l2tick_YYYYMM.csv.gz`: trade / transaction ticks.

The `l2` files contain:

- Keys and time: `date`, `ts`, `sid`, `exch`, `localtime`, `seqno`
- Price and cumulative activity: `last`, `preclose`, `turnover`, `volume`, `tradenum`
- Ten-level ask book: `ap1..ap10`, `av1..av10`
- Ten-level bid book: `bp1..bp10`, `bv1..bv10`
- Ten-level order counts: `nb1..nb10`, `ns1..ns10`
- State flags: `hi`, `lo`, `stale`, `limit_up`, `limit_down`

The `l2tick` files contain:

- Keys and time: `date`, `sid`, `exch`, `time`, `channel`, `seqno`
- Trade fields: `price`, `qty`, `amount`
- Direction or order identifiers: `bsflag`, `buyno`, `sellno`, `bidseq`, `offerseq`

Keep `sid` as a string because some Shenzhen symbols have leading zeros. In downstream analysis, the practical instrument key is usually `exch + sid`.

## Data Generation Scripts

### Database_Quote.py

Path:

```text
project\data_generation\Database_Quote.py
```

Purpose: read `E:\Data_HFT\Quote_1\quote_5stocks.csv`, convert it to partitioned parquet, and add quote-side microstructure metrics.

Main operations:

- Parse `DATE` and `TIME_M` into a nanosecond-level `timestamp`.
- Create normalized `symbol` and `date` fields.
- Validate quotes using positive bid/ask prices, non-negative sizes, `ask >= bid`, and positive total depth.
- Compute `quoted_spread`, `relative_spread`, `midquote`, `microprice`, and `order_book_imbalance`.
- Keep invalid rows but mark derived metrics as missing and set `is_valid_quote=False`.
- Write partitioned parquet to `E:\Data_HFT\Input\Quote_1_parquet_metrics`.

Output layout:

```text
E:\Data_HFT\Input\Quote_1_parquet_metrics
  symbol=AAPL\
    date=2026-03-02\
      part-*.parquet
```

The script also writes `sample_first_chunk.csv` and `_conversion_progress.json`, which are useful for checking schema and conversion progress.

### Database_Trade.py

Path:

```text
project\data_generation\Database_Trade.py
```

Purpose: read `E:\Data_HFT\Trade_1\trade_5stocks.csv`, convert it to partitioned parquet, and add trade-side metrics.

Main operations:

- Parse `DATE` and `TIME_M` into `timestamp`.
- Create normalized `symbol` and `date` fields.
- Validate trades using positive `PRICE` and positive `SIZE`.
- Compute `trade_volume`, `trade_count`, `dollar_volume`, and `log_price`.
- Preserve selected trade metadata such as `TR_SCOND` and `TR_SEQNUM`.
- Write partitioned parquet to `E:\Data_HFT\Input\Trade_1_parquet_metrics`.

Output layout:

```text
E:\Data_HFT\Input\Trade_1_parquet_metrics
  symbol=AAPL\
    date=2026-03-02\
      part-*.parquet
```

### aggregate_hft_parquet_to_taq_intraday.py

Path:

```text
project\data_generation\aggregate_hft_parquet_to_taq_intraday.py
```

Purpose: aggregate quote/trade parquet partitions into the TAQ-like symbol-day panel used by `flow_positioning_hft_overlay.py`.

Main operations:

- Discover common `(symbol, date)` partitions across quote and trade roots.
- Support `--symbols`, `--start-date`, `--end-date`, and `--max-days` filters.
- Restrict the sample to the regular U.S. session, currently `09:30:00` to `16:00:00`.
- Build 1-minute quote bars from valid quotes.
- Infer trade sign using a quote rule with a tick-rule fallback.
- Compute effective spread, realized spread, price impact, signed volume, buy/sell volume, buy/sell dollar flow, trade counts, VWAP, spread, depth, and intraday volatility.
- Write a compressed `csv.gz` with WRDS-Intraday-Indicators-like column names.

Recommended wrapper:

```powershell
.\run_aggregate_hft_to_flow_input.ps1
```

Useful wrapper parameters:

- `QuoteRoot`
- `TradeRoot`
- `Output`
- `Symbols`
- `StartDate`
- `EndDate`
- `MaxDays`

## Strategy File Groups

The project now keeps one notebook/script pair for each research track. Files in the same group implement the same strategy logic and produce the same style of outputs; the difference is only the working format.

### U.S. TAQ / L1 Flow-Positioning HFT Overlay Group

Files:

```text
project\flow_positioning_hft_overlay.py
project\notebooks\L3_11_3_flow_positioning_hft_overlay.ipynb
run_flow_positioning_hft_overlay.ps1
```

This group implements the U.S. TAQ / L1-style market-making fragility overlay. The `.py` file is the canonical command-line runner. The notebook is an expanded version of the same implementation: it contains the script's core functions directly in notebook cells, then runs the workflow section by section: set parameters, load data, construct fragility state, run the base backtest, run bootstrap/placebo/delay/stress diagnostics, render figures, save tables, and inspect outputs. The PowerShell file is a convenience wrapper for running the script from the project root.

#### Inputs

The preferred input is a `csv.gz` file or folder under:

```text
E:\Data_HFT\Input\Flow_Positioning_HFT_Input\Intraday Indicators by WRDS
```

The panel is one row per `date` and `symbol`. It uses price, spread, depth, realized spread, price impact, buy/sell flow, volatility, trade count, volume, and dollar-volume fields. The loader supports both the current `TAQ_INTRADAY_COLUMNS` schema and a retained legacy schema.

Important parameters include:

- `mode`: `auto`, `local_real`, or `synthetic`.
- `taq_path`: input file or folder.
- `universe_size`: number of liquid symbols to keep.
- `min_symbols_per_day`: minimum daily cross-section.
- `sample_months`: recent sample length.
- `bootstrap_paths`, `stress_bootstrap_paths`: simulation path counts.
- `min_training`, `training_window`, `crowding_window`: rolling calibration settings.
- `stage_obsidian` / `--no-stage-obsidian`: whether to stage markdown into local Obsidian paths.

#### Core logic

The pipeline loads and standardizes the symbol-day panel, screens symbols with price/liquidity filters, and builds normalized microstructure state variables. The fragility state combines absolute buy/sell flow imbalance, absolute trade-count imbalance, quoted spread, inverse displayed depth, price impact, and intraday volatility. Higher state values indicate a less stable market-making environment.

The strategy comparison is:

- Strategy B: baseline market-making inventory control without fragility conditioning.
- Strategy A: fragility-aware overlay that scales inventory and quote-width controls when the state is fragile.

The overlay maps fragility into a bounded inventory multiplier between `g_min` and `g_max`. Parameter selection is performed on threshold and slope grids, so the final overlay is not only a fixed hand-picked rule. The script then evaluates wealth, inventory control, selected policy parameters, crowding diagnostics, delay decay, turnover-matched placebo behavior, stress scenarios, certainty equivalents, and expected shortfall.

#### Outputs

Default output root:

```text
E:\Output_HFT\NASDAQ_L1_Positioning_Overlay_Output
```

Main tables:

```text
tables\
  backtest_panel.csv
  bootstrap_summary.csv
  crowding_audit.csv
  decision_card.csv
  delay_decay.csv
  placebo_summary.csv
  stress_summary.csv
  inventory_controls.csv
  policy_parameter_history.csv
  predictive_snapshots.csv
```

Main figures:

```text
figures\
  fig_11x_flow_positioning_backtest.svg
  fig_11x_flow_positioning_crowding.svg
  fig_11x_flow_positioning_distribution.svg
  fig_11x_flow_positioning_mechanism.svg
  fig_11x_flow_positioning_delay_decay.svg
  fig_11x_flow_positioning_stress.svg
  fig_11x_flow_positioning_fast_state.svg
```

The notes folder contains `decision_memo.md`, `figure_manifest.json`, and `source_metadata.json`.

Typical script run:

```powershell
.\run_flow_positioning_hft_overlay.ps1
```

Typical notebook workflow:

```text
Open project\notebooks\L3_11_3_flow_positioning_hft_overlay.ipynb,
edit the configuration cell,
then run the sections from top to bottom.
```

### China L2 Flow-Positioning Overlay Group

Files:

```text
project\notebooks\L3_11_3_china_l2_flow_positioning_overlay.ipynb
project\L3_11_3_china_l2_flow_positioning_overlay.py
run_china_l2_flow_positioning_overlay.ps1
```

This group implements the China A-share CSI1000 Level 2 flow-positioning overlay. The notebook is the interactive research version. The `.py` file is generated from the notebook in the same section order, so it can be run as a script when interactive inspection is not needed. The PowerShell wrapper runs the `.py` version and reminds the user to edit the parameter block near the top of the script for universe, date range, cache, cost, and rebalancing settings.

#### Inputs

The group reads monthly files from:

```text
E:\Data_HFT\Data_L2_China\top50\l2_YYYYMM.csv.gz
E:\Data_HFT\Data_L2_China\top50\l2tick_YYYYMM.csv.gz
E:\Data_HFT\Data_L2_China\bottom50\l2_YYYYMM.csv.gz
E:\Data_HFT\Data_L2_China\bottom50\l2tick_YYYYMM.csv.gz
```

Core configuration variables:

- `DATA_ROOT`: China L2 data root.
- `OUTPUT_ROOT`: output root for tables, figures, and cache.
- `BUCKETS`: usually `top50` and `bottom50`.
- `MONTHS`: selected months.
- `SYMBOLS`: explicit symbol list; if empty, symbols are discovered automatically.
- `MAX_SYMBOLS`: cap after automatic discovery; set to `None` to use all discovered symbols.
- `BAR_FREQ`: bar aggregation frequency.
- `REBALANCE_EVERY_N_BARS`: strategy rebalance interval.
- `USE_FEATURE_CACHE`, `REBUILD_FEATURE_CACHE`: controls for faster restarts.
- `LINEAR_COST_BPS`, `EXTRA_SLIPPAGE_BPS`, `ENTRY_COST_MULTIPLIER`: simplified execution-cost assumptions.

#### Core logic

The pipeline discovers files and symbols, reads L2 snapshots, filters the continuous auction session, removes stale or limit-state quotes, and aggregates the book into minute bars. It then reads `l2tick` trade files, creates signed trade-flow measures, and merges book state with trade-flow state into `feature_bars`.

The signal and state layer includes:

- `flow_z`: standardized signed flow imbalance.
- `depth_imbalance_z`: standardized book-depth imbalance.
- `order_count_imbalance_z`: standardized order-count imbalance.
- `microprice_z`: standardized microprice pressure.
- `spread_bps`: quoted spread in basis points.
- `inverse_depth_5`: inverse five-level depth proxy.
- `realized_vol`: recent realized volatility.
- `fragility_state`: liquidity fragility state.

The notebook/script builds manually weighted signals, IC-weighted signals, and NumPy-only Ridge expected-return models, including interaction and weighted-interaction variants. Fragility is deliberately separated into two roles: as a model feature and as an inventory multiplier.

Strategy variants:

- `B`: baseline expected-return model excluding `fragility_state`.
- `A`: full expected-return model including `fragility_state`, without multiplier.
- `A_FM`: full model plus fragility multiplier.
- `B_LS`, `A_LS`, `A_LS_FM`: long-short research variants.
- `BH`: buy-and-hold benchmark.

The main realistic branch for China A-share cash equities is the long-only / no-short branch. Long-short results are kept as diagnostics for the negative signal tail.

#### Diagnostics and outputs

Diagnostics include signal-component markouts, IC tests, pooled IC, confusion matrices, fragility validation, gross/cost/net/turnover decomposition, bootstrap decision cards, and out-of-sample evaluation after the calibration window.

Default output root:

```text
E:\Output_HFT\China_L2_Flow_Positioning_Overlay_Output
```

Main tables:

```text
tables\
  china_l2_strategy_bars.parquet
  daily_A_vs_B.csv
  portfolio_A_vs_B.csv
  performance_diagnostics.csv
  performance_summary.csv
  strategy_side_summary.csv
  cost_aware_diagnostics.csv
  expected_return_model_table.csv
  decision_card.csv
  signal_component_markout.csv
  signal_component_ic.csv
  signal_component_pooled_ic.csv
  signal_confusion_metrics.csv
  fragility_mechanism.csv
  fragility_validation_deciles.csv
  oos_decision_card.csv
  oos_performance_summary.csv
```

Main figures:

```text
figures\
  china_l2_overlay_wealth.svg
  china_l2_fragility_multiplier.svg
  china_l2_fragility_mechanism.svg
  china_l2_performance_decomposition.svg
  china_l2_oos_wealth.svg
```

Cache:

```text
cache\
  feature_bars_*.parquet
```

Typical script run:

```powershell
.\run_china_l2_flow_positioning_overlay.ps1
```

Typical notebook workflow:

```text
Open project\notebooks\L3_11_3_china_l2_flow_positioning_overlay.ipynb,
edit the configuration cell,
then run from the cache/raw-data section through the save-output section.
```

## Suggested Workflow

U.S. TAQ / L1 route:

1. Place raw quote and trade CSV files under `E:\Data_HFT\Quote_1` and `E:\Data_HFT\Trade_1`.
2. Run `Database_Quote.py` and `Database_Trade.py` to generate parquet metrics.
3. Run `run_aggregate_hft_to_flow_input.ps1` to generate a TAQ-like `csv.gz`.
4. Run either `run_flow_positioning_hft_overlay.ps1` or the notebook `project\notebooks\L3_11_3_flow_positioning_hft_overlay.ipynb`.
5. Review `E:\Output_HFT\NASDAQ_L1_Positioning_Overlay_Output`.

China L2 route:

1. Confirm that `E:\Data_HFT\Data_L2_China` contains `top50` and `bottom50` monthly `l2` and `l2tick` files.
2. Use either `project\notebooks\L3_11_3_china_l2_flow_positioning_overlay.ipynb` for interactive work or `run_china_l2_flow_positioning_overlay.ps1` for a script run.
3. Edit `MONTHS`, `SYMBOLS`, `MAX_SYMBOLS`, `REBALANCE_EVERY_N_BARS`, cache settings, and cost parameters in the configuration block.
4. Keep `USE_FEATURE_CACHE=True` if a valid cache already exists.
5. Run through the save-output section or let the script complete.
6. Review `E:\Output_HFT\China_L2_Flow_Positioning_Overlay_Output`.

## Notes

- The U.S. `Flow_Positioning_HFT_Input` file can be a locally generated WRDS-like proxy. It is not necessarily an original licensed WRDS Intraday Indicators file.
- The China `l2` data is an order-book snapshot stream, while `l2tick` is a trade-tick stream. They should be merged through as-of logic or bar aggregation, not treated as naturally synchronous rows.
- For China A-share cash equities, the long-only / no-short branch is the realistic strategy interpretation. Long-short outputs are research diagnostics.
- Same-name output files are generally overwritten. In the notebook, `CLEAN_OUTPUT=True` clears the output folder but keeps the cache folder so repeated runs are faster.
