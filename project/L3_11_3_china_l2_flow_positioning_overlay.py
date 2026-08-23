# Auto-generated script version of project/notebooks/L3_11_3_china_l2_flow_positioning_overlay.ipynb
# Edit the parameter block near the top before running if needed.
# Regenerate from the notebook if the notebook logic changes materially.


# # China L2 Flow-Positioning Overlay
#
# This notebook turns `china_l2_flow_positioning_overlay.py` into a step-by-step research workflow. Each section produces an intermediate object that can be inspected before moving on. The strategy logic is unchanged: build one-minute L2 and trade-flow bars, create a long-only flow-positioning baseline, then apply a bounded fragility multiplier to reduce exposure when the order book looks fragile.


# ## 1. Load Packages
#
# This section imports the packages used throughout the notebook. `pandas` and `numpy` handle the panel data and numerical transforms, `matplotlib` creates the figures, `Path` keeps file paths explicit, and `gzip` reads the compressed CSI 1000 CSV files. No market data are loaded here, so this cell is mainly an environment check.


# %%
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import gzip
import hashlib
import json
import shutil
from pathlib import Path   

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 160)

try:
    from IPython.display import display  # type: ignore
except Exception:
    def display(*objects):
        for obj in objects:
            try:
                print(obj.to_string() if hasattr(obj, "to_string") else obj)
            except Exception:
                print(repr(obj))

# ## 2. Set Parameters
#
# This section holds the knobs you are most likely to edit. Change `DATA_ROOT`, `OUTPUT_ROOT`, `BUCKETS`, `MONTHS`, `SYMBOLS`, and `MAX_SYMBOLS` here. If `SYMBOLS` is empty, the notebook discovers symbols from the selected files and keeps the first `MAX_SYMBOLS`; set `MAX_SYMBOLS = None` to use every discovered symbol.


# %%
DATA_ROOT = Path(r"E:\Data_HFT\Data_L2_China")
OUTPUT_ROOT = Path(r"E:\Output_HFT\China_L2_Flow_Positioning_Overlay_Output")

BUCKETS = ("top50", "bottom50")
MONTHS = tuple(f"{year}{month:02d}" for year in range(2018, 2026) for month in range(1, 13))
SYMBOLS: tuple[str, ...] = ()
MAX_SYMBOLS: int | None = 20
CLEAN_OUTPUT = True

BAR_FREQ = "1min"
CONTINUOUS_START_AM = "09:30:00"
CONTINUOUS_END_AM = "11:30:00"
CONTINUOUS_START_PM = "13:00:00"
CONTINUOUS_END_PM = "15:00:00"

LOOKBACK_BARS = 60
MIN_HISTORY_BARS = 20
ENTRY_Z = 1.75
MAX_LONG_POSITION = 0.50
POSITION_CHANGE_THRESHOLD = 0.10
REBALANCE_EVERY_N_BARS = 3
COST_AWARE_ENTRY = True
ENTRY_COST_MULTIPLIER = 1.0
SIGNAL_CALIBRATION_HORIZON_BARS = REBALANCE_EVERY_N_BARS
USE_ML_EXPECTED_RETURN = True
EXPECTED_RETURN_RIDGE_ALPHA = 10.0
EXPECTED_RETURN_MODEL = "weighted_ridge_interactions"

EXPECTED_RETURN_FEATURES = [
    "flow_z",
    "depth_imbalance_z",
    "order_count_imbalance_z",
    "microprice_z",
    "spread_bps",
    "inverse_depth_5",
    "realized_vol",
    "fragility_state",
]

FRAGILITY_THRESHOLD = 1.00
FRAGILITY_SLOPE = 0.40
G_MIN = 0.25
G_MAX = 1.00

LINEAR_COST_BPS = 1.0
EXTRA_SLIPPAGE_BPS = 0.5
MAX_SPREAD_BPS = 300.0
BOOTSTRAP_PATHS = 1000
BOOTSTRAP_BLOCK_LENGTH = 60
RISK_AVERSION_GAMMA = 6.0

USE_FEATURE_CACHE = True
REBUILD_FEATURE_CACHE = True
FEATURE_CACHE_VERSION = "v2"
CACHE_ROOT = OUTPUT_ROOT / "cache"

TABLE_DIR = OUTPUT_ROOT / "tables"
FIGURE_DIR = OUTPUT_ROOT / "figures"

print("Data root:", DATA_ROOT)
print("Output root:", OUTPUT_ROOT)
print("Buckets:", BUCKETS)
print("Months:", MONTHS)
print("Symbols:", SYMBOLS if SYMBOLS else "auto")
print("Max symbols:", MAX_SYMBOLS)

# ## 3. Prepare Output Folders
#
# This section creates the output folders used by the later save step. When `CLEAN_OUTPUT=True`, the existing contents inside `OUTPUT_ROOT` are removed before new tables and figures are written. When it is `False`, same-name files are overwritten, while unrelated old files are left in place.


# %%
if CLEAN_OUTPUT and OUTPUT_ROOT.exists():
    for child in OUTPUT_ROOT.iterdir():
        if child.resolve() == CACHE_ROOT.resolve():
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

print("Tables:", TABLE_DIR)
print("Figures:", FIGURE_DIR)
print("Cache:", CACHE_ROOT)

# ## 4. Optional Feature Cache Fast Load
#
# This optional section lets you skip the slow raw `l2` and `l2tick` gzip loading after VSCode or the kernel restarts. The cache stores `feature_bars` after the one-minute L2/tick merge, signal construction, and fragility construction. If the cache exists and `REBUILD_FEATURE_CACHE=False`, run sections 1-4 and then jump directly to the position and PnL sections; if you changed the data universe, bar frequency, signal construction, or fragility construction, set `REBUILD_FEATURE_CACHE=True` and rebuild from the raw files once.


# %%
def make_feature_cache_key() -> str:
    payload = {
        "version": FEATURE_CACHE_VERSION,
        "data_root": str(DATA_ROOT),
        "buckets": list(BUCKETS),
        "months": list(MONTHS),
        "symbols": list(SYMBOLS),
        "max_symbols": MAX_SYMBOLS,
        "bar_freq": BAR_FREQ,
        "lookback_bars": LOOKBACK_BARS,
        "min_history_bars": MIN_HISTORY_BARS,
        "fragility_threshold": FRAGILITY_THRESHOLD,
        "fragility_slope": FRAGILITY_SLOPE,
        "g_min": G_MIN,
        "g_max": G_MAX,
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


FEATURE_CACHE_KEY = make_feature_cache_key()
FEATURE_CACHE_PATH = CACHE_ROOT / f"feature_bars_{FEATURE_CACHE_KEY}.parquet"
FEATURE_CACHE_META_PATH = CACHE_ROOT / f"feature_bars_{FEATURE_CACHE_KEY}.json"
feature_cache_loaded = False

if USE_FEATURE_CACHE and FEATURE_CACHE_PATH.exists() and not REBUILD_FEATURE_CACHE:
    feature_bars = pd.read_parquet(FEATURE_CACHE_PATH)
    skipped_inputs = []
    feature_cache_loaded = True
    print("Loaded feature cache:", FEATURE_CACHE_PATH)
    print("Rows:", len(feature_bars))
    print("Date range:", feature_bars["date"].min(), "to", feature_bars["date"].max())
    print("Instruments:", feature_bars["instrument"].nunique())
else:
    print("Feature cache not loaded. Run the raw-data sections through fragility construction to build it.")
    print("Expected cache path:", FEATURE_CACHE_PATH)

# ## 5. Basic Reading Helpers
#
# This section defines small helper routines used by later cells. They filter the continuous auction session, read compressed CSV files with available columns only, coerce numeric fields, build timestamps, and compute prior rolling z-scores. Keeping these helpers separate avoids repeating the same cleaning logic inside each processing step.


# %%
def continuous_session_mask(timestamp: pd.Series) -> pd.Series:
    clock = timestamp.dt.strftime("%H:%M:%S")
    morning = clock.between(CONTINUOUS_START_AM, CONTINUOUS_END_AM, inclusive="left")
    afternoon = clock.between(CONTINUOUS_START_PM, CONTINUOUS_END_PM, inclusive="left")
    return morning | afternoon


def read_gzip_csv(path: Path, usecols: list[str]) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        header = pd.read_csv(handle, nrows=0).columns.tolist()
    available = [column for column in usecols if column in header]
    return pd.read_csv(
        path,
        usecols=available,
        dtype={"date": "string", "sid": "string", "exch": "string"},
        low_memory=False,
    )


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def make_timestamp(date: pd.Series, time: pd.Series) -> pd.Series:
    return pd.to_datetime(
        date.astype("string") + " " + time.astype("string"),
        format="%Y%m%d %H:%M:%S.%f",
        errors="coerce",
    )


def prior_zscore(series: pd.Series, lookback: int = LOOKBACK_BARS, min_obs: int = MIN_HISTORY_BARS) -> pd.Series:
    mean = series.rolling(lookback, min_periods=min_obs).mean().shift(1)
    std = series.rolling(lookback, min_periods=min_obs).std(ddof=0).shift(1)
    z = (series - mean) / std.replace(0.0, np.nan)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-6.0, 6.0)


def prior_robust_zscore(series: pd.Series, lookback: int = LOOKBACK_BARS, min_obs: int = MIN_HISTORY_BARS) -> pd.Series:
    median = series.rolling(lookback, min_periods=min_obs).median().shift(1)
    mad = (series - median).abs().rolling(lookback, min_periods=min_obs).median().shift(1)
    z = (series - median) / (1.4826 * mad + 1e-9)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4.0, 4.0)


def apply_hysteresis(target: pd.Series) -> pd.Series:
    values = np.zeros(len(target), dtype="float64")
    for idx, current in enumerate(target.fillna(0.0).to_numpy()):
        previous = values[idx - 1] if idx else 0.0
        values[idx] = previous if abs(current - previous) < POSITION_CHANGE_THRESHOLD else current
    return pd.Series(values, index=target.index)

# ## 6. Discover and Select Symbols
#
# This section scans the selected L2 snapshot files for stock identifiers and builds the working universe. It does not read the full order book; it only samples enough rows to discover `sid` values. The resulting `selected_symbols` and `selected_symbol_set` are reused by both the L2 snapshot loader and the trade tick loader.


# %%
def normalize_months(months) -> tuple[str, ...]:
    if isinstance(months, str):
        return (months,)
    return tuple(str(month) for month in months)


def scan_l2_symbol_files(data_root: Path, buckets, months) -> pd.DataFrame:
    rows = []
    for bucket in tuple(buckets):
        for month in normalize_months(months):
            path = data_root / str(bucket) / f"l2_{month}.csv.gz"
            rows.append(
                {
                    "bucket": str(bucket),
                    "month": month,
                    "path": str(path),
                    "exists": path.exists(),
                    "size_mb": round(path.stat().st_size / 1024**2, 2) if path.exists() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def discover_symbols(data_root: Path, buckets, months, sample_rows: int = 200_000) -> list[str]:
    found: set[str] = set()
    scan = scan_l2_symbol_files(data_root, buckets, months)
    existing = scan.loc[scan["exists"]]
    if existing.empty:
        display(scan)
        raise FileNotFoundError(
            "No L2 files were found. Check DATA_ROOT, BUCKETS, and MONTHS. "
            "Expected files look like DATA_ROOT / bucket / l2_YYYYMM.csv.gz."
        )

    read_errors = []
    for row in existing.itertuples(index=False):
        path = Path(row.path)
        try:
            sample = pd.read_csv(path, usecols=["date", "sid"], dtype={"sid": "string"}, nrows=sample_rows)
        except ValueError as exc:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            read_errors.append({"path": str(path), "error": str(exc), "columns_head": header[:20]})
            continue
        except Exception as exc:
            read_errors.append({"path": str(path), "error": repr(exc), "columns_head": None})
            continue
        found.update(sample["sid"].dropna().astype(str).unique().tolist())

    if read_errors:
        print("Some files could not be scanned for symbols:")
        display(pd.DataFrame(read_errors))

    if not found:
        display(scan)
        raise ValueError("No symbols were discovered from the existing L2 files.")
    return sorted(found)


MONTHS = normalize_months(globals().get("MONTHS", ("202201",)))
BUCKETS = tuple(globals().get("BUCKETS", ("top50", "bottom50")))
SYMBOLS = tuple(globals().get("SYMBOLS", ()))
MAX_SYMBOLS = globals().get("MAX_SYMBOLS", 20)

symbol_file_scan = scan_l2_symbol_files(DATA_ROOT, BUCKETS, MONTHS)
display(symbol_file_scan)

if SYMBOLS:
    selected_symbols = sorted(set(map(str, SYMBOLS)))
else:
    discovered_symbols = discover_symbols(DATA_ROOT, BUCKETS, MONTHS)
    selected_symbols = discovered_symbols[:MAX_SYMBOLS] if MAX_SYMBOLS is not None else discovered_symbols

if not selected_symbols:
    raise ValueError("Selected symbol list is empty. Set SYMBOLS explicitly or check DATA_ROOT / BUCKETS / MONTHS.")

selected_symbol_set = set(selected_symbols)
print(f"Selected symbols: {len(selected_symbols)}")
display(pd.DataFrame({"sid": selected_symbols}).head(20))

# ## 7. Load L2 Snapshots and Build One-Minute Book Bars
#
# This section reads `l2_YYYYMM.csv.gz`, keeps continuous auction observations, removes stale or limit-state quotes, and converts high-frequency book snapshots into one-minute bars. Each bar keeps the last valid book state in that minute and computes mid price, spread, microprice, depth, and order-count imbalance features.


# %%
def load_l2_month(path: Path, symbols: set[str]) -> pd.DataFrame:
    base = ["date", "ts", "sid", "exch", "last", "turnover", "volume", "tradenum", "localtime", "seqno", "stale", "limit_up", "limit_down"]
    levels = [f"{prefix}{idx}" for prefix in ["ap", "av", "bp", "bv", "nb", "ns"] for idx in range(1, 11)]
    frame = read_gzip_csv(path, base + levels)
    if symbols:
        frame = frame.loc[frame["sid"].astype(str).isin(symbols)].copy()
    if frame.empty:
        return frame
    frame["timestamp"] = make_timestamp(frame["date"], frame["ts"])
    frame = frame.loc[frame["timestamp"].notna() & continuous_session_mask(frame["timestamp"])].copy()
    for column in ["last", "turnover", "volume", "tradenum", *levels]:
        if column in frame.columns:
            frame[column] = numeric(frame, column)
    for flag in ["stale", "limit_up", "limit_down"]:
        if flag in frame.columns:
            frame[flag] = frame[flag].astype("string").str.lower().isin(["true", "1", "t", "yes"])
        else:
            frame[flag] = False
    return frame.sort_values(["exch", "sid", "date", "timestamp", "seqno"], kind="stable")


def build_l2_bars(l2: pd.DataFrame) -> pd.DataFrame:
    if l2.empty:
        return pd.DataFrame()
    l2 = l2.copy()
    l2["bar_time"] = l2["timestamp"].dt.floor(BAR_FREQ)
    last_columns = ["last", "turnover", "volume", "tradenum", "stale", "limit_up", "limit_down"]
    level_columns = [f"{prefix}{idx}" for prefix in ["ap", "av", "bp", "bv", "nb", "ns"] for idx in range(1, 11)]
    bars = (
        l2.groupby(["exch", "sid", "date", "bar_time"], sort=True)[last_columns + level_columns]
        .last()
        .reset_index()
        .sort_values(["exch", "sid", "date", "bar_time"], kind="stable")
    )
    valid_top = bars["bp1"].gt(0) & bars["ap1"].gt(0) & bars["bp1"].le(bars["ap1"])
    bars = bars.loc[valid_top & ~bars["stale"] & ~bars["limit_up"] & ~bars["limit_down"]].copy()
    if bars.empty:
        return bars
    bars["instrument"] = bars["exch"].astype(str) + "_" + bars["sid"].astype(str)
    bars["mid"] = (bars["bp1"] + bars["ap1"]) / 2.0
    bars["spread"] = bars["ap1"] - bars["bp1"]
    bars["spread_bps"] = 1e4 * bars["spread"] / bars["mid"]
    bars["microprice"] = (bars["ap1"] * bars["bv1"] + bars["bp1"] * bars["av1"]) / (bars["av1"] + bars["bv1"]).replace(0.0, np.nan)
    bars["microprice_edge_bps"] = 1e4 * (bars["microprice"] - bars["mid"]) / bars["mid"]
    for depth in [1, 5, 10]:
        bid = bars[[f"bv{i}" for i in range(1, depth + 1)]].sum(axis=1)
        ask = bars[[f"av{i}" for i in range(1, depth + 1)]].sum(axis=1)
        nb = bars[[f"nb{i}" for i in range(1, depth + 1)]].sum(axis=1)
        ns = bars[[f"ns{i}" for i in range(1, depth + 1)]].sum(axis=1)
        bars[f"bid_depth_{depth}"] = bid
        bars[f"ask_depth_{depth}"] = ask
        bars[f"depth_imbalance_{depth}"] = (bid - ask) / (bid + ask).replace(0.0, np.nan)
        bars[f"order_count_imbalance_{depth}"] = (nb - ns) / (nb + ns).replace(0.0, np.nan)
    group = bars.groupby("instrument", group_keys=False)
    bars["volume_delta"] = group["volume"].diff().clip(lower=0.0).fillna(0.0)
    bars["turnover_delta"] = group["turnover"].diff().clip(lower=0.0).fillna(0.0)
    bars["tradenum_delta"] = group["tradenum"].diff().clip(lower=0.0).fillna(0.0)
    bars["mid_return_next"] = group["mid"].shift(-1) / bars["mid"] - 1.0
    bars["mid_log_return"] = np.log(bars["mid"]).groupby(bars["instrument"]).diff()
    return bars.replace([np.inf, -np.inf], np.nan)


l2_bar_frames = []
skipped_inputs = []
for bucket in BUCKETS:
    for month in MONTHS:
        l2_path = DATA_ROOT / bucket / f"l2_{month}.csv.gz"
        if not l2_path.exists():
            skipped_inputs.append({"bucket": bucket, "month": month, "stage": "l2", "reason": "missing l2 file"})
            continue
        print("Loading L2:", bucket, month)
        l2_month = load_l2_month(l2_path, selected_symbol_set)
        bars_month = build_l2_bars(l2_month)
        if bars_month.empty:
            skipped_inputs.append({"bucket": bucket, "month": month, "stage": "l2", "reason": "empty bars"})
            continue
        bars_month["bucket"] = bucket
        bars_month["month"] = month
        l2_bar_frames.append(bars_month)

raw_l2_bars = pd.concat(l2_bar_frames, ignore_index=True) if l2_bar_frames else pd.DataFrame()
print("L2 bar rows:", len(raw_l2_bars))
print("Instruments:", raw_l2_bars["instrument"].nunique() if not raw_l2_bars.empty else 0)
display(raw_l2_bars.head())

# ## 8. Load Trade Ticks and Build One-Minute Order Flow
#
# This section reads `l2tick_YYYYMM.csv.gz` and aggregates event-driven trades into the same one-minute grid. Trade direction uses `bsflag` when available and falls back to the tick rule when needed. The output `tick_bars` contains signed quantity, total quantity, traded amount, trade count, and trade imbalance.


# %%
def load_tick_month(path: Path, symbols: set[str]) -> pd.DataFrame:
    usecols = ["date", "sid", "exch", "time", "price", "qty", "amount", "bsflag", "channel", "seqno"]
    ticks = read_gzip_csv(path, usecols)
    if symbols:
        ticks = ticks.loc[ticks["sid"].astype(str).isin(symbols)].copy()
    if ticks.empty:
        return ticks
    ticks["timestamp"] = make_timestamp(ticks["date"], ticks["time"])
    ticks = ticks.loc[ticks["timestamp"].notna() & continuous_session_mask(ticks["timestamp"])].copy()
    ticks["price"] = numeric(ticks, "price")
    ticks["qty"] = numeric(ticks, "qty")
    ticks["amount"] = numeric(ticks, "amount")
    ticks = ticks.loc[ticks["price"].gt(0) & ticks["qty"].gt(0)].copy()
    ticks["instrument"] = ticks["exch"].astype(str) + "_" + ticks["sid"].astype(str)
    ticks = ticks.sort_values(["instrument", "date", "timestamp", "seqno"], kind="stable")
    sign_direct = ticks["bsflag"].astype("string").str.upper().map({"B": 1.0, "S": -1.0, "N": 0.0}).fillna(np.nan)
    tick_sign = ticks.groupby("instrument")["price"].diff().pipe(np.sign).replace(0.0, np.nan)
    ticks["trade_sign"] = sign_direct.where(sign_direct.notna(), tick_sign.groupby(ticks["instrument"]).ffill()).fillna(0.0)
    ticks["bar_time"] = ticks["timestamp"].dt.floor(BAR_FREQ)
    return ticks


def aggregate_ticks(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(columns=["instrument", "date", "bar_time", "signed_qty", "tick_qty", "tick_amount", "tick_count", "buy_qty", "sell_qty", "trade_imbalance"])
    ticks = ticks.copy()
    ticks["signed_qty"] = ticks["trade_sign"] * ticks["qty"]
    grouped = ticks.groupby(["instrument", "date", "bar_time"], as_index=False).agg(
        signed_qty=("signed_qty", "sum"),
        tick_qty=("qty", "sum"),
        tick_amount=("amount", "sum"),
        tick_count=("qty", "size"),
        buy_qty=("qty", lambda s: float(s[ticks.loc[s.index, "trade_sign"].gt(0)].sum())),
        sell_qty=("qty", lambda s: float(s[ticks.loc[s.index, "trade_sign"].lt(0)].sum())),
    )
    grouped["trade_imbalance"] = grouped["signed_qty"] / grouped["tick_qty"].replace(0.0, np.nan)
    return grouped.replace([np.inf, -np.inf], np.nan)


tick_bar_frames = []
for bucket in BUCKETS:
    for month in MONTHS:
        tick_path = DATA_ROOT / bucket / f"l2tick_{month}.csv.gz"
        if not tick_path.exists():
            skipped_inputs.append({"bucket": bucket, "month": month, "stage": "tick", "reason": "missing tick file"})
            continue
        print("Loading ticks:", bucket, month)
        ticks_month = load_tick_month(tick_path, selected_symbol_set)
        tick_bars_month = aggregate_ticks(ticks_month)
        if tick_bars_month.empty:
            skipped_inputs.append({"bucket": bucket, "month": month, "stage": "tick", "reason": "empty tick bars"})
            continue
        tick_bars_month["bucket"] = bucket
        tick_bars_month["month"] = month
        tick_bar_frames.append(tick_bars_month)

tick_bars = pd.concat(tick_bar_frames, ignore_index=True) if tick_bar_frames else pd.DataFrame()
print("Tick bar rows:", len(tick_bars))
display(tick_bars.head())

# ## 9. Merge L2 Bars and Trade Flow
#
# This section combines the one-minute book panel with the one-minute trade-flow panel. The book side contributes price, spread, depth, and imbalance state, while the tick side contributes realized order flow. If a minute has no trades, the later signal step falls back to top-of-book imbalance as the flow proxy.


# %%
if raw_l2_bars.empty:
    raise RuntimeError("No usable L2 bars were built. Check DATA_ROOT, BUCKETS, MONTHS, and SYMBOLS.")

merge_keys = ["instrument", "date", "bar_time"]
raw_panel = raw_l2_bars.merge(
    tick_bars.drop(columns=["bucket", "month"], errors="ignore"),
    on=merge_keys,
    how="left",
)

print("Merged rows:", len(raw_panel))
print("Date range:", raw_panel["date"].min(), "to", raw_panel["date"].max())
print("Instruments:", raw_panel["instrument"].nunique())
display(raw_panel[["bucket", "date", "instrument", "bar_time", "mid", "spread_bps", "tick_qty", "trade_imbalance"]].head())

# ## 10. Build the Flow-Positioning Signal
#
# This section creates the directional signal used by the long-only baseline. `flow_z` measures signed order flow, `depth_imbalance_z` measures five-level depth pressure, `order_count_imbalance_z` measures five-level order-count pressure, and `microprice_z` measures microprice pressure. The final `raw_signal` is a manually designed weighted combination of these standardized components.


# %%
feature_bars = raw_panel.sort_values(["instrument", "date", "bar_time"], kind="stable").copy()
feature_bars["trade_imbalance"] = feature_bars["trade_imbalance"].fillna(0.0)
feature_bars["signed_flow_proxy"] = np.where(
    feature_bars["tick_qty"].fillna(0.0).gt(0),
    feature_bars["trade_imbalance"],
    feature_bars["depth_imbalance_1"].fillna(0.0),
)
feature_bars["total_depth_5"] = feature_bars["bid_depth_5"] + feature_bars["ask_depth_5"]
feature_bars["inverse_depth_5"] = 1.0 / np.sqrt(feature_bars["total_depth_5"].clip(lower=1.0))
feature_bars["realized_vol"] = (
    feature_bars.groupby("instrument")["mid_log_return"]
    .transform(lambda s: s.rolling(LOOKBACK_BARS, min_periods=MIN_HISTORY_BARS).std(ddof=0).shift(1))
    .fillna(0.0)
)

for raw, zcol in [
    ("signed_flow_proxy", "flow_z"),
    ("depth_imbalance_5", "depth_imbalance_z"),
    ("order_count_imbalance_5", "order_count_imbalance_z"),
    ("microprice_edge_bps", "microprice_z"),
]:
    feature_bars[zcol] = feature_bars.groupby("instrument", group_keys=False)[raw].apply(prior_zscore)

SIGNAL_BASE_COMPONENTS = [
    "flow_z",
    "depth_imbalance_z",
    "order_count_imbalance_z",
    "microprice_z",
]

EXPECTED_RETURN_FEATURES = [
    "flow_z",
    "depth_imbalance_z",
    "order_count_imbalance_z",
    "microprice_z",
    "spread_bps",
    "inverse_depth_5",
    "realized_vol",
    "fragility_state",
]

ORIGINAL_SIGNAL_WEIGHTS = {
    "flow_z": 0.45,
    "depth_imbalance_z": 0.25,
    "order_count_imbalance_z": 0.15,
    "microprice_z": 0.15,
}

feature_bars["raw_signal"] = sum(
    weight * feature_bars[column] for column, weight in ORIGINAL_SIGNAL_WEIGHTS.items()
).clip(-6.0, 6.0)

# Estimate alternative mathematical weights on the first 70% of timestamps.
# They are then applied to the full sample for diagnostics and comparison.
WEIGHT_TRAIN_FRACTION = 0.70
RIDGE_ALPHA = 10.0
unique_times = np.array(sorted(feature_bars["bar_time"].dropna().unique()))
train_cutoff_idx = max(1, int(len(unique_times) * WEIGHT_TRAIN_FRACTION))
weight_train_end = unique_times[min(train_cutoff_idx, len(unique_times) - 1)] if len(unique_times) else pd.NaT
weight_train_mask = feature_bars["bar_time"].le(weight_train_end)
weight_train_sample = feature_bars.loc[
    weight_train_mask,
    ["bar_time", "mid_return_next", *SIGNAL_BASE_COMPONENTS],
].replace([np.inf, -np.inf], np.nan).dropna().copy()

# IC-weighted signal: use average cross-sectional Spearman IC as nonnegative weight.
ic_weight_rows = []
for component in SIGNAL_BASE_COMPONENTS:
    ic_values = []
    for _, group in weight_train_sample[["bar_time", component, "mid_return_next"]].groupby("bar_time"):
        if len(group) < 3 or group[component].nunique() < 2 or group["mid_return_next"].nunique() < 2:
            continue
        ic = group[component].corr(group["mid_return_next"], method="spearman")
        if pd.notna(ic):
            ic_values.append(float(ic))
    mean_ic = float(np.mean(ic_values)) if ic_values else 0.0
    ic_weight_rows.append({"signal": "raw_signal_ic_weighted", "component": component, "raw_weight": mean_ic})

ic_weights_raw = pd.Series({row["component"]: max(row["raw_weight"], 0.0) for row in ic_weight_rows}, dtype="float64")
if ic_weights_raw.sum() <= 0.0:
    ic_weights = pd.Series(1.0 / len(SIGNAL_BASE_COMPONENTS), index=SIGNAL_BASE_COMPONENTS, dtype="float64")
else:
    ic_weights = ic_weights_raw / ic_weights_raw.sum()

feature_bars["raw_signal_ic_weighted"] = sum(
    ic_weights[column] * feature_bars[column] for column in SIGNAL_BASE_COMPONENTS
).clip(-6.0, 6.0)

# Ridge signal: estimate marginal coefficients with L2 regularization, then normalize
# coefficients by absolute sum so the score is on a comparable scale.
ridge_sample = weight_train_sample.copy()
X_train = ridge_sample[SIGNAL_BASE_COMPONENTS].to_numpy(dtype="float64")
y_train = ridge_sample["mid_return_next"].to_numpy(dtype="float64")
if len(ridge_sample) >= len(SIGNAL_BASE_COMPONENTS):
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    x_std = np.where(x_std == 0.0, 1.0, x_std)
    y_mean = y_train.mean()
    X_centered = (X_train - x_mean) / x_std
    y_centered = y_train - y_mean
    beta = np.linalg.solve(
        X_centered.T @ X_centered + RIDGE_ALPHA * np.eye(len(SIGNAL_BASE_COMPONENTS)),
        X_centered.T @ y_centered,
    )
else:
    x_mean = np.zeros(len(SIGNAL_BASE_COMPONENTS), dtype="float64")
    x_std = np.ones(len(SIGNAL_BASE_COMPONENTS), dtype="float64")
    beta = np.zeros(len(SIGNAL_BASE_COMPONENTS), dtype="float64")

ridge_weights = pd.Series(beta, index=SIGNAL_BASE_COMPONENTS, dtype="float64")
if ridge_weights.abs().sum() <= 0.0:
    ridge_weights = pd.Series(1.0 / len(SIGNAL_BASE_COMPONENTS), index=SIGNAL_BASE_COMPONENTS, dtype="float64")
else:
    ridge_weights = ridge_weights / ridge_weights.abs().sum()

X_all = feature_bars[SIGNAL_BASE_COMPONENTS].to_numpy(dtype="float64")
feature_bars["raw_signal_ridge"] = ((X_all - x_mean) / x_std @ ridge_weights.to_numpy()).clip(-6.0, 6.0)

signal_weight_table = pd.DataFrame(
    [{"signal": "raw_signal", "component": component, "weight": ORIGINAL_SIGNAL_WEIGHTS[component], "train_end": str(weight_train_end)} for component in SIGNAL_BASE_COMPONENTS]
    + [{"signal": "raw_signal_ic_weighted", "component": component, "weight": float(ic_weights[component]), "train_end": str(weight_train_end)} for component in SIGNAL_BASE_COMPONENTS]
    + [{"signal": "raw_signal_ridge", "component": component, "weight": float(ridge_weights[component]), "train_end": str(weight_train_end)} for component in SIGNAL_BASE_COMPONENTS]
)

display(signal_weight_table)
display(feature_bars[["date", "instrument", "bar_time", *SIGNAL_BASE_COMPONENTS, "raw_signal", "raw_signal_ic_weighted", "raw_signal_ridge"]].head(10))
feature_bars[["raw_signal", "raw_signal_ic_weighted", "raw_signal_ridge"]].describe()

# ## 11. Build Fragility State and Inventory Multiplier
#
# This section builds the L2 fragility state from four stress channels: absolute flow pressure, wider spread, thinner five-level depth, and higher short-term volatility. Each channel is converted to a prior robust z-score, then averaged into `fragility_state`. When fragility rises above the threshold, `inventory_multiplier_A` scales exposure down but never below `G_MIN`.


# %%
for raw, zcol in [
    ("signed_flow_proxy", "abs_flow_fragility_z"),
    ("spread_bps", "spread_fragility_z"),
    ("inverse_depth_5", "depth_fragility_z"),
    ("realized_vol", "vol_fragility_z"),
]:
    source = feature_bars[raw].abs() if raw == "signed_flow_proxy" else feature_bars[raw]
    feature_bars[zcol] = source.groupby(feature_bars["instrument"], group_keys=False).apply(prior_robust_zscore)

feature_bars["fragility_state"] = feature_bars[
    ["abs_flow_fragility_z", "spread_fragility_z", "depth_fragility_z", "vol_fragility_z"]
].mean(axis=1)
feature_bars["inventory_multiplier_A"] = (
    1.0 - FRAGILITY_SLOPE * (feature_bars["fragility_state"] - FRAGILITY_THRESHOLD).clip(lower=0.0)
).clip(G_MIN, G_MAX)

display(feature_bars[["date", "instrument", "bar_time", "fragility_state", "inventory_multiplier_A", "spread_bps", "total_depth_5", "realized_vol"]].head(10))
feature_bars[["fragility_state", "inventory_multiplier_A"]].describe()

if USE_FEATURE_CACHE:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    feature_bars.to_parquet(FEATURE_CACHE_PATH, index=False)
    feature_cache_meta = {
        "cache_key": FEATURE_CACHE_KEY,
        "cache_path": str(FEATURE_CACHE_PATH),
        "rows": int(len(feature_bars)),
        "date_min": str(feature_bars["date"].min()),
        "date_max": str(feature_bars["date"].max()),
        "n_instruments": int(feature_bars["instrument"].nunique()),
        "months": list(MONTHS),
        "buckets": list(BUCKETS),
        "symbols": list(SYMBOLS),
        "max_symbols": MAX_SYMBOLS,
        "bar_freq": BAR_FREQ,
        "feature_cache_version": FEATURE_CACHE_VERSION,
    }
    FEATURE_CACHE_META_PATH.write_text(json.dumps(feature_cache_meta, indent=2), encoding="utf-8")
    print("Feature cache written:", FEATURE_CACHE_PATH)

# ## 12. Markout and IC Tests for Signal Components
#
# This section evaluates each component of the signal before using the combined strategy rule. The markout test sorts observations into factor deciles and measures future mid-price returns over several horizons, so a useful bullish factor should generally show stronger future returns in higher deciles. The IC test computes cross-sectional Pearson and Spearman correlations between each factor and future returns at each minute, then summarizes the average IC, volatility, t-statistic, and positive-IC rate.


# %%
SIGNAL_COMPONENTS = [
    *EXPECTED_RETURN_FEATURES,
    "raw_signal",
    "raw_signal_ic_weighted",
    "raw_signal_ridge",
]
MARKOUT_HORIZONS = [1, 5, 10]
MIN_IC_SYMBOLS = 5

factor_eval = feature_bars.sort_values(["instrument", "date", "bar_time"], kind="stable").copy()
for horizon in MARKOUT_HORIZONS:
    factor_eval[f"future_return_{horizon}m"] = (
        factor_eval.groupby("instrument")["mid"].shift(-horizon) / factor_eval["mid"] - 1.0
    )

markout_rows = []
markout_summary_rows = []
for factor in SIGNAL_COMPONENTS:
    for horizon in MARKOUT_HORIZONS:
        return_col = f"future_return_{horizon}m"
        sample = factor_eval[[factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
        if sample.empty or sample[factor].nunique() < 3:
            continue
        sample["factor_decile"] = pd.qcut(sample[factor], q=10, labels=False, duplicates="drop") + 1
        grouped = sample.groupby("factor_decile", as_index=False).agg(
            observations=(return_col, "size"),
            mean_factor=(factor, "mean"),
            mean_return_bps=(return_col, lambda s: 1e4 * float(s.mean())),
            median_return_bps=(return_col, lambda s: 1e4 * float(s.median())),
            hit_rate=(return_col, lambda s: float((s > 0.0).mean())),
        )
        grouped["factor"] = factor
        grouped["horizon_min"] = horizon
        markout_rows.append(grouped)
        if len(grouped) >= 2:
            low = grouped.sort_values("factor_decile").iloc[0]
            high = grouped.sort_values("factor_decile").iloc[-1]
            monotonic_corr = grouped["factor_decile"].corr(grouped["mean_return_bps"], method="spearman")
            markout_summary_rows.append(
                {
                    "factor": factor,
                    "horizon_min": horizon,
                    "low_decile_return_bps": float(low["mean_return_bps"]),
                    "high_decile_return_bps": float(high["mean_return_bps"]),
                    "high_minus_low_bps": float(high["mean_return_bps"] - low["mean_return_bps"]),
                    "decile_monotonic_spearman": float(monotonic_corr) if pd.notna(monotonic_corr) else np.nan,
                    "observations": int(grouped["observations"].sum()),
                }
            )

factor_markout = pd.concat(markout_rows, ignore_index=True) if markout_rows else pd.DataFrame()
factor_markout_summary = pd.DataFrame(markout_summary_rows)

ic_rows = []
for factor in SIGNAL_COMPONENTS:
    for horizon in MARKOUT_HORIZONS:
        return_col = f"future_return_{horizon}m"
        sample = factor_eval[["bar_time", "instrument", factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
        for bar_time, group in sample.groupby("bar_time"):
            if len(group) < MIN_IC_SYMBOLS or group[factor].nunique() < 2 or group[return_col].nunique() < 2:
                continue
            ic_rows.append(
                {
                    "bar_time": bar_time,
                    "factor": factor,
                    "horizon_min": horizon,
                    "n_symbols": int(len(group)),
                    "pearson_ic": float(group[factor].corr(group[return_col], method="pearson")),
                    "spearman_ic": float(group[factor].corr(group[return_col], method="spearman")),
                }
            )

factor_ic = pd.DataFrame(ic_rows)
if factor_ic.empty:
    factor_ic_summary = pd.DataFrame()
else:
    factor_ic_summary = factor_ic.groupby(["factor", "horizon_min"], as_index=False).agg(
        ic_obs=("pearson_ic", "size"),
        mean_pearson_ic=("pearson_ic", "mean"),
        std_pearson_ic=("pearson_ic", "std"),
        mean_spearman_ic=("spearman_ic", "mean"),
        std_spearman_ic=("spearman_ic", "std"),
        positive_pearson_ic_rate=("pearson_ic", lambda s: float((s > 0.0).mean())),
        positive_spearman_ic_rate=("spearman_ic", lambda s: float((s > 0.0).mean())),
        avg_symbols=("n_symbols", "mean"),
    )
    factor_ic_summary["pearson_ic_tstat"] = (
        factor_ic_summary["mean_pearson_ic"]
        / factor_ic_summary["std_pearson_ic"].replace(0.0, np.nan)
        * np.sqrt(factor_ic_summary["ic_obs"])
    )
    factor_ic_summary["spearman_ic_tstat"] = (
        factor_ic_summary["mean_spearman_ic"]
        / factor_ic_summary["std_spearman_ic"].replace(0.0, np.nan)
        * np.sqrt(factor_ic_summary["ic_obs"])
    )

pooled_rows = []
for factor in SIGNAL_COMPONENTS:
    for horizon in MARKOUT_HORIZONS:
        return_col = f"future_return_{horizon}m"
        sample = factor_eval[[factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sample) < 5 or sample[factor].nunique() < 2 or sample[return_col].nunique() < 2:
            continue
        pooled_rows.append(
            {
                "factor": factor,
                "horizon_min": horizon,
                "observations": int(len(sample)),
                "pooled_pearson_corr": float(sample[factor].corr(sample[return_col], method="pearson")),
                "pooled_spearman_corr": float(sample[factor].corr(sample[return_col], method="spearman")),
            }
        )
factor_pooled_ic = pd.DataFrame(pooled_rows)

print("Markout summary: high decile minus low decile should be positive for a bullish factor")
display(factor_markout_summary)
print("Cross-sectional IC summary by minute")
display(factor_ic_summary)
print("Pooled correlation check")
display(factor_pooled_ic)

if not factor_markout.empty:
    for horizon in MARKOUT_HORIZONS:
        plot_data = factor_markout.loc[factor_markout["horizon_min"] == horizon]
        if plot_data.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for factor in SIGNAL_COMPONENTS:
            one = plot_data.loc[plot_data["factor"] == factor].sort_values("factor_decile")
            if not one.empty:
                ax.plot(one["factor_decile"], one["mean_return_bps"], marker="o", label=factor)
        ax.axhline(0.0, color="black", lw=0.8, ls="--")
        ax.set_title(f"Signal component markout: {horizon}-minute future return")
        ax.set_xlabel("Factor decile")
        ax.set_ylabel("Mean future return, bps")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        plt.show()

# ## 13. Confusion Matrix for Signal Direction
#
# This section checks whether the raw signal has directional forecasting power before the fragility overlay is applied. Because the strategy is long-only, the prediction is defined as `raw_signal >= ENTRY_Z`, meaning the model predicts an up move large enough to justify a long entry. The realized label is `mid_return_next > 0`, which asks whether the next one-minute mid return is positive. The confusion matrix therefore evaluates the entry signal, not the fragility multiplier or the final PnL.


# %%
CONFUSION_SIGNALS = ["raw_signal", "raw_signal_ic_weighted", "raw_signal_ridge"]
confusion_results = []
confusion_matrices = {}

for signal_name in CONFUSION_SIGNALS:
    confusion_sample = feature_bars.dropna(subset=[signal_name, "mid_return_next"]).copy()
    confusion_sample = confusion_sample.loc[confusion_sample["spread_bps"].between(0.0, MAX_SPREAD_BPS)].copy()
    confusion_sample["predicted_up"] = confusion_sample[signal_name] >= ENTRY_Z
    confusion_sample["realized_up"] = confusion_sample["mid_return_next"] > 0.0

    matrix = pd.crosstab(
        confusion_sample["realized_up"],
        confusion_sample["predicted_up"],
        rownames=["realized_up"],
        colnames=["predicted_up"],
        dropna=False,
    ).reindex(index=[False, True], columns=[False, True], fill_value=0)
    confusion_matrices[signal_name] = matrix

    true_negative = int(matrix.loc[False, False])
    false_positive = int(matrix.loc[False, True])
    false_negative = int(matrix.loc[True, False])
    true_positive = int(matrix.loc[True, True])
    total = true_negative + false_positive + false_negative + true_positive

    accuracy = (true_positive + true_negative) / total if total else np.nan
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else np.nan
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else np.nan
    specificity = true_negative / (true_negative + false_positive) if (true_negative + false_positive) else np.nan
    balanced_accuracy = np.nanmean([recall, specificity])
    signal_frequency = (true_positive + false_positive) / total if total else np.nan
    base_up_rate = (true_positive + false_negative) / total if total else np.nan

    confusion_results.append(
        {
            "signal": signal_name,
            "observations": total,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "accuracy": accuracy,
            "precision_when_signal_fires": precision,
            "recall_of_up_moves": recall,
            "specificity": specificity,
            "balanced_accuracy": balanced_accuracy,
            "signal_frequency": signal_frequency,
            "base_up_rate": base_up_rate,
        }
    )

confusion_metrics = pd.DataFrame(confusion_results)

signal_threshold_rows = []
for signal_name in CONFUSION_SIGNALS:
    signal_sample = feature_bars.dropna(subset=[signal_name, "mid_return_next"]).copy()
    signal_sample = signal_sample.loc[signal_sample["spread_bps"].between(0.0, MAX_SPREAD_BPS)].copy()
    signal_sample["realized_up"] = signal_sample["mid_return_next"] > 0.0
    for threshold in [0.0, 0.5, 1.0, ENTRY_Z, 1.5, 2.0]:
        selected = signal_sample.loc[signal_sample[signal_name] >= threshold]
        signal_threshold_rows.append(
            {
                "signal": signal_name,
                "threshold": threshold,
                "signals": int(len(selected)),
                "signal_frequency": len(selected) / len(signal_sample) if len(signal_sample) else np.nan,
                "next_minute_up_rate": selected["realized_up"].mean() if len(selected) else np.nan,
                "avg_next_return_bps": 1e4 * selected["mid_return_next"].mean() if len(selected) else np.nan,
            }
        )
signal_threshold_table = pd.DataFrame(signal_threshold_rows)

for signal_name, matrix in confusion_matrices.items():
    print(f"Confusion matrix for {signal_name}: rows are realized direction, columns are signal prediction")
    display(matrix)

display(confusion_metrics)
display(signal_threshold_table)

# ## 14. Fragility Validation Tests
#
# This section tests whether `fragility_state` behaves like a risk-state variable. Unlike the directional signal, fragility is not expected to predict the sign of the next return; it should identify periods with wider spreads, thinner depth, larger future absolute returns, and larger downside moves. The tests below sort observations into fragility deciles, compute future risk markouts over several horizons, and calculate cross-sectional risk IC against future absolute returns.


# %%
FRAGILITY_TEST_HORIZONS = [1, 5, 10]
MIN_FRAGILITY_IC_SYMBOLS = 5

fragility_eval = feature_bars.sort_values(["instrument", "date", "bar_time"], kind="stable").copy()
for horizon in FRAGILITY_TEST_HORIZONS:
    future_return = fragility_eval.groupby("instrument")["mid"].shift(-horizon) / fragility_eval["mid"] - 1.0
    fragility_eval[f"future_return_{horizon}m"] = future_return
    fragility_eval[f"future_abs_return_bps_{horizon}m"] = 1e4 * future_return.abs()
    fragility_eval[f"future_downside_bps_{horizon}m"] = 1e4 * (-future_return).clip(lower=0.0)

fragility_decile_rows = []
fragility_summary_rows = []
for horizon in FRAGILITY_TEST_HORIZONS:
    abs_col = f"future_abs_return_bps_{horizon}m"
    downside_col = f"future_downside_bps_{horizon}m"
    sample = fragility_eval[["fragility_state", "spread_bps", "total_depth_5", abs_col, downside_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if sample.empty or sample["fragility_state"].nunique() < 3:
        continue
    sample["fragility_decile"] = pd.qcut(sample["fragility_state"], q=10, labels=False, duplicates="drop") + 1
    grouped = sample.groupby("fragility_decile", as_index=False).agg(
        observations=("fragility_state", "size"),
        mean_fragility=("fragility_state", "mean"),
        mean_spread_bps=("spread_bps", "mean"),
        mean_depth_5=("total_depth_5", "mean"),
        mean_future_abs_return_bps=(abs_col, "mean"),
        median_future_abs_return_bps=(abs_col, "median"),
        mean_future_downside_bps=(downside_col, "mean"),
        tail_abs_return_p95_bps=(abs_col, lambda s: float(np.quantile(s, 0.95))),
    )
    grouped["horizon_min"] = horizon
    fragility_decile_rows.append(grouped)
    if len(grouped) >= 2:
        ordered = grouped.sort_values("fragility_decile")
        low = ordered.iloc[0]
        high = ordered.iloc[-1]
        fragility_summary_rows.append(
            {
                "horizon_min": horizon,
                "low_decile_abs_return_bps": float(low["mean_future_abs_return_bps"]),
                "high_decile_abs_return_bps": float(high["mean_future_abs_return_bps"]),
                "high_minus_low_abs_return_bps": float(high["mean_future_abs_return_bps"] - low["mean_future_abs_return_bps"]),
                "low_decile_downside_bps": float(low["mean_future_downside_bps"]),
                "high_decile_downside_bps": float(high["mean_future_downside_bps"]),
                "high_minus_low_downside_bps": float(high["mean_future_downside_bps"] - low["mean_future_downside_bps"]),
                "abs_return_decile_spearman": float(ordered["fragility_decile"].corr(ordered["mean_future_abs_return_bps"], method="spearman")),
                "downside_decile_spearman": float(ordered["fragility_decile"].corr(ordered["mean_future_downside_bps"], method="spearman")),
                "observations": int(ordered["observations"].sum()),
            }
        )

fragility_validation_deciles = pd.concat(fragility_decile_rows, ignore_index=True) if fragility_decile_rows else pd.DataFrame()
fragility_validation_summary = pd.DataFrame(fragility_summary_rows)

fragility_ic_rows = []
for horizon in FRAGILITY_TEST_HORIZONS:
    abs_col = f"future_abs_return_bps_{horizon}m"
    sample = fragility_eval[["bar_time", "instrument", "fragility_state", abs_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    for bar_time, group in sample.groupby("bar_time"):
        if len(group) < MIN_FRAGILITY_IC_SYMBOLS or group["fragility_state"].nunique() < 2 or group[abs_col].nunique() < 2:
            continue
        fragility_ic_rows.append(
            {
                "bar_time": bar_time,
                "horizon_min": horizon,
                "n_symbols": int(len(group)),
                "pearson_risk_ic": float(group["fragility_state"].corr(group[abs_col], method="pearson")),
                "spearman_risk_ic": float(group["fragility_state"].corr(group[abs_col], method="spearman")),
            }
        )

fragility_risk_ic = pd.DataFrame(fragility_ic_rows)
if fragility_risk_ic.empty:
    fragility_risk_ic_summary = pd.DataFrame()
else:
    fragility_risk_ic_summary = fragility_risk_ic.groupby("horizon_min", as_index=False).agg(
        ic_obs=("pearson_risk_ic", "size"),
        mean_pearson_risk_ic=("pearson_risk_ic", "mean"),
        std_pearson_risk_ic=("pearson_risk_ic", "std"),
        mean_spearman_risk_ic=("spearman_risk_ic", "mean"),
        std_spearman_risk_ic=("spearman_risk_ic", "std"),
        positive_pearson_risk_ic_rate=("pearson_risk_ic", lambda s: float((s > 0.0).mean())),
        positive_spearman_risk_ic_rate=("spearman_risk_ic", lambda s: float((s > 0.0).mean())),
        avg_symbols=("n_symbols", "mean"),
    )
    fragility_risk_ic_summary["pearson_risk_ic_tstat"] = (
        fragility_risk_ic_summary["mean_pearson_risk_ic"]
        / fragility_risk_ic_summary["std_pearson_risk_ic"].replace(0.0, np.nan)
        * np.sqrt(fragility_risk_ic_summary["ic_obs"])
    )
    fragility_risk_ic_summary["spearman_risk_ic_tstat"] = (
        fragility_risk_ic_summary["mean_spearman_risk_ic"]
        / fragility_risk_ic_summary["std_spearman_risk_ic"].replace(0.0, np.nan)
        * np.sqrt(fragility_risk_ic_summary["ic_obs"])
    )

print("Fragility decile validation: high-minus-low should be positive for risk variables")
display(fragility_validation_summary)
print("Fragility risk IC summary against future absolute returns")
display(fragility_risk_ic_summary)
display(fragility_validation_deciles.head(20))

if not fragility_validation_deciles.empty:
    fig, axes = plt.subplots(1, len(FRAGILITY_TEST_HORIZONS), figsize=(5 * len(FRAGILITY_TEST_HORIZONS), 4.2), sharey=True)
    if len(FRAGILITY_TEST_HORIZONS) == 1:
        axes = [axes]
    for ax, horizon in zip(axes, FRAGILITY_TEST_HORIZONS):
        one = fragility_validation_deciles.loc[fragility_validation_deciles["horizon_min"] == horizon].sort_values("fragility_decile")
        ax.plot(one["fragility_decile"], one["mean_future_abs_return_bps"], marker="o", label="abs return")
        ax.plot(one["fragility_decile"], one["mean_future_downside_bps"], marker="o", label="downside")
        ax.set_title(f"{horizon}-minute risk markout")
        ax.set_xlabel("Fragility decile")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Future risk, bps")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    plt.show()

# ## 15. Create Long-Only, Long-Short, and Buy-and-Hold Positions
#
# This section turns the signal components into tradable positions with rebalancing and cost-aware entry filtering. `B` uses the expected-return model without `fragility_state`, `A` uses the full model with `fragility_state` but no exposure multiplier, and `A_FM` additionally applies the fragility inventory multiplier. The same split is mirrored in `B_LS`, `A_LS`, and `A_LS_FM` for the research long-short comparison, while `BH` remains an equal-weight buy-and-hold benchmark with exposure set to `MAX_LONG_POSITION`.


# %%
TRADE_SIGNAL_COLUMN = "raw_signal_ic_weighted"
trade_signal = feature_bars[TRADE_SIGNAL_COLUMN]

feature_bars = feature_bars.sort_values(["instrument", "date", "bar_time"], kind="stable").copy()
feature_bars["bar_index_in_instrument"] = feature_bars.groupby("instrument").cumcount()
feature_bars["is_rebalance_bar"] = feature_bars["bar_index_in_instrument"].mod(REBALANCE_EVERY_N_BARS).eq(0)

# Calibrate the selected signal into expected future return bps on the training window.
calibration_horizon = int(SIGNAL_CALIBRATION_HORIZON_BARS)
feature_bars["calibration_future_return_bps"] = 1e4 * (
    feature_bars.groupby("instrument")["mid"].shift(-calibration_horizon) / feature_bars["mid"] - 1.0
)

calibration_fraction = globals().get("WEIGHT_TRAIN_FRACTION", 0.70)
calibration_times = np.array(sorted(feature_bars["bar_time"].dropna().unique()))
calibration_cutoff_idx = max(1, int(len(calibration_times) * calibration_fraction))
calibration_train_end = calibration_times[min(calibration_cutoff_idx, len(calibration_times) - 1)] if len(calibration_times) else pd.NaT
calibration_sample = feature_bars.loc[
    feature_bars["bar_time"].le(calibration_train_end),
    [TRADE_SIGNAL_COLUMN, "calibration_future_return_bps"],
].replace([np.inf, -np.inf], np.nan).dropna().copy()

if len(calibration_sample) >= 10 and calibration_sample[TRADE_SIGNAL_COLUMN].nunique() > 1:
    x = calibration_sample[TRADE_SIGNAL_COLUMN].to_numpy(dtype="float64")
    y = calibration_sample["calibration_future_return_bps"].to_numpy(dtype="float64")
    signal_slope_bps = float(np.cov(x, y, ddof=0)[0, 1] / max(np.var(x), 1e-12))
    signal_intercept_bps = float(y.mean() - signal_slope_bps * x.mean())
else:
    signal_slope_bps = 0.0
    signal_intercept_bps = 0.0

feature_bars["expected_return_bps"] = signal_intercept_bps + signal_slope_bps * feature_bars[TRADE_SIGNAL_COLUMN]


# Multivariate NumPy Ridge expected-return models.
EXPECTED_RETURN_FEATURES = list(globals().get("EXPECTED_RETURN_FEATURES", [
    "flow_z",
    "depth_imbalance_z",
    "order_count_imbalance_z",
    "microprice_z",
    "spread_bps",
    "inverse_depth_5",
    "realized_vol",
    "fragility_state",
]))


EXPECTED_RETURN_FEATURES_BASELINE = [feature for feature in EXPECTED_RETURN_FEATURES if feature != "fragility_state"]


def make_expected_return_design(frame: pd.DataFrame, include_interactions: bool, feature_list: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    if feature_list is None:
        feature_list = EXPECTED_RETURN_FEATURES
    design = frame[feature_list].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    if include_interactions:
        for column in ["flow_z", "depth_imbalance_z", "order_count_imbalance_z", "microprice_z", "spread_bps", "fragility_state"]:
            if column in design.columns:
                design[f"{column}_sq"] = design[column] ** 2
        interaction_pairs = [
            ("flow_z", "depth_imbalance_z"),
            ("flow_z", "microprice_z"),
            ("depth_imbalance_z", "order_count_imbalance_z"),
            ("microprice_z", "spread_bps"),
            ("microprice_z", "fragility_state"),
            ("spread_bps", "fragility_state"),
            ("inverse_depth_5", "fragility_state"),
            ("realized_vol", "spread_bps"),
        ]
        for left, right in interaction_pairs:
            if left in design.columns and right in design.columns:
                design[f"{left}_x_{right}"] = design[left] * design[right]
    return design, design.columns.tolist()


def fit_numpy_ridge(X: np.ndarray, y: np.ndarray, alpha: float, sample_weight: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    x_std = np.where(x_std == 0.0, 1.0, x_std)
    y_mean = float(y.mean())
    X_z = (X - x_mean) / x_std
    y_centered = y - y_mean
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype="float64")
        w = np.where(np.isfinite(w), w, 1.0)
        w = np.clip(w, 0.05, 20.0)
        w = w / max(w.mean(), 1e-12)
        X_w = X_z * np.sqrt(w)[:, None]
        y_w = y_centered * np.sqrt(w)
    else:
        X_w = X_z
        y_w = y_centered
    beta = np.linalg.solve(X_w.T @ X_w + alpha * np.eye(X_w.shape[1]), X_w.T @ y_w)
    return y_mean, beta, x_mean, x_std


def predict_numpy_ridge(frame: pd.DataFrame, feature_names: list[str], y_mean: float, beta: np.ndarray, x_mean: np.ndarray, x_std: np.ndarray, include_interactions: bool, feature_list: list[str] | None = None) -> np.ndarray:
    design, _ = make_expected_return_design(frame, include_interactions=include_interactions, feature_list=feature_list)
    X = design.reindex(columns=feature_names, fill_value=0.0).to_numpy(dtype="float64")
    return y_mean + ((X - x_mean) / x_std @ beta)


ml_base_design_all, ml_base_feature_names = make_expected_return_design(feature_bars, include_interactions=False)
ml_interaction_design_all, ml_interaction_feature_names = make_expected_return_design(feature_bars, include_interactions=True)
ml_train_mask = feature_bars["bar_time"].le(calibration_train_end)
ml_y_all = feature_bars["calibration_future_return_bps"].replace([np.inf, -np.inf], np.nan)
ml_base_train = ml_base_design_all.loc[ml_train_mask].copy()
ml_interaction_train = ml_interaction_design_all.loc[ml_train_mask].copy()
ml_y_train = ml_y_all.loc[ml_train_mask]
valid_base = ml_y_train.notna() & ml_base_train.notna().all(axis=1)
valid_interaction = ml_y_train.notna() & ml_interaction_train.notna().all(axis=1)

if valid_base.sum() >= len(ml_base_feature_names) + 5:
    base_y_mean, base_beta, base_x_mean, base_x_std = fit_numpy_ridge(
        ml_base_train.loc[valid_base].to_numpy(dtype="float64"),
        ml_y_train.loc[valid_base].to_numpy(dtype="float64"),
        EXPECTED_RETURN_RIDGE_ALPHA,
    )
else:
    base_y_mean = 0.0
    base_beta = np.zeros(len(ml_base_feature_names), dtype="float64")
    base_x_mean = np.zeros(len(ml_base_feature_names), dtype="float64")
    base_x_std = np.ones(len(ml_base_feature_names), dtype="float64")

if valid_interaction.sum() >= len(ml_interaction_feature_names) + 5:
    interaction_y_mean, interaction_beta, interaction_x_mean, interaction_x_std = fit_numpy_ridge(
        ml_interaction_train.loc[valid_interaction].to_numpy(dtype="float64"),
        ml_y_train.loc[valid_interaction].to_numpy(dtype="float64"),
        EXPECTED_RETURN_RIDGE_ALPHA,
    )
    train_cost_bps = 2.0 * (
        LINEAR_COST_BPS
        + 0.5 * feature_bars.loc[ml_train_mask & valid_interaction, "spread_bps"].clip(lower=0.0)
        + EXTRA_SLIPPAGE_BPS
    )
    ridge_sample_weight = 1.0 / (1.0 + train_cost_bps.to_numpy(dtype="float64") / 10.0)
    weighted_y_mean, weighted_beta, weighted_x_mean, weighted_x_std = fit_numpy_ridge(
        ml_interaction_train.loc[valid_interaction].to_numpy(dtype="float64"),
        ml_y_train.loc[valid_interaction].to_numpy(dtype="float64"),
        EXPECTED_RETURN_RIDGE_ALPHA,
        sample_weight=ridge_sample_weight,
    )
else:
    interaction_y_mean = 0.0
    weighted_y_mean = 0.0
    interaction_beta = np.zeros(len(ml_interaction_feature_names), dtype="float64")
    weighted_beta = np.zeros(len(ml_interaction_feature_names), dtype="float64")
    interaction_x_mean = weighted_x_mean = np.zeros(len(ml_interaction_feature_names), dtype="float64")
    interaction_x_std = weighted_x_std = np.ones(len(ml_interaction_feature_names), dtype="float64")

feature_bars["expected_return_bps_ridge"] = predict_numpy_ridge(
    feature_bars, ml_base_feature_names, base_y_mean, base_beta, base_x_mean, base_x_std, include_interactions=False
)
feature_bars["expected_return_bps_ridge_interactions"] = predict_numpy_ridge(
    feature_bars, ml_interaction_feature_names, interaction_y_mean, interaction_beta, interaction_x_mean, interaction_x_std, include_interactions=True
)
feature_bars["expected_return_bps_weighted_ridge_interactions"] = predict_numpy_ridge(
    feature_bars, ml_interaction_feature_names, weighted_y_mean, weighted_beta, weighted_x_mean, weighted_x_std, include_interactions=True
)

# Baseline B models deliberately exclude fragility_state and all fragility interactions.
ml_base_no_frag_design_all, ml_base_no_frag_feature_names = make_expected_return_design(
    feature_bars, include_interactions=False, feature_list=EXPECTED_RETURN_FEATURES_BASELINE
)
ml_interaction_no_frag_design_all, ml_interaction_no_frag_feature_names = make_expected_return_design(
    feature_bars, include_interactions=True, feature_list=EXPECTED_RETURN_FEATURES_BASELINE
)
ml_base_no_frag_train = ml_base_no_frag_design_all.loc[ml_train_mask].copy()
ml_interaction_no_frag_train = ml_interaction_no_frag_design_all.loc[ml_train_mask].copy()
valid_base_no_frag = ml_y_train.notna() & ml_base_no_frag_train.notna().all(axis=1)
valid_interaction_no_frag = ml_y_train.notna() & ml_interaction_no_frag_train.notna().all(axis=1)

if valid_base_no_frag.sum() >= len(ml_base_no_frag_feature_names) + 5:
    base_no_frag_y_mean, base_no_frag_beta, base_no_frag_x_mean, base_no_frag_x_std = fit_numpy_ridge(
        ml_base_no_frag_train.loc[valid_base_no_frag].to_numpy(dtype="float64"),
        ml_y_train.loc[valid_base_no_frag].to_numpy(dtype="float64"),
        EXPECTED_RETURN_RIDGE_ALPHA,
    )
else:
    base_no_frag_y_mean = 0.0
    base_no_frag_beta = np.zeros(len(ml_base_no_frag_feature_names), dtype="float64")
    base_no_frag_x_mean = np.zeros(len(ml_base_no_frag_feature_names), dtype="float64")
    base_no_frag_x_std = np.ones(len(ml_base_no_frag_feature_names), dtype="float64")

if valid_interaction_no_frag.sum() >= len(ml_interaction_no_frag_feature_names) + 5:
    interaction_no_frag_y_mean, interaction_no_frag_beta, interaction_no_frag_x_mean, interaction_no_frag_x_std = fit_numpy_ridge(
        ml_interaction_no_frag_train.loc[valid_interaction_no_frag].to_numpy(dtype="float64"),
        ml_y_train.loc[valid_interaction_no_frag].to_numpy(dtype="float64"),
        EXPECTED_RETURN_RIDGE_ALPHA,
    )
    train_cost_no_frag_bps = 2.0 * (
        LINEAR_COST_BPS
        + 0.5 * feature_bars.loc[ml_train_mask & valid_interaction_no_frag, "spread_bps"].clip(lower=0.0)
        + EXTRA_SLIPPAGE_BPS
    )
    ridge_no_frag_sample_weight = 1.0 / (1.0 + train_cost_no_frag_bps.to_numpy(dtype="float64") / 10.0)
    weighted_no_frag_y_mean, weighted_no_frag_beta, weighted_no_frag_x_mean, weighted_no_frag_x_std = fit_numpy_ridge(
        ml_interaction_no_frag_train.loc[valid_interaction_no_frag].to_numpy(dtype="float64"),
        ml_y_train.loc[valid_interaction_no_frag].to_numpy(dtype="float64"),
        EXPECTED_RETURN_RIDGE_ALPHA,
        sample_weight=ridge_no_frag_sample_weight,
    )
else:
    interaction_no_frag_y_mean = 0.0
    weighted_no_frag_y_mean = 0.0
    interaction_no_frag_beta = np.zeros(len(ml_interaction_no_frag_feature_names), dtype="float64")
    weighted_no_frag_beta = np.zeros(len(ml_interaction_no_frag_feature_names), dtype="float64")
    interaction_no_frag_x_mean = weighted_no_frag_x_mean = np.zeros(len(ml_interaction_no_frag_feature_names), dtype="float64")
    interaction_no_frag_x_std = weighted_no_frag_x_std = np.ones(len(ml_interaction_no_frag_feature_names), dtype="float64")

feature_bars["expected_return_bps_ridge_no_fragility"] = predict_numpy_ridge(
    feature_bars, ml_base_no_frag_feature_names, base_no_frag_y_mean, base_no_frag_beta, base_no_frag_x_mean, base_no_frag_x_std, include_interactions=False, feature_list=EXPECTED_RETURN_FEATURES_BASELINE
)
feature_bars["expected_return_bps_ridge_interactions_no_fragility"] = predict_numpy_ridge(
    feature_bars, ml_interaction_no_frag_feature_names, interaction_no_frag_y_mean, interaction_no_frag_beta, interaction_no_frag_x_mean, interaction_no_frag_x_std, include_interactions=True, feature_list=EXPECTED_RETURN_FEATURES_BASELINE
)
feature_bars["expected_return_bps_weighted_ridge_interactions_no_fragility"] = predict_numpy_ridge(
    feature_bars, ml_interaction_no_frag_feature_names, weighted_no_frag_y_mean, weighted_no_frag_beta, weighted_no_frag_x_mean, weighted_no_frag_x_std, include_interactions=True, feature_list=EXPECTED_RETURN_FEATURES_BASELINE
)
feature_bars["expected_return_bps_ml"] = feature_bars["expected_return_bps_ridge"]
feature_bars["expected_return_bps_linear_signal"] = feature_bars["expected_return_bps"]

expected_return_model_column_map = {
    "linear_signal": "expected_return_bps_linear_signal",
    "ridge_components": "expected_return_bps_ridge",
    "ridge_interactions": "expected_return_bps_ridge_interactions",
    "weighted_ridge_interactions": "expected_return_bps_weighted_ridge_interactions",
}
selected_expected_return_column = expected_return_model_column_map.get(EXPECTED_RETURN_MODEL, "expected_return_bps_weighted_ridge_interactions")
expected_return_baseline_column_map = {
    "linear_signal": "expected_return_bps_linear_signal",
    "ridge_components": "expected_return_bps_ridge_no_fragility",
    "ridge_interactions": "expected_return_bps_ridge_interactions_no_fragility",
    "weighted_ridge_interactions": "expected_return_bps_weighted_ridge_interactions_no_fragility",
}
selected_expected_return_baseline_column = expected_return_baseline_column_map.get(EXPECTED_RETURN_MODEL, "expected_return_bps_weighted_ridge_interactions_no_fragility")
feature_bars["expected_return_bps_A_model"] = feature_bars[selected_expected_return_column] if USE_ML_EXPECTED_RETURN else feature_bars["expected_return_bps_linear_signal"]
feature_bars["expected_return_bps_B_model"] = feature_bars[selected_expected_return_baseline_column] if USE_ML_EXPECTED_RETURN else feature_bars["expected_return_bps_linear_signal"]
feature_bars["expected_return_bps"] = feature_bars["expected_return_bps_A_model"]

expected_return_model_rows = [
    {"model": "linear_signal", "feature": "intercept", "coefficient_bps": signal_intercept_bps, "selected": selected_expected_return_column == "expected_return_bps_linear_signal"},
    {"model": "linear_signal", "feature": TRADE_SIGNAL_COLUMN, "coefficient_bps": signal_slope_bps, "selected": selected_expected_return_column == "expected_return_bps_linear_signal"},
    {"model": "ridge_components", "feature": "intercept", "coefficient_bps": base_y_mean, "selected": selected_expected_return_column == "expected_return_bps_ridge"},
    {"model": "ridge_interactions", "feature": "intercept", "coefficient_bps": interaction_y_mean, "selected": selected_expected_return_column == "expected_return_bps_ridge_interactions"},
    {"model": "weighted_ridge_interactions", "feature": "intercept", "coefficient_bps": weighted_y_mean, "selected": selected_expected_return_column == "expected_return_bps_weighted_ridge_interactions"},
]
expected_return_model_rows += [
    {"model": "ridge_components", "feature": feature, "coefficient_bps": float(beta), "selected": selected_expected_return_column == "expected_return_bps_ridge"}
    for feature, beta in zip(ml_base_feature_names, base_beta)
]
expected_return_model_rows += [
    {"model": "ridge_interactions", "feature": feature, "coefficient_bps": float(beta), "selected": selected_expected_return_column == "expected_return_bps_ridge_interactions"}
    for feature, beta in zip(ml_interaction_feature_names, interaction_beta)
]
expected_return_model_rows += [
    {"model": "weighted_ridge_interactions", "feature": feature, "coefficient_bps": float(beta), "selected": selected_expected_return_column == "expected_return_bps_weighted_ridge_interactions"}
    for feature, beta in zip(ml_interaction_feature_names, weighted_beta)
]

expected_return_model_rows += [
    {"model": "ridge_components_no_fragility", "feature": feature, "coefficient_bps": float(beta), "selected": selected_expected_return_baseline_column == "expected_return_bps_ridge_no_fragility"}
    for feature, beta in zip(ml_base_no_frag_feature_names, base_no_frag_beta)
]
expected_return_model_rows += [
    {"model": "ridge_interactions_no_fragility", "feature": feature, "coefficient_bps": float(beta), "selected": selected_expected_return_baseline_column == "expected_return_bps_ridge_interactions_no_fragility"}
    for feature, beta in zip(ml_interaction_no_frag_feature_names, interaction_no_frag_beta)
]
expected_return_model_rows += [
    {"model": "weighted_ridge_interactions_no_fragility", "feature": feature, "coefficient_bps": float(beta), "selected": selected_expected_return_baseline_column == "expected_return_bps_weighted_ridge_interactions_no_fragility"}
    for feature, beta in zip(ml_interaction_no_frag_feature_names, weighted_no_frag_beta)
]
expected_return_model_table = pd.DataFrame(expected_return_model_rows)

feature_bars["one_way_cost_bps"] = LINEAR_COST_BPS + 0.5 * feature_bars["spread_bps"].clip(lower=0.0) + EXTRA_SLIPPAGE_BPS
feature_bars["round_trip_cost_bps"] = 2.0 * feature_bars["one_way_cost_bps"]
feature_bars["entry_cost_threshold_bps"] = ENTRY_COST_MULTIPLIER * feature_bars["round_trip_cost_bps"]

if COST_AWARE_ENTRY:
    long_entry_allowed_A = feature_bars["expected_return_bps_A_model"] > feature_bars["entry_cost_threshold_bps"]
    short_entry_allowed_A = feature_bars["expected_return_bps_A_model"] < -feature_bars["entry_cost_threshold_bps"]
    long_entry_allowed_B = feature_bars["expected_return_bps_B_model"] > feature_bars["entry_cost_threshold_bps"]
    short_entry_allowed_B = feature_bars["expected_return_bps_B_model"] < -feature_bars["entry_cost_threshold_bps"]
else:
    long_entry_allowed_A = trade_signal >= ENTRY_Z
    short_entry_allowed_A = trade_signal <= -ENTRY_Z
    long_entry_allowed_B = long_entry_allowed_A
    short_entry_allowed_B = short_entry_allowed_A

long_entry_allowed = long_entry_allowed_A
short_entry_allowed = short_entry_allowed_A

# Long-only A-share realistic versions.
if COST_AWARE_ENTRY:
    long_strength_A = np.tanh(
        np.maximum(feature_bars["expected_return_bps_A_model"], 0.0)
        / feature_bars["entry_cost_threshold_bps"].replace(0.0, np.nan)
    ).fillna(0.0)
    short_strength_A = -np.tanh(
        np.maximum(-feature_bars["expected_return_bps_A_model"], 0.0)
        / feature_bars["entry_cost_threshold_bps"].replace(0.0, np.nan)
    ).fillna(0.0)
    long_strength_B = np.tanh(
        np.maximum(feature_bars["expected_return_bps_B_model"], 0.0)
        / feature_bars["entry_cost_threshold_bps"].replace(0.0, np.nan)
    ).fillna(0.0)
    short_strength_B = -np.tanh(
        np.maximum(-feature_bars["expected_return_bps_B_model"], 0.0)
        / feature_bars["entry_cost_threshold_bps"].replace(0.0, np.nan)
    ).fillna(0.0)
else:
    long_strength_A = long_strength_B = np.tanh(np.maximum(trade_signal, 0.0) / 2.0)
    short_strength_A = short_strength_B = -np.tanh(np.maximum(-trade_signal, 0.0) / 2.0)

target_b_raw = np.where(long_entry_allowed_B, long_strength_B, 0.0)
target_a_raw = np.where(long_entry_allowed_A, long_strength_A, 0.0)
feature_bars["target_position_B_raw"] = pd.Series(target_b_raw, index=feature_bars.index).clip(0.0, MAX_LONG_POSITION)
feature_bars["target_position_A_raw"] = pd.Series(target_a_raw, index=feature_bars.index).clip(0.0, MAX_LONG_POSITION)
feature_bars["target_position_A_FM_raw"] = feature_bars["target_position_A_raw"] * feature_bars["inventory_multiplier_A"]

# Research long-short versions. These are not A-share realistic for cash equities,
# but are useful for testing whether the signal's negative tail is also tradable.
target_ls_raw_B = np.where(long_entry_allowed_B, long_strength_B, np.where(short_entry_allowed_B, short_strength_B, 0.0))
target_ls_raw_A = np.where(long_entry_allowed_A, long_strength_A, np.where(short_entry_allowed_A, short_strength_A, 0.0))
feature_bars["target_position_B_LS_raw"] = pd.Series(target_ls_raw_B, index=feature_bars.index).clip(-MAX_LONG_POSITION, MAX_LONG_POSITION)
feature_bars["target_position_A_LS_raw"] = pd.Series(target_ls_raw_A, index=feature_bars.index).clip(-MAX_LONG_POSITION, MAX_LONG_POSITION)
feature_bars["target_position_A_LS_FM_raw"] = feature_bars["target_position_A_LS_raw"] * feature_bars["inventory_multiplier_A"]


def apply_rebalance_schedule(target: pd.Series, rebalance_mask: pd.Series) -> pd.Series:
    scheduled = target.where(rebalance_mask).ffill().fillna(0.0)
    return apply_hysteresis(scheduled)


feature_bars["target_position_BH"] = MAX_LONG_POSITION
feature_bars["position_BH"] = MAX_LONG_POSITION

for label in ["B", "A", "A_FM", "B_LS", "A_LS", "A_LS_FM"]:
    raw_col = f"target_position_{label}_raw"
    target_col = f"target_position_{label}"
    position_col = f"position_{label}"
    feature_bars[target_col] = feature_bars.groupby("instrument", group_keys=False).apply(
        lambda group: group[raw_col].where(group["is_rebalance_bar"]).ffill().fillna(0.0)
    )
    feature_bars[position_col] = feature_bars.groupby("instrument", group_keys=False).apply(
        lambda group: apply_hysteresis(group[target_col])
    )

cost_aware_diagnostics = pd.DataFrame([
    {
        "trade_signal_column": TRADE_SIGNAL_COLUMN,
        "calibration_horizon_bars": calibration_horizon,
        "calibration_train_end": str(calibration_train_end),
        "signal_intercept_bps": signal_intercept_bps,
        "signal_slope_bps": signal_slope_bps,
        "cost_aware_entry": COST_AWARE_ENTRY,
        "entry_cost_multiplier": ENTRY_COST_MULTIPLIER,
        "use_ml_expected_return": USE_ML_EXPECTED_RETURN,
        "expected_return_model": EXPECTED_RETURN_MODEL,
        "selected_expected_return_column": selected_expected_return_column,
        "selected_expected_return_baseline_column": selected_expected_return_baseline_column,
        "expected_return_ridge_alpha": EXPECTED_RETURN_RIDGE_ALPHA,
        "long_allowed_rate": float(long_entry_allowed.mean()),
        "short_allowed_rate": float(short_entry_allowed.mean()),
        "avg_round_trip_cost_bps": float(feature_bars["round_trip_cost_bps"].replace([np.inf, -np.inf], np.nan).mean()),
        "avg_entry_threshold_bps": float(feature_bars["entry_cost_threshold_bps"].replace([np.inf, -np.inf], np.nan).mean()),
    }
])

display(cost_aware_diagnostics)
display(expected_return_model_table)
position_cols = [
    TRADE_SIGNAL_COLUMN,
    "expected_return_bps",
    "expected_return_bps_A_model",
    "expected_return_bps_B_model",
    "expected_return_bps_ml",
    "expected_return_bps_linear_signal",
    "entry_cost_threshold_bps",
    "is_rebalance_bar",
    "fragility_state",
    "inventory_multiplier_A",
    "position_B",
    "position_A",
    "position_A_FM",
    "position_B_LS",
    "position_A_LS",
    "position_A_LS_FM",
    "position_BH",
]
display(feature_bars[["date", "instrument", "bar_time", *position_cols]].head(15))
feature_bars[["position_A", "position_A_FM", "position_B", "position_A_LS", "position_A_LS_FM", "position_B_LS", "position_BH"]].describe()

# ## 16. Compute Minute-Level PnL and Trading Costs
#
# This section computes strategy returns using the next-minute mid return and subtracts simplified trading costs. Costs scale with turnover and include a fixed linear cost, half the quoted spread, and an additional slippage buffer. The delta columns separate three effects: fragility as a model input versus `B`, fragility input plus multiplier versus `B`, and the multiplier's incremental effect versus plain `A`.


# %%
STRATEGY_LABELS = ["A", "A_FM", "B", "A_LS", "A_LS_FM", "B_LS", "BH"]
strategy_base_cols = [
    "date",
    "instrument",
    "bar_time",
    "mid_return_next",
    "spread_bps",
    "fragility_state",
    "inventory_multiplier_A",
    "total_depth_5",
]
strategy_position_cols = [f"position_{label}" for label in STRATEGY_LABELS]
strategy_required_cols = strategy_base_cols + strategy_position_cols
missing_strategy_cols = [col for col in strategy_required_cols if col not in feature_bars.columns]
if missing_strategy_cols:
    raise KeyError(f"feature_bars is missing strategy columns: {missing_strategy_cols}")

strategy_mask = (
    feature_bars["mid_return_next"].notna()
    & feature_bars["spread_bps"].notna()
    & feature_bars["spread_bps"].between(0.0, MAX_SPREAD_BPS)
)
strategy_bars = feature_bars.loc[strategy_mask, strategy_required_cols].reset_index(drop=True)

for label in STRATEGY_LABELS:
    pos = strategy_bars[f"position_{label}"]
    turnover = pos.groupby(strategy_bars["instrument"]).diff().abs().fillna(pos.abs())
    strategy_bars[f"turnover_{label}"] = turnover
    strategy_bars[f"gross_return_{label}"] = pos * strategy_bars["mid_return_next"]
    strategy_bars[f"cost_{label}"] = turnover * (LINEAR_COST_BPS + 0.5 * strategy_bars["spread_bps"] + EXTRA_SLIPPAGE_BPS) / 1e4
    strategy_bars[f"net_return_{label}"] = strategy_bars[f"gross_return_{label}"] - strategy_bars[f"cost_{label}"]

strategy_bars["delta_net_return"] = strategy_bars["net_return_A"] - strategy_bars["net_return_B"]
strategy_bars["delta_net_return_FM"] = strategy_bars["net_return_A_FM"] - strategy_bars["net_return_B"]
strategy_bars["delta_net_return_multiplier"] = strategy_bars["net_return_A_FM"] - strategy_bars["net_return_A"]
strategy_bars["delta_net_return_LS"] = strategy_bars["net_return_A_LS"] - strategy_bars["net_return_B_LS"]
strategy_bars["delta_net_return_LS_FM"] = strategy_bars["net_return_A_LS_FM"] - strategy_bars["net_return_B_LS"]
strategy_bars["delta_net_return_LS_multiplier"] = strategy_bars["net_return_A_LS_FM"] - strategy_bars["net_return_A_LS"]

strategy_side_summary = pd.DataFrame(
    [
        {
            "strategy": label,
            "long_bar_rate": float(strategy_bars[f"position_{label}"].gt(0.0).mean()),
            "short_bar_rate": float(strategy_bars[f"position_{label}"].lt(0.0).mean()),
            "flat_bar_rate": float(strategy_bars[f"position_{label}"].eq(0.0).mean()),
            "avg_position": float(strategy_bars[f"position_{label}"].mean()),
            "avg_abs_position": float(strategy_bars[f"position_{label}"].abs().mean()),
            "gross_return_long_bars": float(strategy_bars.loc[strategy_bars[f"position_{label}"].gt(0.0), f"gross_return_{label}"].sum()),
            "gross_return_short_bars": float(strategy_bars.loc[strategy_bars[f"position_{label}"].lt(0.0), f"gross_return_{label}"].sum()),
            "net_return_long_bars": float(strategy_bars.loc[strategy_bars[f"position_{label}"].gt(0.0), f"net_return_{label}"].sum()),
            "net_return_short_bars": float(strategy_bars.loc[strategy_bars[f"position_{label}"].lt(0.0), f"net_return_{label}"].sum()),
            "total_turnover": float(strategy_bars[f"turnover_{label}"].sum()),
        }
        for label in STRATEGY_LABELS
    ]
)

position_cols = [f"position_{label}" for label in STRATEGY_LABELS]
net_cols = [f"net_return_{label}" for label in STRATEGY_LABELS]
turnover_cols = [f"turnover_{label}" for label in STRATEGY_LABELS]
delta_cols = [
    "delta_net_return",
    "delta_net_return_FM",
    "delta_net_return_multiplier",
    "delta_net_return_LS",
    "delta_net_return_LS_FM",
    "delta_net_return_LS_multiplier",
]

print("Strategy bars:", len(strategy_bars))
display(strategy_side_summary)
display(strategy_bars[["date", "instrument", "bar_time", *position_cols, *net_cols, *delta_cols]].head(10))
strategy_bars[[*net_cols, *delta_cols, *turnover_cols]].describe()

# ## 17. Aggregate Daily Results and Portfolio Wealth
#
# This section produces the two main summaries. `daily` is a stock-day table with returns, fragility, multiplier, turnover, and bar counts. `portfolio` averages returns across active symbols at each minute and cumulates them into wealth indices, so the wealth plot is a minute-level portfolio curve rather than a daily series.


# %%
daily_agg = {
    **{f"net_return_{label}": (f"net_return_{label}", "sum") for label in STRATEGY_LABELS},
    "delta_net_return": ("delta_net_return", "sum"),
    "delta_net_return_FM": ("delta_net_return_FM", "sum"),
    "delta_net_return_multiplier": ("delta_net_return_multiplier", "sum"),
    "delta_net_return_LS": ("delta_net_return_LS", "sum"),
    "delta_net_return_LS_FM": ("delta_net_return_LS_FM", "sum"),
    "delta_net_return_LS_multiplier": ("delta_net_return_LS_multiplier", "sum"),
    "avg_fragility": ("fragility_state", "mean"),
    "avg_multiplier": ("inventory_multiplier_A", "mean"),
    **{f"turnover_{label}": (f"turnover_{label}", "sum") for label in STRATEGY_LABELS},
    "bars": ("bar_time", "size"),
}
daily = strategy_bars.groupby(["date", "instrument"], as_index=False).agg(**daily_agg)

portfolio_agg = {
    **{f"net_return_{label}": (f"net_return_{label}", "mean") for label in STRATEGY_LABELS},
    "delta_net_return": ("delta_net_return", "mean"),
    "delta_net_return_FM": ("delta_net_return_FM", "mean"),
    "delta_net_return_multiplier": ("delta_net_return_multiplier", "mean"),
    "delta_net_return_LS": ("delta_net_return_LS", "mean"),
    "delta_net_return_LS_FM": ("delta_net_return_LS_FM", "mean"),
    "delta_net_return_LS_multiplier": ("delta_net_return_LS_multiplier", "mean"),
    "avg_fragility": ("fragility_state", "mean"),
    "avg_multiplier": ("inventory_multiplier_A", "mean"),
    **{f"avg_position_{label}": (f"position_{label}", "mean") for label in STRATEGY_LABELS},
}
portfolio = strategy_bars.groupby("bar_time", as_index=False).agg(**portfolio_agg)
for label in STRATEGY_LABELS:
    portfolio[f"wealth_{label}"] = 1.0 + portfolio[f"net_return_{label}"].fillna(0.0).cumsum()
portfolio["wealth_delta"] = portfolio["wealth_A"] - portfolio["wealth_B"]
portfolio["wealth_delta_FM"] = portfolio["wealth_A_FM"] - portfolio["wealth_B"]
portfolio["wealth_delta_multiplier"] = portfolio["wealth_A_FM"] - portfolio["wealth_A"]
portfolio["wealth_delta_LS"] = portfolio["wealth_A_LS"] - portfolio["wealth_B_LS"]
portfolio["wealth_delta_LS_FM"] = portfolio["wealth_A_LS_FM"] - portfolio["wealth_B_LS"]
portfolio["wealth_delta_LS_multiplier"] = portfolio["wealth_A_LS_FM"] - portfolio["wealth_A_LS"]

print("Daily rows:", len(daily))
print("Portfolio bars:", len(portfolio))
display(daily.head())
display(portfolio.head())

# ## 18. Gross, Cost, Net, and Turnover Diagnostics
#
# This section decomposes strategy performance into gross return, trading cost, net return, and turnover. It is designed to answer whether losses come from weak directional edge, excessive transaction costs, too much position churn, or the additional fragility multiplier. The diagnostics are shown for the long-only set, the research long-short set, and buy-and-hold using the same minute-level portfolio aggregation as the wealth curves.


# %%
perf_agg = {}
for prefix in ["gross_return", "cost", "net_return", "turnover"]:
    perf_agg.update({f"{prefix}_{label}": (f"{prefix}_{label}", "mean") for label in STRATEGY_LABELS})
performance_diagnostics = strategy_bars.groupby("bar_time", as_index=False).agg(**perf_agg)

for prefix in ["gross_return", "cost", "net_return", "turnover"]:
    for label in STRATEGY_LABELS:
        performance_diagnostics[f"cum_{prefix}_{label}"] = performance_diagnostics[f"{prefix}_{label}"].fillna(0.0).cumsum()

performance_summary = pd.DataFrame(
    [
        {
            "strategy": label,
            "total_gross_return": float(performance_diagnostics[f"cum_gross_return_{label}"].iloc[-1]),
            "total_cost": float(performance_diagnostics[f"cum_cost_{label}"].iloc[-1]),
            "total_net_return": float(performance_diagnostics[f"cum_net_return_{label}"].iloc[-1]),
            "total_turnover": float(performance_diagnostics[f"cum_turnover_{label}"].iloc[-1]),
            "avg_minute_turnover": float(performance_diagnostics[f"turnover_{label}"].mean()),
            "cost_share_of_abs_gross": float(
                performance_diagnostics[f"cum_cost_{label}"].iloc[-1]
                / max(abs(performance_diagnostics[f"cum_gross_return_{label}"].iloc[-1]), 1e-12)
            ),
        }
        for label in STRATEGY_LABELS
    ]
)

def reset_segment_wealth(portfolio_frame: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    segment = portfolio_frame.copy()
    for label in labels:
        segment[f"wealth_{label}"] = 1.0 + segment[f"net_return_{label}"].fillna(0.0).cumsum()
    return segment


def build_bh_wealth_comparison(portfolio_frame: pd.DataFrame, labels: list[str], sample_name: str) -> pd.DataFrame:
    rows = []
    bh = portfolio_frame["wealth_BH"]
    for label in labels:
        wealth_col = f"wealth_{label}"
        if wealth_col not in portfolio_frame.columns:
            continue
        diff = portfolio_frame[wealth_col] - bh
        rows.append(
            {
                "sample": sample_name,
                "strategy": label,
                "baseline": "BH",
                "start_time": portfolio_frame["bar_time"].iloc[0],
                "end_time": portfolio_frame["bar_time"].iloc[-1],
                "observations": int(diff.notna().sum()),
                "start_strategy_wealth": float(portfolio_frame[wealth_col].iloc[0]),
                "start_bh_wealth": float(bh.iloc[0]),
                "final_strategy_wealth": float(portfolio_frame[wealth_col].iloc[-1]),
                "final_bh_wealth": float(bh.iloc[-1]),
                "final_difference_vs_bh": float(diff.iloc[-1]),
                "max_difference_vs_bh": float(diff.max()),
                "min_difference_vs_bh": float(diff.min()),
                "max_abs_difference_vs_bh": float(diff.abs().max()),
                "mean_difference_vs_bh": float(diff.mean()),
                "pct_time_above_bh": float(diff.gt(0.0).mean()),
            }
        )
    return pd.DataFrame(rows)


in_sample_portfolio = reset_segment_wealth(
    portfolio.loc[portfolio["bar_time"].le(calibration_train_end)],
    STRATEGY_LABELS,
)
in_sample_wealth_vs_bh_summary = build_bh_wealth_comparison(
    in_sample_portfolio,
    STRATEGY_LABELS,
    "in_sample",
)

display(performance_summary)
display(in_sample_wealth_vs_bh_summary)

fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
for label in STRATEGY_LABELS:
    style = "--" if "_LS" in label else "-"
    axes[0].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_gross_return_{label}"], label=label, lw=1.0, ls=style)
    axes[1].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_cost_{label}"], label=label, lw=1.0, ls=style)
    axes[2].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_net_return_{label}"], label=label, lw=1.0, ls=style)
    axes[3].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_turnover_{label}"], label=label, lw=1.0, ls=style)

axes[0].set_title("Cumulative gross return")
axes[1].set_title("Cumulative trading cost")
axes[2].set_title("Cumulative net return")
axes[3].set_title("Cumulative turnover")
for ax in axes:
    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.grid(alpha=0.25)
axes[0].legend(frameon=False, ncol=3)
fig.tight_layout()
plt.show()

# ## 19. Bootstrap Decision Card
#
# This section applies moving-block bootstrap to the minute-level portfolio returns. It compares `A` versus `B`, `A_FM` versus `B`, and `A_FM` versus `A`, with matching long-short comparisons. This is not model training; it is a robustness summary for the sample already processed in the notebook.


# %%
def moving_block_indices(n_obs: int, paths: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    start_max = max(0, n_obs - block_length)
    out = np.zeros((paths, n_obs), dtype=int)
    for path_no in range(paths):
        idx: list[int] = []
        while len(idx) < n_obs:
            start = int(rng.integers(0, start_max + 1)) if start_max else 0
            idx.extend(range(start, min(start + block_length, n_obs)))
        out[path_no] = np.asarray(idx[:n_obs], dtype=int)
    return out


def certainty_equivalent(samples: np.ndarray, gamma: float = RISK_AVERSION_GAMMA) -> float:
    if len(samples) == 0:
        return 0.0
    shifted = np.clip(-gamma * samples, -700.0, 700.0)
    return float(-np.log(np.exp(shifted).mean()) / gamma)


def expected_shortfall(losses: np.ndarray, alpha: float = 0.95) -> float:
    if len(losses) == 0:
        return 0.0
    cutoff = np.quantile(losses, alpha)
    tail = losses[losses >= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


def build_decision_row(portfolio_frame: pd.DataFrame, strategy_bars_frame: pd.DataFrame, overlay_label: str, baseline_label: str, comparison_name: str) -> tuple[dict, np.ndarray]:
    use = portfolio_frame.dropna(subset=[f"net_return_{overlay_label}", f"net_return_{baseline_label}"])
    rng = np.random.default_rng(11)
    idx = moving_block_indices(len(use), BOOTSTRAP_PATHS, min(BOOTSTRAP_BLOCK_LENGTH, max(len(use), 1)), rng)
    totals_overlay = use[f"net_return_{overlay_label}"].to_numpy()[idx].sum(axis=1) if len(use) else np.array([])
    totals_baseline = use[f"net_return_{baseline_label}"].to_numpy()[idx].sum(axis=1) if len(use) else np.array([])
    delta_paths = totals_overlay - totals_baseline
    row = {
        "comparison": comparison_name,
        "overlay_strategy": overlay_label,
        "baseline_strategy": baseline_label,
        "sample_start": str(strategy_bars_frame["date"].min()),
        "sample_end": str(strategy_bars_frame["date"].max()),
        "n_bars": int(len(strategy_bars_frame)),
        "n_instruments": int(strategy_bars_frame["instrument"].nunique()),
        "delta_ce": certainty_equivalent(totals_overlay) - certainty_equivalent(totals_baseline),
        "p_win": float((delta_paths > 0.0).mean()) if len(delta_paths) else 0.0,
        "delta_es95": expected_shortfall(-totals_overlay) - expected_shortfall(-totals_baseline),
        "total_return_overlay": float(portfolio_frame[f"wealth_{overlay_label}"].iloc[-1] - 1.0),
        "total_return_baseline": float(portfolio_frame[f"wealth_{baseline_label}"].iloc[-1] - 1.0),
        "recommendation": "Adopt overlay" if len(delta_paths) and (delta_paths > 0).mean() > 0.55 and delta_paths.mean() > 0 else "Use as monitor / keep baseline",
    }
    return row, delta_paths

long_only_row, delta = build_decision_row(portfolio, strategy_bars, "A", "B", "long_only_fragility_input")
long_only_fm_row, delta_fm = build_decision_row(portfolio, strategy_bars, "A_FM", "B", "long_only_fragility_input_plus_multiplier")
long_only_multiplier_row, delta_multiplier = build_decision_row(portfolio, strategy_bars, "A_FM", "A", "long_only_multiplier_increment")
long_short_row, delta_ls = build_decision_row(portfolio, strategy_bars, "A_LS", "B_LS", "long_short_fragility_input")
long_short_fm_row, delta_ls_fm = build_decision_row(portfolio, strategy_bars, "A_LS_FM", "B_LS", "long_short_fragility_input_plus_multiplier")
long_short_multiplier_row, delta_ls_multiplier = build_decision_row(portfolio, strategy_bars, "A_LS_FM", "A_LS", "long_short_multiplier_increment")
vs_bh_row, delta_vs_bh = build_decision_row(portfolio, strategy_bars, "A_FM", "BH", "long_only_fm_vs_buy_hold")
decision = pd.DataFrame([
    long_only_row,
    long_only_fm_row,
    long_only_multiplier_row,
    long_short_row,
    long_short_fm_row,
    long_short_multiplier_row,
    vs_bh_row,
])

display(decision)

# ## 20. Out-of-Sample Evaluation
#
# This section evaluates the strategy only after the model calibration window. The Ridge and signal-calibration models are trained on the first `WEIGHT_TRAIN_FRACTION` of timestamps, so the rows with `bar_time > calibration_train_end` form the out-of-sample period. The tables and plot below reset wealth to 1 at the start of this test period, making it easier to judge whether the fitted expected-return model works beyond the data used to estimate it.


# %%
oos_strategy_bars = strategy_bars.loc[strategy_bars["bar_time"] > calibration_train_end]
if oos_strategy_bars.empty:
    raise ValueError("No out-of-sample bars found. Check calibration_train_end and the sample date range.")

oos_daily_agg = {
    **{f"net_return_{label}": (f"net_return_{label}", "sum") for label in STRATEGY_LABELS},
    "delta_net_return": ("delta_net_return", "sum"),
    "delta_net_return_FM": ("delta_net_return_FM", "sum"),
    "delta_net_return_multiplier": ("delta_net_return_multiplier", "sum"),
    "delta_net_return_LS": ("delta_net_return_LS", "sum"),
    "delta_net_return_LS_FM": ("delta_net_return_LS_FM", "sum"),
    "delta_net_return_LS_multiplier": ("delta_net_return_LS_multiplier", "sum"),
    "avg_fragility": ("fragility_state", "mean"),
    "avg_multiplier": ("inventory_multiplier_A", "mean"),
    **{f"turnover_{label}": (f"turnover_{label}", "sum") for label in STRATEGY_LABELS},
    "bars": ("bar_time", "size"),
}
oos_daily = oos_strategy_bars.groupby(["date", "instrument"], as_index=False).agg(**oos_daily_agg)

oos_portfolio_agg = {
    **{f"net_return_{label}": (f"net_return_{label}", "mean") for label in STRATEGY_LABELS},
    "delta_net_return": ("delta_net_return", "mean"),
    "delta_net_return_FM": ("delta_net_return_FM", "mean"),
    "delta_net_return_multiplier": ("delta_net_return_multiplier", "mean"),
    "delta_net_return_LS": ("delta_net_return_LS", "mean"),
    "delta_net_return_LS_FM": ("delta_net_return_LS_FM", "mean"),
    "delta_net_return_LS_multiplier": ("delta_net_return_LS_multiplier", "mean"),
    "avg_fragility": ("fragility_state", "mean"),
    "avg_multiplier": ("inventory_multiplier_A", "mean"),
    **{f"avg_position_{label}": (f"position_{label}", "mean") for label in STRATEGY_LABELS},
}
oos_portfolio = oos_strategy_bars.groupby("bar_time", as_index=False).agg(**oos_portfolio_agg)
for label in STRATEGY_LABELS:
    oos_portfolio[f"wealth_{label}"] = 1.0 + oos_portfolio[f"net_return_{label}"].fillna(0.0).cumsum()
oos_portfolio["wealth_delta"] = oos_portfolio["wealth_A"] - oos_portfolio["wealth_B"]
oos_portfolio["wealth_delta_FM"] = oos_portfolio["wealth_A_FM"] - oos_portfolio["wealth_B"]
oos_portfolio["wealth_delta_multiplier"] = oos_portfolio["wealth_A_FM"] - oos_portfolio["wealth_A"]
oos_portfolio["wealth_delta_LS"] = oos_portfolio["wealth_A_LS"] - oos_portfolio["wealth_B_LS"]
oos_portfolio["wealth_delta_LS_FM"] = oos_portfolio["wealth_A_LS_FM"] - oos_portfolio["wealth_B_LS"]
oos_portfolio["wealth_delta_LS_multiplier"] = oos_portfolio["wealth_A_LS_FM"] - oos_portfolio["wealth_A_LS"]

oos_perf_agg = {}
for prefix in ["gross_return", "cost", "net_return", "turnover"]:
    oos_perf_agg.update({f"{prefix}_{label}": (f"{prefix}_{label}", "mean") for label in STRATEGY_LABELS})
oos_performance_diagnostics = oos_strategy_bars.groupby("bar_time", as_index=False).agg(**oos_perf_agg)
for prefix in ["gross_return", "cost", "net_return", "turnover"]:
    for label in STRATEGY_LABELS:
        oos_performance_diagnostics[f"cum_{prefix}_{label}"] = oos_performance_diagnostics[f"{prefix}_{label}"].fillna(0.0).cumsum()

oos_performance_summary = pd.DataFrame(
    [
        {
            "strategy": label,
            "total_gross_return": float(oos_performance_diagnostics[f"cum_gross_return_{label}"].iloc[-1]),
            "total_cost": float(oos_performance_diagnostics[f"cum_cost_{label}"].iloc[-1]),
            "total_net_return": float(oos_performance_diagnostics[f"cum_net_return_{label}"].iloc[-1]),
            "total_turnover": float(oos_performance_diagnostics[f"cum_turnover_{label}"].iloc[-1]),
            "avg_minute_turnover": float(oos_performance_diagnostics[f"turnover_{label}"].mean()),
            "cost_share_of_abs_gross": float(
                oos_performance_diagnostics[f"cum_cost_{label}"].iloc[-1]
                / max(abs(oos_performance_diagnostics[f"cum_gross_return_{label}"].iloc[-1]), 1e-12)
            ),
        }
        for label in STRATEGY_LABELS
    ]
)

oos_wealth_vs_bh_summary = build_bh_wealth_comparison(
    oos_portfolio,
    STRATEGY_LABELS,
    "out_of_sample",
)

oos_long_only_row, oos_delta = build_decision_row(oos_portfolio, oos_strategy_bars, "A", "B", "oos_long_only_fragility_input")
oos_long_only_fm_row, oos_delta_fm = build_decision_row(oos_portfolio, oos_strategy_bars, "A_FM", "B", "oos_long_only_fragility_input_plus_multiplier")
oos_long_only_multiplier_row, oos_delta_multiplier = build_decision_row(oos_portfolio, oos_strategy_bars, "A_FM", "A", "oos_long_only_multiplier_increment")
oos_long_short_row, oos_delta_ls = build_decision_row(oos_portfolio, oos_strategy_bars, "A_LS", "B_LS", "oos_long_short_fragility_input")
oos_long_short_fm_row, oos_delta_ls_fm = build_decision_row(oos_portfolio, oos_strategy_bars, "A_LS_FM", "B_LS", "oos_long_short_fragility_input_plus_multiplier")
oos_long_short_multiplier_row, oos_delta_ls_multiplier = build_decision_row(oos_portfolio, oos_strategy_bars, "A_LS_FM", "A_LS", "oos_long_short_multiplier_increment")
oos_vs_bh_row, oos_delta_vs_bh = build_decision_row(oos_portfolio, oos_strategy_bars, "A_FM", "BH", "oos_long_only_fm_vs_buy_hold")
oos_decision = pd.DataFrame([
    oos_long_only_row,
    oos_long_only_fm_row,
    oos_long_only_multiplier_row,
    oos_long_short_row,
    oos_long_short_fm_row,
    oos_long_short_multiplier_row,
    oos_vs_bh_row,
])

print("Calibration train end:", calibration_train_end)
print("OOS start:", oos_strategy_bars["bar_time"].min())
print("OOS end:", oos_strategy_bars["bar_time"].max())
display(oos_decision)
display(oos_performance_summary)
display(oos_wealth_vs_bh_summary)

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_B"], label="B no-fragility baseline", lw=1.2)
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A"], label="A fragility input", lw=1.2)
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A_FM"], label="A_FM input + multiplier", lw=1.2)
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_B_LS"], label="B_LS no-fragility baseline", lw=1.0, ls="--")
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A_LS"], label="A_LS fragility input", lw=1.0, ls="--")
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A_LS_FM"], label="A_LS_FM input + multiplier", lw=1.0, ls="--")
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_BH"], label="BH buy-and-hold", lw=1.2, color="black", alpha=0.7)
ax.set_title("Out-of-sample wealth after calibration window")
ax.set_ylabel("OOS wealth index")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
plt.show()

# ## 21. Fragility Mechanism Diagnostics
#
# This section groups bars into fragility deciles to inspect whether high-fragility periods line up with wider spreads, thinner depth, larger next-bar absolute returns, and different overlay performance. It reports both the fragility-input effect and the incremental multiplier effect, which helps separate whether fragility is useful as a predictor, a risk-control overlay, or both.


# %%
mechanism_cols = [
    "fragility_state",
    "spread_bps",
    "total_depth_5",
    "mid_return_next",
    "delta_net_return",
    "delta_net_return_FM",
    "delta_net_return_multiplier",
    "delta_net_return_LS",
    "delta_net_return_LS_FM",
    "delta_net_return_LS_multiplier",
]
mechanism_mask = strategy_bars[mechanism_cols].notna().all(axis=1)
mechanism_source = strategy_bars.loc[mechanism_mask, mechanism_cols].reset_index(drop=True)
if mechanism_source.empty:
    mechanism = pd.DataFrame()
else:
    mechanism_source["fragility_decile"] = pd.qcut(mechanism_source["fragility_state"], q=10, labels=False, duplicates="drop") + 1
    mechanism = mechanism_source.groupby("fragility_decile", as_index=False).agg(
        observations=("fragility_state", "size"),
        mean_fragility=("fragility_state", "mean"),
        mean_spread_bps=("spread_bps", "mean"),
        mean_depth_5=("total_depth_5", "mean"),
        mean_abs_next_return=("mid_return_next", lambda s: float(np.mean(np.abs(s)))),
        mean_delta_return=("delta_net_return", "mean"),
        mean_delta_return_FM=("delta_net_return_FM", "mean"),
        mean_delta_return_multiplier=("delta_net_return_multiplier", "mean"),
        mean_delta_return_LS=("delta_net_return_LS", "mean"),
        mean_delta_return_LS_FM=("delta_net_return_LS_FM", "mean"),
        mean_delta_return_LS_multiplier=("delta_net_return_LS_multiplier", "mean"),
    )

display(mechanism)

# ## 22. Plot Results in the Notebook
#
# This section displays the main results before writing files to disk. It shows the `B`, `A`, `A_FM`, long-short, and buy-and-hold wealth curves, the average fragility state and multiplier over time, and the decile-level mechanism plots. This is the quickest visual check after changing months, symbols, or strategy parameters.


# %%
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(portfolio["bar_time"], portfolio["wealth_B"], label="B no-fragility baseline", lw=1.2)
ax.plot(portfolio["bar_time"], portfolio["wealth_A"], label="A fragility input", lw=1.2)
ax.plot(portfolio["bar_time"], portfolio["wealth_A_FM"], label="A_FM input + multiplier", lw=1.2)
ax.plot(portfolio["bar_time"], portfolio["wealth_B_LS"], label="B_LS no-fragility baseline", lw=1.0, ls="--")
ax.plot(portfolio["bar_time"], portfolio["wealth_A_LS"], label="A_LS fragility input", lw=1.0, ls="--")
ax.plot(portfolio["bar_time"], portfolio["wealth_A_LS_FM"], label="A_LS_FM input + multiplier", lw=1.0, ls="--")
ax.plot(portfolio["bar_time"], portfolio["wealth_BH"], label="BH buy-and-hold", lw=1.2, color="black", alpha=0.7)
ax.set_title("China L2 flow-positioning overlay wealth")
ax.set_ylabel("Wealth index")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
axes[0].plot(portfolio["bar_time"], portfolio["avg_fragility"], lw=1.1)
axes[0].axhline(FRAGILITY_THRESHOLD, color="black", lw=0.8, ls="--")
axes[0].set_title("L2 fragility state")
axes[1].plot(portfolio["bar_time"], portfolio["avg_multiplier"], color="#0b6e4f", lw=1.1)
axes[1].set_title("Average inventory multiplier")
fig.tight_layout()
plt.show()

if not mechanism.empty:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].plot(mechanism["fragility_decile"], mechanism["mean_spread_bps"], marker="o")
    axes[0].set_title("Fragility vs spread")
    axes[1].plot(mechanism["fragility_decile"], mechanism["mean_depth_5"], marker="o")
    axes[1].set_title("Fragility vs 5-level depth")
    axes[2].plot(mechanism["fragility_decile"], mechanism["mean_abs_next_return"], marker="o")
    axes[2].set_title("Fragility vs next-bar |return|")
    for ax in axes:
        ax.set_xlabel("Fragility decile")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()

# ## 23. Save Tables, Figures, and Summary
#
# This section writes the completed outputs to disk. It saves the stock-minute strategy bars, stock-day table, minute-level portfolio curve, decision card, fragility mechanism table, skipped-input log, JSON summary, and SVG figures. The file set matches the script version so the notebook and script remain comparable.


# %%
strategy_bars.to_parquet(TABLE_DIR / "china_l2_strategy_bars.parquet", index=False)
daily.to_csv(TABLE_DIR / "daily_A_vs_B.csv", index=False)
portfolio.to_csv(TABLE_DIR / "portfolio_A_vs_B.csv", index=False)
oos_daily.to_csv(TABLE_DIR / "oos_daily_A_vs_B.csv", index=False)
oos_portfolio.to_csv(TABLE_DIR / "oos_portfolio_A_vs_B.csv", index=False)
oos_performance_diagnostics.to_csv(TABLE_DIR / "oos_performance_diagnostics.csv", index=False)
oos_performance_summary.to_csv(TABLE_DIR / "oos_performance_summary.csv", index=False)
oos_wealth_vs_bh_summary.to_csv(TABLE_DIR / "oos_wealth_vs_bh_summary.csv", index=False)
oos_decision.to_csv(TABLE_DIR / "oos_decision_card.csv", index=False)
performance_diagnostics.to_csv(TABLE_DIR / "performance_diagnostics.csv", index=False)
performance_summary.to_csv(TABLE_DIR / "performance_summary.csv", index=False)
in_sample_wealth_vs_bh_summary.to_csv(TABLE_DIR / "in_sample_wealth_vs_bh_summary.csv", index=False)
strategy_side_summary.to_csv(TABLE_DIR / "strategy_side_summary.csv", index=False)
cost_aware_diagnostics.to_csv(TABLE_DIR / "cost_aware_diagnostics.csv", index=False)
expected_return_model_table.to_csv(TABLE_DIR / "expected_return_model_table.csv", index=False)
decision.to_csv(TABLE_DIR / "decision_card.csv", index=False)
signal_weight_table.to_csv(TABLE_DIR / "signal_weight_table.csv", index=False)
confusion_metrics.to_csv(TABLE_DIR / "signal_confusion_metrics.csv", index=False)
signal_threshold_table.to_csv(TABLE_DIR / "signal_threshold_table.csv", index=False)
mechanism.to_csv(TABLE_DIR / "fragility_mechanism.csv", index=False)
fragility_validation_deciles.to_csv(TABLE_DIR / "fragility_validation_deciles.csv", index=False)
fragility_validation_summary.to_csv(TABLE_DIR / "fragility_validation_summary.csv", index=False)
fragility_risk_ic.to_csv(TABLE_DIR / "fragility_risk_ic.csv", index=False)
fragility_risk_ic_summary.to_csv(TABLE_DIR / "fragility_risk_ic_summary.csv", index=False)
factor_markout.to_csv(TABLE_DIR / "signal_component_markout.csv", index=False)
factor_markout_summary.to_csv(TABLE_DIR / "signal_component_markout_summary.csv", index=False)
factor_ic.to_csv(TABLE_DIR / "signal_component_ic.csv", index=False)
factor_ic_summary.to_csv(TABLE_DIR / "signal_component_ic_summary.csv", index=False)
factor_pooled_ic.to_csv(TABLE_DIR / "signal_component_pooled_ic.csv", index=False)
pd.DataFrame(skipped_inputs).to_csv(TABLE_DIR / "skipped_months.csv", index=False)

summary = {
    "decision": decision.to_dict(orient="records"),
    "in_sample_wealth_vs_bh_summary": in_sample_wealth_vs_bh_summary.to_dict(orient="records"),
    "bootstrap_delta_paths_long_only": delta.tolist(),
    "bootstrap_delta_paths_long_only_fm": delta_fm.tolist(),
    "bootstrap_delta_paths_long_only_multiplier": delta_multiplier.tolist(),
    "bootstrap_delta_paths_long_short": delta_ls.tolist(),
    "bootstrap_delta_paths_long_short_fm": delta_ls_fm.tolist(),
    "bootstrap_delta_paths_long_short_multiplier": delta_ls_multiplier.tolist(),
    "bootstrap_delta_paths_vs_buy_hold": delta_vs_bh.tolist(),
    "oos_decision": oos_decision.to_dict(orient="records"),
    "oos_wealth_vs_bh_summary": oos_wealth_vs_bh_summary.to_dict(orient="records"),
    "oos_bootstrap_delta_paths_long_only": oos_delta.tolist(),
    "oos_bootstrap_delta_paths_long_only_fm": oos_delta_fm.tolist(),
    "oos_bootstrap_delta_paths_long_only_multiplier": oos_delta_multiplier.tolist(),
    "oos_bootstrap_delta_paths_long_short": oos_delta_ls.tolist(),
    "oos_bootstrap_delta_paths_long_short_fm": oos_delta_ls_fm.tolist(),
    "oos_bootstrap_delta_paths_long_short_multiplier": oos_delta_ls_multiplier.tolist(),
    "oos_bootstrap_delta_paths_vs_buy_hold": oos_delta_vs_bh.tolist(),
}
(OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(portfolio["bar_time"], portfolio["wealth_B"], label="B no-fragility baseline", lw=1.2)
ax.plot(portfolio["bar_time"], portfolio["wealth_A"], label="A fragility input", lw=1.2)
ax.plot(portfolio["bar_time"], portfolio["wealth_A_FM"], label="A_FM input + multiplier", lw=1.2)
ax.plot(portfolio["bar_time"], portfolio["wealth_B_LS"], label="B_LS no-fragility baseline", lw=1.0, ls="--")
ax.plot(portfolio["bar_time"], portfolio["wealth_A_LS"], label="A_LS fragility input", lw=1.0, ls="--")
ax.plot(portfolio["bar_time"], portfolio["wealth_A_LS_FM"], label="A_LS_FM input + multiplier", lw=1.0, ls="--")
ax.plot(portfolio["bar_time"], portfolio["wealth_BH"], label="BH buy-and-hold", lw=1.2, color="black", alpha=0.7)
ax.set_title("China L2 flow-positioning overlay wealth")
ax.set_ylabel("Wealth index")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "china_l2_overlay_wealth.svg", format="svg")
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
axes[0].plot(portfolio["bar_time"], portfolio["avg_fragility"], lw=1.1)
axes[0].axhline(FRAGILITY_THRESHOLD, color="black", lw=0.8, ls="--")
axes[0].set_title("L2 fragility state")
axes[1].plot(portfolio["bar_time"], portfolio["avg_multiplier"], color="#0b6e4f", lw=1.1)
axes[1].set_title("Average inventory multiplier")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "china_l2_fragility_multiplier.svg", format="svg")
plt.close(fig)

if not mechanism.empty:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].plot(mechanism["fragility_decile"], mechanism["mean_spread_bps"], marker="o")
    axes[0].set_title("Fragility vs spread")
    axes[1].plot(mechanism["fragility_decile"], mechanism["mean_depth_5"], marker="o")
    axes[1].set_title("Fragility vs 5-level depth")
    axes[2].plot(mechanism["fragility_decile"], mechanism["mean_abs_next_return"], marker="o")
    axes[2].set_title("Fragility vs next-bar |return|")
    for ax in axes:
        ax.set_xlabel("Fragility decile")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "china_l2_fragility_mechanism.svg", format="svg")
    plt.close(fig)

fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
for label in STRATEGY_LABELS:
    style = "--" if label.endswith("_LS") else "-"
    axes[0].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_gross_return_{label}"], label=label, lw=1.0, ls=style)
    axes[1].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_cost_{label}"], label=label, lw=1.0, ls=style)
    axes[2].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_net_return_{label}"], label=label, lw=1.0, ls=style)
    axes[3].plot(performance_diagnostics["bar_time"], performance_diagnostics[f"cum_turnover_{label}"], label=label, lw=1.0, ls=style)
axes[0].set_title("Cumulative gross return")
axes[1].set_title("Cumulative trading cost")
axes[2].set_title("Cumulative net return")
axes[3].set_title("Cumulative turnover")
for ax in axes:
    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.grid(alpha=0.25)
axes[0].legend(frameon=False, ncol=3)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "china_l2_performance_decomposition.svg", format="svg")
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_B"], label="B no-fragility baseline", lw=1.2)
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A"], label="A fragility input", lw=1.2)
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A_FM"], label="A_FM input + multiplier", lw=1.2)
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_B_LS"], label="B_LS no-fragility baseline", lw=1.0, ls="--")
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A_LS"], label="A_LS fragility input", lw=1.0, ls="--")
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_A_LS_FM"], label="A_LS_FM input + multiplier", lw=1.0, ls="--")
ax.plot(oos_portfolio["bar_time"], oos_portfolio["wealth_BH"], label="BH buy-and-hold", lw=1.2, color="black", alpha=0.7)
ax.set_title("Out-of-sample wealth after calibration window")
ax.set_ylabel("OOS wealth index")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "china_l2_oos_wealth.svg", format="svg")
plt.close(fig)

print("Outputs written to", OUTPUT_ROOT)

# ## 24. Inspect Saved Outputs
#
# This final section reloads and lists the key output files. Start with `decision_card.csv` for the headline comparison, then inspect `portfolio_A_vs_B.csv` and the SVG figures for curve shape and mechanism behavior. This cell is a lightweight completion check after the full notebook has run.


# %%
print("Decision card")
display(pd.read_csv(TABLE_DIR / "decision_card.csv"))

print("Saved tables")
display(pd.DataFrame(sorted(str(path) for path in TABLE_DIR.glob("*")), columns=["path"]))

print("Saved figures")
display(pd.DataFrame(sorted(str(path) for path in FIGURE_DIR.glob("*")), columns=["path"]))
