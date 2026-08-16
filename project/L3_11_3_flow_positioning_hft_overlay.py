# (c) 2027, Michael Robbins
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


"""
Chapter 11 supplemental companion code.

This version is TAQ-native rather than daily-factor-native:
- local real-data mode uses the quote-aware NYSE ICE TAQ symbol-day panel
- the live object is a market-making control overlay, not a slow 13F factor sleeve
- synthetic fallback preserves the same governance contract for smoke tests

Research anchors used in the narrative and staging:
- Khandani and Lo (2007), crowded unwind risk
- Brunnermeier and Pedersen (2009), liquidity spirals and funding stress
- Rockafellar and Uryasev (2000), tail-risk evaluation via ES / CVaR

No network calls or vendor SDKs are required.
"""


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(r"E:\Output_HFT\NASDAQ_L1_Positioning_Overlay_Output")
TABLE_DIR = OUTPUT_ROOT / "tables"
FIG_DIR = OUTPUT_ROOT / "figures"
NOTE_DIR = OUTPUT_ROOT / "notes"
VAULT_STAGE_DIR = OUTPUT_ROOT / "vault_staging"
CACHE_DIR = OUTPUT_ROOT / "cache"

TAQ_ROOT = Path(r"D:\data\WRDS\NYSE ICE TAQ")
TAQ_INTRADAY_INDICATORS = TAQ_ROOT / "Intraday Indicators by WRDS" / "miwy0bstv3xy8plv.csv.gz"
TAQ_LEGACY_ZIP = TAQ_ROOT / "TAQ Millisecond 2024.zip"
TAQ_PREVIEW_FILES = [TAQ_INTRADAY_INDICATORS]
VAULT_ROOT = Path(r"D:\dev\ObsidianVault2026")
VAULT_BOOK_DIR = VAULT_ROOT / "Book2" / "Book2"
CHECKLIST_PATH = VAULT_BOOK_DIR / "L2 Project Checklist.md"
BUSINESS_TZ = "America/New_York"

FIGURE_FILES = {
    "crowding": "fig_11x_flow_positioning_crowding.svg",
    "mechanism": "fig_11x_flow_positioning_mechanism.svg",
    "backtest": "fig_11x_flow_positioning_backtest.svg",
    "distribution": "fig_11x_flow_positioning_distribution.svg",
    "delay": "fig_11x_flow_positioning_delay_decay.svg",
    "stress": "fig_11x_flow_positioning_stress.svg",
    "inventory": "fig_11x_flow_positioning_fast_state.svg",
}

TAQ_LEGACY_COLUMNS = [
    "DATE",
    "SYM_ROOT",
    "SYM_SUFFIX",
    "symbol",
    "QuotedSpread_Dollar_tw",
    "QuotedSpread_Percent_tw",
    "BestOfrDepth_Dollar_tw",
    "BestBidDepth_Dollar_tw",
    "BestOfrDepth_Share_tw",
    "BestBidDepth_Share_tw",
    "EffectiveSpread_Dollar_Ave",
    "DollarRealizedSpread_LR_Ave",
    "DollarPriceImpact_LR_Ave",
    "ivol_t",
    "ivol_q",
    "bs_ratio_num",
    "bs_ratio_vol",
    "total_trade_wrds",
    "total_vol_wrds",
    "total_dv_wrds",
    "mid_before_close",
    "mid_after_open",
    "mid_4pm",
    "mid_1pm",
    "CPrc",
    "OPrc",
    "avg_price_m",
]

TAQ_INTRADAY_COLUMNS = [
    "date",
    "symbol",
    "Price_1pm",
    "Price_4pm",
    "Price_M",
    "CPrc",
    "CPrc2",
    "VWAP_tot",
    "QSpreadDollar_TW_m",
    "QSpreadDollar_EW_m",
    "QSpreadPct_TW_m",
    "QSpreadPct_EW_m",
    "TOfrDollar_TW_m",
    "TBidDollar_TW_m",
    "BOfrDollar_TW_m",
    "BBidDollar_TW_m",
    "TOfrShares_TW_m",
    "TBidShares_TW_m",
    "BOfrShares_TW_m",
    "BBidShares_TW_m",
    "ESpreadDollar_Avg1",
    "ESpreadDollar_Avgi",
    "RSpreadDollar_Avg1",
    "RSpreadDollar_Avgi",
    "PriceImpactDollar_Avg1",
    "PriceImpactDollar_VW1",
    "PriceImpactDollar_SW1",
    "IVol_t_b",
    "IVol_t_m",
    "IVol_q_m",
    "IVol_q_a",
    "BuyNumTrades_LR1",
    "SellNumTrades_LR1",
    "BuyVol_LR1",
    "SellVol_LR1",
    "BuyDollar_LR1",
    "SellDollar_LR1",
    "BuyNumTrades_TICK",
    "SellNumTrades_TICK",
    "BuyVol_TICK",
    "SellVol_TICK",
    "NumTrades_t",
    "MFCount",
    "SumVolume_t",
    "SumValue_t",
]

STATE_FEATURES = {
    "abs_imbalance_vol": "imbalance_vol_z",
    "abs_imbalance_num": "imbalance_num_z",
    "quoted_spread_pct": "spread_z",
    "inv_depth_share": "depth_z",
    "price_impact_dollar": "impact_z",
    "ivol_t": "vol_z",
}


@dataclass(frozen=True)
class Config:
    mode: str = "auto"
    taq_path: Path = TAQ_INTRADAY_INDICATORS
    seed: int = 11
    gamma: float = 6.0
    bootstrap_paths: int = 2000
    stress_bootstrap_paths: int = 500
    bootstrap_block_length: int = 10
    sample_months: int = 36
    universe_size: int = 50
    min_price: float = 5.0
    min_trades: int = 200
    min_dollar_volume: float = 5_000_000.0
    min_training: int = 126
    min_observations_per_symbol: int = 30
    min_symbols_per_day: int = 10
    training_window: int = 252
    crowding_window: int = 126
    crowding_min_obs: int = 26
    parameter_refresh_step: int = 21
    g_min: float = 0.25
    g_max: float = 1.00
    threshold_grid: tuple[float, ...] = (0.5, 1.0, 1.5)
    slope_grid: tuple[float, ...] = (0.25, 0.50, 0.75)
    base_inventory_budget: float = 5_000_000.0
    max_turnover: float = 0.60
    linear_cost_bps: float = 1.0
    quadratic_cost_scale: float = 1.5
    vol_risk_penalty: float = 0.20
    quote_width_lambda: float = 0.35
    breach_loss_fraction: float = 0.00025
    output_root: Path = OUTPUT_ROOT
    stage_obsidian: bool = True


@dataclass
class DataBundle:
    mode: str
    panel: pd.DataFrame
    metadata: dict


def ensure_dirs(config: Config) -> None:
    for path in [config.output_root, TABLE_DIR, FIG_DIR, NOTE_DIR, VAULT_STAGE_DIR, CACHE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def replace(config: Config, **kwargs) -> Config:
    values = {field: getattr(config, field) for field in Config.__dataclass_fields__}
    values.update(kwargs)
    return Config(**values)


def count_prose_words(text: str) -> int:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[\^[^\]]+\]:.*", " ", text)
    text = re.split(r"\n## References|\n### References", text, maxsplit=1)[0]
    kept_lines = [line for line in text.splitlines() if not (line.strip().startswith("|") and line.strip().endswith("|"))]
    cleaned = " ".join(kept_lines)
    cleaned = re.sub(r"!\[\[[^\]]+\]\]", " ", cleaned)
    cleaned = re.sub(r"\$[^$]*\$", " ", cleaned)
    return len(re.findall(r"\b[\w\-']+\b", cleaned))


def count_embedded_figures(text: str) -> int:
    return len(re.findall(r"!\[\[[^\]]+\]\]", text))


def has_callout(text: str, name: str) -> bool:
    return bool(re.search(rf"^\s*>\s*\[!{re.escape(name)}\]\s*$", text, flags=re.M | re.I))


def resolve_chapter_path() -> Path | None:
    if not VAULT_BOOK_DIR.exists():
        return None
    candidates = sorted(VAULT_BOOK_DIR.glob("*Flow and Positioning*HFT*.md"))
    return candidates[0] if candidates else None


def robust_zscore(values: pd.Series, window: int, min_obs: int) -> pd.Series:
    values = pd.Series(values, copy=True, dtype=float)
    out = pd.Series(index=values.index, dtype=float)
    for idx in range(len(values)):
        history = values.iloc[max(0, idx - window) : idx].dropna()
        if len(history) < min_obs:
            out.iloc[idx] = 0.0
            continue
        med = history.median()
        mad = (history - med).abs().median()
        denom = 1.4826 * mad + 1e-6
        out.iloc[idx] = float((values.iloc[idx] - med) / denom)
    return out.clip(-4.0, 4.0).fillna(0.0)


def moving_block_indices(n_obs: int, paths: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    start_max = max(0, n_obs - block_length)
    out = np.zeros((paths, n_obs), dtype=int)
    for path_no in range(paths):
        idx: list[int] = []
        while len(idx) < n_obs:
            start = int(rng.integers(0, start_max + 1)) if start_max > 0 else 0
            idx.extend(range(start, min(start + block_length, n_obs)))
        out[path_no] = np.asarray(idx[:n_obs], dtype=int)
    return out


def certainty_equivalent(samples: np.ndarray, gamma: float) -> float:
    samples = np.asarray(samples, dtype=float)
    if len(samples) == 0:
        return 0.0
    shifted = np.clip(-gamma * samples, -700.0, 700.0)
    return float(-math.log(np.exp(shifted).mean()) / gamma)


def expected_shortfall(losses: np.ndarray, alpha: float = 0.95) -> float:
    losses = np.asarray(losses, dtype=float)
    if len(losses) == 0:
        return 0.0
    cutoff = np.quantile(losses, alpha)
    tail = losses[losses >= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


def max_drawdown(wealth: pd.Series) -> float:
    if wealth.empty:
        return 0.0
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1.0
    return float(drawdown.min())


def first_valid_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for column in columns:
        if column not in frame.columns:
            continue
        candidate = pd.to_numeric(frame[column], errors="coerce")
        out = out.where(out.notna(), candidate)
    return out


def signed_ratio(frame: pd.DataFrame, buy_columns: list[str], sell_columns: list[str]) -> pd.Series:
    buy = first_valid_numeric(frame, buy_columns)
    sell = first_valid_numeric(frame, sell_columns)
    denom = (buy + sell).replace(0.0, np.nan)
    return (buy - sell) / denom


def existing_taq_sources(taq_path: Path) -> list[Path]:
    """Resolve the current replacement TAQ extract while preserving old ZIP support."""
    path = Path(taq_path)
    if path.exists() and path.is_file():
        return [path]
    if path.exists() and path.is_dir():
        candidates = sorted((path / "Intraday Indicators by WRDS").glob("*.csv.gz"))
        if candidates:
            return candidates
        return sorted(path.rglob("*.csv.gz"))
    if TAQ_INTRADAY_INDICATORS.exists():
        return [TAQ_INTRADAY_INDICATORS]
    if TAQ_LEGACY_ZIP.exists():
        return [TAQ_LEGACY_ZIP]
    return []


def read_taq_header(source: Path) -> tuple[str, list[str]]:
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            member = next(name for name in archive.namelist() if not name.endswith("/"))
            with archive.open(member) as handle:
                header = pd.read_csv(handle, nrows=0).columns.tolist()
            return member, header
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    with opener(source, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        header = pd.read_csv(handle, nrows=0).columns.tolist()
    return source.name, header


def taq_schema(header: list[str]) -> str:
    columns = set(header)
    if {"DATE", "SYM_ROOT", "SYM_SUFFIX"}.issubset(columns):
        return "legacy_zip_symbol_day"
    if {"date", "symbol", "QSpreadDollar_TW_m", "NumTrades_t"}.issubset(columns):
        return "wrds_intraday_indicators"
    raise ValueError(f"Unsupported TAQ schema. First columns: {header[:12]}")


def taq_usecols(header: list[str], schema: str) -> list[str]:
    requested = TAQ_LEGACY_COLUMNS if schema == "legacy_zip_symbol_day" else TAQ_INTRADAY_COLUMNS
    available = set(header)
    return [column for column in requested if column in available]


def iter_taq_csv_chunks(source: Path, usecols: list[str], chunksize: int):
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            member = next(name for name in archive.namelist() if not name.endswith("/"))
            with archive.open(member) as handle:
                yield from pd.read_csv(handle, usecols=usecols, chunksize=chunksize, low_memory=False)
        return
    yield from pd.read_csv(source, usecols=usecols, chunksize=chunksize, low_memory=False)


def cache_stem(config: Config) -> str:
    source_token = re.sub(r"[^A-Za-z0-9]+", "_", str(config.taq_path))[-48:].strip("_").lower()
    return f"taq_{source_token}_{config.sample_months}m_{config.universe_size}u"


def scan_taq_date_range(config: Config) -> dict:
    cache_path = CACHE_DIR / "taq_date_range.json"
    sources = existing_taq_sources(config.taq_path)
    if not sources:
        raise FileNotFoundError(
            f"No TAQ source found for {config.taq_path}. "
            f"Expected replacement file at {TAQ_INTRADAY_INDICATORS} or legacy ZIP at {TAQ_LEGACY_ZIP}."
        )
    source_signature = [
        {"path": str(source), "bytes": source.stat().st_size, "mtime": source.stat().st_mtime}
        for source in sources
    ]
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("source_signature") == source_signature:
            return cached

    min_date = None
    max_date = None
    rows = 0
    source_metadata = []
    for source in sources:
        member, header = read_taq_header(source)
        schema = taq_schema(header)
        date_column = "DATE" if schema == "legacy_zip_symbol_day" else "date"
        source_rows = 0
        for chunk in iter_taq_csv_chunks(source, [date_column], chunksize=1_000_000):
            dates = pd.to_datetime(chunk[date_column], errors="coerce")
            rows += len(chunk)
            source_rows += len(chunk)
            local_min = dates.min()
            local_max = dates.max()
            if pd.notna(local_min):
                min_date = local_min if min_date is None else min(min_date, local_min)
            if pd.notna(local_max):
                max_date = local_max if max_date is None else max(max_date, local_max)
        source_metadata.append(
            {
                "source_path": str(source),
                "archive_member": member,
                "schema": schema,
                "rows": int(source_rows),
            }
        )

    if min_date is None or max_date is None:
        raise ValueError("Could not determine the TAQ date range.")

    payload = {
        "taq_path": str(config.taq_path),
        "source_signature": source_signature,
        "source_files": source_metadata,
        "rows": int(rows),
        "min_date": str(min_date.date()),
        "max_date": str(max_date.date()),
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_taq_live_bundle(config: Config) -> DataBundle:
    stem = cache_stem(config)
    panel_cache = CACHE_DIR / f"{stem}_panel.csv.gz"
    meta_cache = CACHE_DIR / f"{stem}_metadata.json"
    if panel_cache.exists() and meta_cache.exists():
        panel = pd.read_csv(panel_cache, parse_dates=["date"])
        metadata = json.loads(meta_cache.read_text(encoding="utf-8"))
        return DataBundle(mode="local_real", panel=panel, metadata=metadata)

    date_scan = scan_taq_date_range(config)
    max_date = pd.Timestamp(date_scan["max_date"])
    month_end = max_date.to_period("M").to_timestamp()
    cutoff = month_end - pd.DateOffset(months=config.sample_months - 1)

    frames: list[pd.DataFrame] = []
    for source in existing_taq_sources(config.taq_path):
        member, header = read_taq_header(source)
        schema = taq_schema(header)
        usecols = taq_usecols(header, schema)
        for chunk in iter_taq_csv_chunks(source, usecols, chunksize=250_000):
            normalized = normalize_taq_chunk(chunk, cutoff, config)
            if not normalized.empty:
                frames.append(normalized)

    if not frames:
        raise ValueError("No TAQ rows survived the live-data filters.")

    panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).drop_duplicates(["date", "symbol"], keep="last")
    panel = select_liquid_universe(panel, config)
    panel = add_next_day_fields(panel)
    if panel.empty:
        raise ValueError("The TAQ live panel is empty after next-day alignment.")

    metadata = {
        "mode": "local_real",
        "taq_path": str(config.taq_path),
        "source_files": date_scan["source_files"],
        "sample_months": config.sample_months,
        "universe_size": config.universe_size,
        "sample_start": str(panel["date"].min().date()),
        "sample_end": str(panel["date"].max().date()),
        "n_rows": int(len(panel)),
        "n_symbols": int(panel["symbol"].nunique()),
        "symbols_head": sorted(panel["symbol"].unique())[:10],
        "source_note": "quote-aware TAQ symbol-day panel with spreads, depth, realized spread, price impact, and intraday volatility",
    }

    panel.to_csv(panel_cache, index=False)
    meta_cache.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return DataBundle(mode="local_real", panel=panel, metadata=metadata)


def normalize_taq_chunk(chunk: pd.DataFrame, cutoff: pd.Timestamp, config: Config) -> pd.DataFrame:
    if {"date", "symbol", "QSpreadDollar_TW_m"}.issubset(set(chunk.columns)):
        return normalize_taq_intraday_indicators_chunk(chunk, cutoff, config)

    chunk = chunk.copy()
    chunk["date"] = pd.to_datetime(chunk["DATE"], errors="coerce")
    chunk = chunk.loc[chunk["date"].notna() & (chunk["date"] >= cutoff)].copy()
    if chunk.empty:
        return pd.DataFrame()

    suffix = chunk["SYM_SUFFIX"].fillna("").astype(str).str.strip()
    chunk = chunk.loc[suffix.eq("")].copy()
    if chunk.empty:
        return pd.DataFrame()

    symbol = chunk["symbol"].fillna("").astype(str).str.strip()
    root = chunk["SYM_ROOT"].fillna("").astype(str).str.strip()
    chunk["symbol"] = np.where(symbol.eq(""), root, symbol)

    price_close = first_valid_numeric(chunk, ["mid_before_close", "mid_4pm", "CPrc", "avg_price_m"])
    price_open = first_valid_numeric(chunk, ["mid_after_open", "mid_1pm", "OPrc"])
    price_open = price_open.where(price_open.notna(), price_close)
    quoted_spread_dollar = first_valid_numeric(chunk, ["QuotedSpread_Dollar_tw"])
    quoted_spread_pct = first_valid_numeric(chunk, ["QuotedSpread_Percent_tw"])
    effective_spread_dollar = first_valid_numeric(chunk, ["EffectiveSpread_Dollar_Ave"])
    realized_spread_dollar = first_valid_numeric(chunk, ["DollarRealizedSpread_LR_Ave"])
    price_impact_dollar = first_valid_numeric(chunk, ["DollarPriceImpact_LR_Ave"])
    depth_share = pd.concat(
        [
            pd.to_numeric(chunk["BestOfrDepth_Share_tw"], errors="coerce"),
            pd.to_numeric(chunk["BestBidDepth_Share_tw"], errors="coerce"),
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    depth_dollar = pd.concat(
        [
            pd.to_numeric(chunk["BestOfrDepth_Dollar_tw"], errors="coerce"),
            pd.to_numeric(chunk["BestBidDepth_Dollar_tw"], errors="coerce"),
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    ivol_t = first_valid_numeric(chunk, ["ivol_t"])
    ivol_q = first_valid_numeric(chunk, ["ivol_q"])
    ivol_t = ivol_t.where(ivol_t.notna(), ivol_q)
    imbalance_num = first_valid_numeric(chunk, ["bs_ratio_num"])
    imbalance_vol = first_valid_numeric(chunk, ["bs_ratio_vol"])
    total_trades = first_valid_numeric(chunk, ["total_trade_wrds"])
    total_volume = first_valid_numeric(chunk, ["total_vol_wrds"])
    total_dollar_volume = first_valid_numeric(chunk, ["total_dv_wrds"])

    panel = pd.DataFrame(
        {
            "date": chunk["date"],
            "symbol": chunk["symbol"],
            "price_close": price_close,
            "price_open": price_open,
            "quoted_spread_dollar": quoted_spread_dollar,
            "quoted_spread_pct": quoted_spread_pct,
            "effective_spread_dollar": effective_spread_dollar,
            "realized_spread_dollar": realized_spread_dollar,
            "price_impact_dollar": price_impact_dollar,
            "depth_shares": depth_share,
            "depth_dollar": depth_dollar,
            "ivol_t": ivol_t.abs(),
            "ivol_q": ivol_q.abs(),
            "imbalance_num": imbalance_num,
            "imbalance_vol": imbalance_vol,
            "total_trades": total_trades,
            "total_volume": total_volume,
            "total_dollar_volume": total_dollar_volume,
        }
    )
    panel = panel.replace([np.inf, -np.inf], np.nan)
    required = [
        "date",
        "symbol",
        "price_close",
        "quoted_spread_dollar",
        "quoted_spread_pct",
        "realized_spread_dollar",
        "price_impact_dollar",
        "depth_shares",
        "depth_dollar",
        "ivol_t",
        "imbalance_num",
        "imbalance_vol",
        "total_trades",
        "total_dollar_volume",
    ]
    panel = panel.dropna(subset=required)
    panel = panel.loc[
        (panel["price_close"] >= config.min_price)
        & (panel["total_trades"] >= config.min_trades)
        & (panel["total_dollar_volume"] >= config.min_dollar_volume)
        & (panel["quoted_spread_dollar"] > 0.0)
        & (panel["quoted_spread_pct"] > 0.0)
        & (panel["depth_shares"] > 0.0)
        & (panel["depth_dollar"] > 0.0)
        & (panel["ivol_t"] > 0.0)
    ].copy()
    return panel


def normalize_taq_intraday_indicators_chunk(chunk: pd.DataFrame, cutoff: pd.Timestamp, config: Config) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
    chunk = chunk.loc[chunk["date"].notna() & (chunk["date"] >= cutoff)].copy()
    if chunk.empty:
        return pd.DataFrame()

    chunk["symbol"] = chunk["symbol"].fillna("").astype(str).str.strip()
    chunk = chunk.loc[chunk["symbol"].ne("")].copy()
    if chunk.empty:
        return pd.DataFrame()

    price_close = first_valid_numeric(chunk, ["CPrc", "CPrc2", "Price_4pm", "Price_M", "VWAP_tot"])
    price_open = first_valid_numeric(chunk, ["Price_1pm", "VWAP_tot"])
    price_open = price_open.where(price_open.notna(), price_close)
    quoted_spread_dollar = first_valid_numeric(
        chunk,
        ["QSpreadDollar_TW_m", "QSpreadDollar_EW_m", "ESpreadDollar_Avg1", "ESpreadDollar_Avgi"],
    )
    quoted_spread_pct = first_valid_numeric(
        chunk,
        ["QSpreadPct_TW_m", "QSpreadPct_EW_m", "ESpreadPct_Avg1", "ESpreadPct_Avgi"],
    )
    effective_spread_dollar = first_valid_numeric(chunk, ["ESpreadDollar_Avg1", "ESpreadDollar_Avgi"])
    realized_spread_dollar = first_valid_numeric(chunk, ["RSpreadDollar_Avg1", "RSpreadDollar_Avgi"])
    price_impact_dollar = first_valid_numeric(
        chunk,
        ["PriceImpactDollar_Avg1", "PriceImpactDollar_VW1", "PriceImpactDollar_SW1"],
    )
    depth_share = pd.concat(
        [
            pd.to_numeric(chunk[col], errors="coerce")
            for col in ["TOfrShares_TW_m", "TBidShares_TW_m", "BOfrShares_TW_m", "BBidShares_TW_m"]
            if col in chunk.columns
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    depth_dollar = pd.concat(
        [
            pd.to_numeric(chunk[col], errors="coerce")
            for col in ["TOfrDollar_TW_m", "TBidDollar_TW_m", "BOfrDollar_TW_m", "BBidDollar_TW_m"]
            if col in chunk.columns
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    ivol_t = first_valid_numeric(chunk, ["IVol_t_m", "IVol_t_b"])
    ivol_q = first_valid_numeric(chunk, ["IVol_q_m", "IVol_q_a"])
    ivol_t = ivol_t.where(ivol_t.notna(), ivol_q)
    imbalance_num = signed_ratio(chunk, ["BuyNumTrades_LR1", "BuyNumTrades_TICK"], ["SellNumTrades_LR1", "SellNumTrades_TICK"])
    imbalance_vol = signed_ratio(chunk, ["BuyVol_LR1", "BuyVol_TICK"], ["SellVol_LR1", "SellVol_TICK"])
    total_trades = first_valid_numeric(chunk, ["NumTrades_t", "MFCount"])
    total_volume = first_valid_numeric(chunk, ["SumVolume_t"])
    total_dollar_volume = first_valid_numeric(chunk, ["SumValue_t"])

    panel = pd.DataFrame(
        {
            "date": chunk["date"],
            "symbol": chunk["symbol"],
            "price_close": price_close,
            "price_open": price_open,
            "quoted_spread_dollar": quoted_spread_dollar,
            "quoted_spread_pct": quoted_spread_pct,
            "effective_spread_dollar": effective_spread_dollar,
            "realized_spread_dollar": realized_spread_dollar,
            "price_impact_dollar": price_impact_dollar,
            "depth_shares": depth_share,
            "depth_dollar": depth_dollar,
            "ivol_t": ivol_t.abs(),
            "ivol_q": ivol_q.abs(),
            "imbalance_num": imbalance_num,
            "imbalance_vol": imbalance_vol,
            "total_trades": total_trades,
            "total_volume": total_volume,
            "total_dollar_volume": total_dollar_volume,
        }
    )
    panel = panel.replace([np.inf, -np.inf], np.nan)
    required = [
        "date",
        "symbol",
        "price_close",
        "quoted_spread_dollar",
        "quoted_spread_pct",
        "realized_spread_dollar",
        "price_impact_dollar",
        "depth_shares",
        "depth_dollar",
        "ivol_t",
        "imbalance_num",
        "imbalance_vol",
        "total_trades",
        "total_dollar_volume",
    ]
    panel = panel.dropna(subset=required)
    panel = panel.loc[
        (panel["price_close"] >= config.min_price)
        & (panel["total_trades"] >= config.min_trades)
        & (panel["total_dollar_volume"] >= config.min_dollar_volume)
        & (panel["quoted_spread_dollar"] > 0.0)
        & (panel["quoted_spread_pct"] > 0.0)
        & (panel["depth_shares"] > 0.0)
        & (panel["depth_dollar"] > 0.0)
        & (panel["ivol_t"] > 0.0)
    ].copy()
    return panel


def select_liquid_universe(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
    panel = panel.copy().sort_values(["symbol", "date"])
    panel["month"] = panel["date"].dt.to_period("M")
    panel["trail_dollar_volume"] = (
        panel.groupby("symbol")["total_dollar_volume"].transform(lambda s: s.rolling(21, min_periods=5).mean())
    )
    month_last = panel.groupby(["month", "symbol"], as_index=False).tail(1).copy()
    month_last = month_last.loc[month_last["trail_dollar_volume"].notna()].copy()
    month_last["rank"] = month_last.groupby("month")["trail_dollar_volume"].rank(method="first", ascending=False)
    selected = month_last.loc[month_last["rank"] <= config.universe_size, ["month", "symbol"]].drop_duplicates()
    panel = panel.merge(selected.assign(in_universe=1), on=["month", "symbol"], how="inner")
    panel = panel.drop(columns=["in_universe"])
    panel["obs_per_symbol"] = panel.groupby("symbol")["symbol"].transform("size")
    panel = panel.loc[panel["obs_per_symbol"] >= max(config.min_observations_per_symbol, config.min_training // 2)].copy()
    panel["n_symbols_day"] = panel.groupby("date")["symbol"].transform("nunique")
    panel = panel.loc[panel["n_symbols_day"] >= max(config.min_symbols_per_day, config.universe_size // 3)].copy()
    return panel.drop(columns=["obs_per_symbol", "n_symbols_day"])


def add_next_day_fields(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy().sort_values(["symbol", "date"])
    next_fields = [
        "price_close",
        "quoted_spread_dollar",
        "quoted_spread_pct",
        "realized_spread_dollar",
        "price_impact_dollar",
        "ivol_t",
        "depth_shares",
        "depth_dollar",
    ]
    for column in next_fields:
        panel[f"next_{column}"] = panel.groupby("symbol")[column].shift(-1)
    panel = panel.dropna(
        subset=[
            "next_price_close",
            "next_realized_spread_dollar",
            "next_price_impact_dollar",
            "next_ivol_t",
            "next_depth_dollar",
        ]
    ).copy()
    return panel


def build_synthetic_data_bundle(seed: int) -> DataBundle:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=950)
    symbols = [f"S{idx:03d}" for idx in range(60)]
    market = np.zeros(len(dates))
    for idx in range(1, len(dates)):
        market[idx] = 0.95 * market[idx - 1] + rng.normal(scale=0.25)
        if idx > int(0.60 * len(dates)):
            market[idx] += 0.10

    frames: list[pd.DataFrame] = []
    for symbol in symbols:
        base_price = rng.uniform(18.0, 140.0)
        base_spread_pct = rng.uniform(0.00045, 0.00175)
        base_depth = rng.uniform(3_000.0, 18_000.0)
        base_dv = rng.uniform(8_000_000.0, 65_000_000.0)
        sym_state = 0.0
        rows = []
        for idx, date in enumerate(dates):
            sym_state = 0.82 * sym_state + rng.normal(scale=0.35)
            fragility = max(0.0, 0.55 * market[idx] + 0.45 * abs(sym_state))
            imbalance_vol = float(np.tanh(0.85 * sym_state + 0.30 * market[idx] + rng.normal(scale=0.22)))
            imbalance_num = float(np.tanh(0.70 * sym_state + rng.normal(scale=0.25)))
            ivol_level = max(0.0020, 0.0030 + 0.0025 * fragility + rng.normal(scale=0.0005))
            ivol_t = ivol_level**2
            ivol_q = 0.40 * ivol_t + abs(rng.normal(scale=ivol_t * 0.10))
            quoted_spread_pct = max(0.0002, base_spread_pct * (1.0 + 0.90 * fragility + rng.normal(scale=0.08)))
            quoted_spread_dollar = max(0.002, quoted_spread_pct * base_price)
            effective_spread_dollar = quoted_spread_dollar * max(0.60, 0.95 - 0.10 * fragility + rng.normal(scale=0.03))
            depth_shares = max(300.0, base_depth * math.exp(-0.65 * fragility + rng.normal(scale=0.12)))
            depth_dollar = depth_shares * base_price * 0.5
            regime = 1.0 if idx < int(0.60 * len(dates)) else 0.35
            realized_spread_dollar = max(
                0.001,
                quoted_spread_dollar * (0.55 - 0.20 * fragility * regime + rng.normal(scale=0.04)),
            )
            price_impact_dollar = max(
                0.0,
                quoted_spread_dollar * (0.35 + 0.60 * fragility * regime + rng.normal(scale=0.04)),
            )
            total_dollar_volume = max(5_000_000.0, base_dv * math.exp(-0.20 * fragility + rng.normal(scale=0.15)))
            total_volume = total_dollar_volume / max(base_price, 1.0)
            total_trades = max(200, int(total_volume / rng.uniform(300.0, 700.0) + rng.normal(scale=50.0)))
            ret = rng.normal(scale=0.006) - 0.002 * fragility + 0.0015 * np.sign(imbalance_vol)
            base_price = max(5.0, base_price * (1.0 + ret))
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "price_close": base_price,
                    "price_open": base_price * (1.0 - ret / 2.0),
                    "quoted_spread_dollar": quoted_spread_dollar,
                    "quoted_spread_pct": quoted_spread_pct,
                    "effective_spread_dollar": effective_spread_dollar,
                    "realized_spread_dollar": realized_spread_dollar,
                    "price_impact_dollar": price_impact_dollar,
                    "depth_shares": depth_shares,
                    "depth_dollar": depth_dollar,
                    "ivol_t": ivol_t,
                    "ivol_q": ivol_q,
                    "imbalance_num": imbalance_num,
                    "imbalance_vol": imbalance_vol,
                    "total_trades": total_trades,
                    "total_volume": total_volume,
                    "total_dollar_volume": total_dollar_volume,
                }
            )
        frames.append(pd.DataFrame(rows))

    panel = pd.concat(frames, ignore_index=True)
    panel["month"] = panel["date"].dt.to_period("M")
    panel = add_next_day_fields(panel)
    metadata = {
        "mode": "synthetic",
        "synthetic_contract": "TAQ-like symbol-day market-making panel with quoted spread, realized spread, price impact, intraday volatility, and inventory fragility regimes",
    }
    return DataBundle(mode="synthetic", panel=panel, metadata=metadata)


def load_inputs(config: Config) -> DataBundle:
    if config.mode == "synthetic":
        return build_synthetic_data_bundle(config.seed)
    if config.mode == "local_real":
        return load_taq_live_bundle(config)
    try:
        return load_taq_live_bundle(config)
    except Exception as exc:
        fallback = build_synthetic_data_bundle(config.seed)
        fallback.metadata["fallback_reason"] = str(exc)
        return fallback


def build_decision_calendar(panel: pd.DataFrame) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    cutoff = dates.tz_localize(BUSINESS_TZ, nonexistent="shift_forward", ambiguous="NaT") + pd.Timedelta(hours=16)
    return pd.DataFrame({"decision_date": dates, "cutoff": cutoff}).dropna(subset=["cutoff"]).reset_index(drop=True)


def enrich_panel_with_state(panel: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = panel.copy().sort_values(["symbol", "date"])
    panel["abs_imbalance_vol"] = panel["imbalance_vol"].abs()
    panel["abs_imbalance_num"] = panel["imbalance_num"].abs()
    panel["inv_depth_share"] = 1.0 / np.sqrt(panel["depth_shares"].clip(lower=1.0))
    for raw_col, z_col in STATE_FEATURES.items():
        panel[z_col] = panel.groupby("symbol", group_keys=False)[raw_col].apply(
            lambda s: robust_zscore(s, config.crowding_window, config.crowding_min_obs)
        )
    z_cols = list(STATE_FEATURES.values())
    panel["state"] = panel[z_cols].mean(axis=1)
    panel["market_state"] = panel.groupby("date")["state"].transform("median")
    panel["baseline_capacity_raw"] = np.sqrt(panel["total_dollar_volume"].clip(lower=1.0)) / (
        (panel["quoted_spread_pct"] + 1e-6) * (np.sqrt(panel["ivol_t"].clip(lower=1e-8)) + 1e-6)
    )
    capacity_rank = panel.groupby("date")["baseline_capacity_raw"].rank(method="first", pct=True).fillna(0.0)
    panel["capacity_rank"] = 0.25 + 0.75 * capacity_rank
    panel["baseline_weight"] = panel["capacity_rank"] / panel.groupby("date")["capacity_rank"].transform("sum")
    panel["next_unit_edge"] = (
        panel["next_realized_spread_dollar"]
        - panel["next_price_impact_dollar"]
        - config.vol_risk_penalty * panel["next_price_close"] * np.sqrt(panel["next_ivol_t"].clip(lower=0.0))
    )

    audit = panel[
        [
            "date",
            "symbol",
            "abs_imbalance_vol",
            "abs_imbalance_num",
            "quoted_spread_pct",
            "inv_depth_share",
            "price_impact_dollar",
            "ivol_t",
            "imbalance_vol_z",
            "imbalance_num_z",
            "spread_z",
            "depth_z",
            "impact_z",
            "vol_z",
            "state",
            "market_state",
            "baseline_weight",
            "total_dollar_volume",
            "total_trades",
        ]
    ].rename(
        columns={
            "date": "decision_date",
            "abs_imbalance_vol": "raw_abs_bs_ratio_vol",
            "abs_imbalance_num": "raw_abs_bs_ratio_num",
            "quoted_spread_pct": "raw_quoted_spread_pct",
            "inv_depth_share": "raw_inverse_depth_share",
            "price_impact_dollar": "raw_price_impact_dollar",
            "ivol_t": "raw_ivol_t",
            "state": "composite_z",
        }
    )
    audit["observed_at"] = pd.to_datetime(audit["decision_date"]).dt.tz_localize(BUSINESS_TZ, nonexistent="shift_forward", ambiguous="NaT") + pd.Timedelta(hours=16)
    audit["proxy_name"] = "taq_quote_aware_microstructure_state"
    audit["carried_forward_flag"] = False
    audit["release_delay_flag"] = False
    return panel, audit


def panel_to_matrix(panel: pd.DataFrame, value: str) -> pd.DataFrame:
    return panel.pivot(index="date", columns="symbol", values=value).sort_index()


def build_matrices(panel: pd.DataFrame) -> dict:
    matrices = {
        "baseline_weight": panel_to_matrix(panel, "baseline_weight"),
        "state": panel_to_matrix(panel, "state"),
        "price_close": panel_to_matrix(panel, "price_close"),
        "quoted_spread_pct": panel_to_matrix(panel, "quoted_spread_pct"),
        "quoted_spread_dollar": panel_to_matrix(panel, "quoted_spread_dollar"),
        "depth_dollar": panel_to_matrix(panel, "depth_dollar"),
        "next_realized_spread_dollar": panel_to_matrix(panel, "next_realized_spread_dollar"),
        "next_price_impact_dollar": panel_to_matrix(panel, "next_price_impact_dollar"),
        "next_ivol_t": panel_to_matrix(panel, "next_ivol_t"),
        "next_price_close": panel_to_matrix(panel, "next_price_close"),
    }
    matrices["market_state"] = panel.groupby("date")["market_state"].median().sort_index()
    matrices["medians"] = {
        "price_close": float(panel["price_close"].median()),
        "quoted_spread_pct": float(panel["quoted_spread_pct"].median()),
        "quoted_spread_dollar": float(panel["quoted_spread_dollar"].median()),
        "depth_dollar": float(panel["depth_dollar"].median()),
        "next_ivol_t": float(panel["next_ivol_t"].median()),
    }
    return matrices


def policy_multiplier(state_values: np.ndarray, slope: float, threshold: float, config: Config) -> np.ndarray:
    over = np.maximum(np.asarray(state_values, dtype=float) - threshold, 0.0)
    return np.clip(1.0 - slope * over, config.g_min, config.g_max)


def apply_turnover_cap(prev_dollars: pd.Series, target_dollars: pd.Series, max_turnover_dollars: float) -> tuple[pd.Series, bool, float]:
    delta = (target_dollars - prev_dollars).fillna(0.0)
    turnover = float(delta.abs().sum())
    if turnover <= max_turnover_dollars + 1e-9:
        return target_dollars, False, turnover
    scale = max_turnover_dollars / max(turnover, 1e-9)
    capped = prev_dollars + delta * scale
    realized = float((capped - prev_dollars).abs().sum())
    return capped, True, realized


def compute_strategy_path(
    label: str,
    baseline_weights: pd.DataFrame,
    state: pd.DataFrame,
    selected_params: pd.DataFrame,
    matrices: dict,
    config: Config,
) -> pd.DataFrame:
    symbols = baseline_weights.columns
    prev_dollars = pd.Series(0.0, index=symbols, dtype=float)
    rows = []
    medians = matrices["medians"]
    for date in baseline_weights.index:
        base_row = baseline_weights.loc[date].reindex(symbols).fillna(0.0)
        state_row = state.loc[date].reindex(symbols).fillna(0.0)
        params = selected_params.loc[date] if date in selected_params.index else pd.Series({"selected_slope": 0.5, "selected_threshold": 1.0})
        slope = float(params["selected_slope"])
        threshold = float(params["selected_threshold"])
        if label == "B":
            multipliers = pd.Series(1.0, index=symbols)
        else:
            multipliers = pd.Series(policy_multiplier(state_row.to_numpy(), slope, threshold, config), index=symbols)

        target_weights = (base_row * multipliers).clip(lower=0.0)
        target_dollars_raw = target_weights * config.base_inventory_budget
        target_dollars, turnover_bind, turnover_dollars = apply_turnover_cap(
            prev_dollars, target_dollars_raw, config.base_inventory_budget * config.max_turnover
        )

        price = matrices["price_close"].loc[date].reindex(symbols).fillna(medians["price_close"]).clip(lower=1.0)
        next_realized = matrices["next_realized_spread_dollar"].loc[date].reindex(symbols).fillna(0.0)
        next_impact = matrices["next_price_impact_dollar"].loc[date].reindex(symbols).fillna(0.0)
        next_ivol = matrices["next_ivol_t"].loc[date].reindex(symbols).fillna(medians["next_ivol_t"]).clip(lower=0.0)
        spread_pct = matrices["quoted_spread_pct"].loc[date].reindex(symbols).fillna(medians["quoted_spread_pct"]).clip(lower=1e-6)
        spread_dollar = matrices["quoted_spread_dollar"].loc[date].reindex(symbols).fillna(medians["quoted_spread_dollar"]).clip(lower=1e-6)
        depth_dollar = matrices["depth_dollar"].loc[date].reindex(symbols).fillna(medians["depth_dollar"]).clip(lower=1.0)

        shares = target_dollars / price
        gross_capture = float((shares * next_realized).sum())
        adverse_selection = float((shares * next_impact).sum())
        vol_penalty = float((target_dollars.abs() * config.vol_risk_penalty * np.sqrt(next_ivol)).sum())
        delta_dollars = (target_dollars - prev_dollars).fillna(0.0)
        linear_cost = float((delta_dollars.abs() * config.linear_cost_bps / 10_000.0).sum())
        convex_cost = float(
            (config.quadratic_cost_scale * delta_dollars.abs() * spread_pct * (delta_dollars.abs() / (depth_dollar + 1.0))).sum()
        )
        net_pnl = gross_capture - adverse_selection - vol_penalty - linear_cost - convex_cost
        active = base_row > 0.0
        state_active = state_row.loc[active]
        width_base = float(spread_dollar.loc[active].median()) if active.any() else float(medians["quoted_spread_dollar"])
        width_overlay = float(
            (
                spread_dollar
                * (1.0 + config.quote_width_lambda * np.maximum(state_row - threshold, 0.0))
            ).loc[active].median()
        ) if active.any() else width_base
        inventory_base = float((base_row.loc[active] * config.base_inventory_budget).median()) if active.any() else 0.0
        inventory_overlay = float(target_dollars.loc[active].median()) if active.any() else 0.0
        loss_breach = net_pnl < (-config.breach_loss_fraction * config.base_inventory_budget)
        rows.append(
            {
                "decision_date": date,
                "gross_capture": gross_capture,
                "adverse_selection": adverse_selection,
                "vol_penalty": vol_penalty,
                "linear_cost": linear_cost,
                "convex_cost": convex_cost,
                "net_pnl": net_pnl,
                "net_pnl_scaled": net_pnl / config.base_inventory_budget,
                "turnover_dollars": turnover_dollars,
                "turnover": turnover_dollars / config.base_inventory_budget,
                "turnover_bind_flag": turnover_bind,
                "loss_breach_flag": loss_breach,
                "breach_flag": bool(turnover_bind or loss_breach),
                "avg_multiplier": float(multipliers.loc[active].mean()) if active.any() else 1.0,
                "gross_budget_frac": float(target_dollars.abs().sum() / config.base_inventory_budget),
                "active_symbols": int((target_dollars.abs() > 0.0).sum()),
                "median_state": float(state_active.median()) if not state_active.empty else 0.0,
                "inventory_limit_base": inventory_base,
                "inventory_limit_overlay": inventory_overlay,
                "quote_width_base": width_base,
                "quote_width_overlay": width_overlay,
                "selected_slope": slope,
                "selected_threshold": threshold,
            }
        )
        prev_dollars = target_dollars
    path = pd.DataFrame(rows).set_index("decision_date")
    path["wealth"] = 1.0 + path["net_pnl_scaled"].cumsum()
    return path


def make_constant_params(index: pd.Index, slope: float, threshold: float) -> pd.DataFrame:
    return pd.DataFrame({"selected_slope": slope, "selected_threshold": threshold}, index=index)


def subset_matrices(matrices: dict, dates: pd.Index) -> dict:
    subset = {}
    for key, value in matrices.items():
        if isinstance(value, pd.DataFrame):
            subset[key] = value.reindex(dates)
        else:
            subset[key] = value.reindex(dates) if hasattr(value, "reindex") else value
    return subset


def score_candidate(
    train_dates: pd.Index,
    baseline_weights: pd.DataFrame,
    state: pd.DataFrame,
    matrices: dict,
    slope: float,
    threshold: float,
    config: Config,
) -> dict[str, float]:
    params = make_constant_params(train_dates, slope, threshold)
    path_a = compute_strategy_path("A", baseline_weights.loc[train_dates], state.loc[train_dates], params, matrices, config)
    path_b = compute_strategy_path("B", baseline_weights.loc[train_dates], state.loc[train_dates] * 0.0, params, matrices, config)
    delta = path_a["net_pnl_scaled"].to_numpy() - path_b["net_pnl_scaled"].to_numpy()
    delta_es = expected_shortfall(-path_a["net_pnl_scaled"].to_numpy()) - expected_shortfall(-path_b["net_pnl_scaled"].to_numpy())
    bind_share = float(path_a["turnover_bind_flag"].mean())
    score = certainty_equivalent(delta, config.gamma) - 0.35 * max(delta_es, 0.0) - 0.05 * max(bind_share - 0.25, 0.0)
    return {"score": score, "delta_ce": certainty_equivalent(delta, config.gamma), "delta_es95": delta_es, "bind_share": bind_share}


def select_policy_parameters(
    baseline_weights: pd.DataFrame,
    state: pd.DataFrame,
    matrices: dict,
    config: Config,
) -> pd.DataFrame:
    rows = []
    dates = baseline_weights.index
    current = {"selected_slope": 0.50, "selected_threshold": 1.00, "selection_score": 0.0}
    for idx, date in enumerate(dates):
        if idx < config.min_training:
            rows.append({"decision_date": date, **current})
            continue
        should_refresh = idx == config.min_training or (idx - config.min_training) % config.parameter_refresh_step == 0
        if should_refresh:
            train_dates = dates[max(0, idx - config.training_window) : idx]
            best = None
            for threshold in config.threshold_grid:
                for slope in config.slope_grid:
                    stats = score_candidate(train_dates, baseline_weights, state, subset_matrices(matrices, train_dates), slope, threshold, config)
                    candidate = {"selected_slope": slope, "selected_threshold": threshold, "selection_score": stats["score"]}
                    if best is None or candidate["selection_score"] > best["selection_score"]:
                        best = candidate
            if best is not None:
                current = best
        rows.append({"decision_date": date, **current})
    return pd.DataFrame(rows).set_index("decision_date")


def fit_predictive_snapshots(panel: pd.DataFrame, decision_dates: pd.Index, config: Config) -> pd.DataFrame:
    features = ["state", "quoted_spread_pct", "inv_depth_share", "ivol_t", "abs_imbalance_vol"]
    rows = []
    current_model = None
    current_beta = 0.0
    current_r2 = 0.0
    for idx, date in enumerate(decision_dates):
        if idx >= config.min_training and (
            idx == config.min_training or (idx - config.min_training) % config.parameter_refresh_step == 0
        ):
            train_dates = decision_dates[max(0, idx - config.training_window) : idx]
            train = panel.loc[panel["date"].isin(train_dates), features + ["next_unit_edge"]].dropna()
            if len(train) >= max(500, config.min_training * 5):
                current_model = sm.OLS(train["next_unit_edge"], sm.add_constant(train[features], has_constant="add")).fit()
                current_beta = float(current_model.params.get("state", 0.0))
                current_r2 = float(current_model.rsquared)
        current_rows = panel.loc[panel["date"] == date, features].dropna()
        if current_model is not None and not current_rows.empty:
            pred = current_model.predict(sm.add_constant(current_rows[features], has_constant="add"))
            predicted = float(np.median(pred))
        else:
            predicted = 0.0
        rows.append(
            {
                "decision_date": date,
                "predicted_unit_edge_median": predicted,
                "beta_state": current_beta,
                "model_r2": current_r2,
            }
        )
    return pd.DataFrame(rows).set_index("decision_date")


def combine_strategy_paths(
    path_a: pd.DataFrame,
    path_b: pd.DataFrame,
    predictions: pd.DataFrame,
    selected_params: pd.DataFrame,
    market_state: pd.Series,
) -> pd.DataFrame:
    periods = pd.DataFrame(index=path_a.index)
    for column in ["net_pnl", "net_pnl_scaled", "turnover", "turnover_bind_flag", "breach_flag", "wealth", "gross_budget_frac", "avg_multiplier"]:
        periods[f"{column}_A"] = path_a[column]
        periods[f"{column}_B"] = path_b[column]
    periods["delta_net_pnl"] = periods["net_pnl_A"] - periods["net_pnl_B"]
    periods["delta_net_pnl_scaled"] = periods["net_pnl_scaled_A"] - periods["net_pnl_scaled_B"]
    periods["selected_slope"] = selected_params["selected_slope"].reindex(periods.index)
    periods["selected_threshold"] = selected_params["selected_threshold"].reindex(periods.index)
    periods["predicted_unit_edge_median"] = predictions["predicted_unit_edge_median"].reindex(periods.index)
    periods["beta_state"] = predictions["beta_state"].reindex(periods.index)
    periods["model_r2"] = predictions["model_r2"].reindex(periods.index)
    periods["market_state"] = market_state.reindex(periods.index)
    periods["quote_width_base"] = path_a["quote_width_base"]
    periods["quote_width_overlay"] = path_a["quote_width_overlay"]
    periods["inventory_limit_base"] = path_a["inventory_limit_base"]
    periods["inventory_limit_overlay"] = path_a["inventory_limit_overlay"]
    return periods


def bootstrap_summary(periods: pd.DataFrame, config: Config, seed: int) -> dict:
    use = periods.dropna(subset=["net_pnl_scaled_A", "net_pnl_scaled_B"]).copy()
    rng = np.random.default_rng(seed)
    indices = moving_block_indices(len(use), config.bootstrap_paths, config.bootstrap_block_length, rng)
    totals_a = use["net_pnl_scaled_A"].to_numpy()[indices].sum(axis=1)
    totals_b = use["net_pnl_scaled_B"].to_numpy()[indices].sum(axis=1)
    delta_totals = totals_a - totals_b
    summary = {
        "delta_ce": certainty_equivalent(totals_a, config.gamma) - certainty_equivalent(totals_b, config.gamma),
        "p_win": float(np.mean(delta_totals > 0.0)),
        "delta_es95": expected_shortfall(-totals_a) - expected_shortfall(-totals_b),
        "mean_delta_total": float(delta_totals.mean()),
        "median_delta_total": float(np.median(delta_totals)),
        "paths": int(config.bootstrap_paths),
    }
    return {"summary": summary, "total_delta_paths": delta_totals, "totals_a": totals_a, "totals_b": totals_b}


def build_variant_matrices(
    base_matrices: dict,
    spread_scale: float = 1.0,
    impact_scale: float = 1.0,
    realized_scale: float = 1.0,
    depth_scale: float = 1.0,
    vol_scale: float = 1.0,
) -> dict:
    variant = {}
    for key, value in base_matrices.items():
        if isinstance(value, pd.DataFrame):
            variant[key] = value.copy()
        else:
            variant[key] = value.copy() if hasattr(value, "copy") else value
    variant["quoted_spread_pct"] = variant["quoted_spread_pct"] * spread_scale
    variant["quoted_spread_dollar"] = variant["quoted_spread_dollar"] * spread_scale
    variant["next_price_impact_dollar"] = variant["next_price_impact_dollar"] * impact_scale
    variant["next_realized_spread_dollar"] = variant["next_realized_spread_dollar"] * realized_scale
    variant["depth_dollar"] = (variant["depth_dollar"] * depth_scale).clip(lower=1.0)
    variant["next_ivol_t"] = (variant["next_ivol_t"] * vol_scale).clip(lower=1e-8)
    variant["medians"] = {
        **base_matrices["medians"],
        "quoted_spread_pct": float((base_matrices["quoted_spread_pct"] * spread_scale).stack().median()),
        "quoted_spread_dollar": float((base_matrices["quoted_spread_dollar"] * spread_scale).stack().median()),
        "depth_dollar": float(((base_matrices["depth_dollar"] * depth_scale).clip(lower=1.0)).stack().median()),
        "next_ivol_t": float(((base_matrices["next_ivol_t"] * vol_scale).clip(lower=1e-8)).stack().median()),
    }
    return variant


def apply_variant(
    name: str,
    base_report: dict,
    state_variant: pd.DataFrame,
    matrices_variant: dict,
    config: Config,
) -> dict:
    path_a = compute_strategy_path("A", base_report["matrices"]["baseline_weight"], state_variant, base_report["selected_params"], matrices_variant, config)
    path_b = compute_strategy_path("B", base_report["matrices"]["baseline_weight"], state_variant * 0.0, base_report["selected_params"], matrices_variant, config)
    periods = combine_strategy_paths(path_a, path_b, base_report["predictions"], base_report["selected_params"], base_report["matrices"]["market_state"])
    boot = bootstrap_summary(periods, replace(config, bootstrap_paths=config.stress_bootstrap_paths), config.seed + 100 + len(name))
    return {"path_a": path_a, "path_b": path_b, "periods": periods, "bootstrap": boot}


def select_turnover_matched_placebo(base_report: dict, config: Config) -> dict:
    candidates = []
    base_turnover = float(base_report["path_a"]["turnover"].sum())
    for shift in [21, 42, 63, 84, 126, 189]:
        shifted_state = base_report["matrices"]["state"].shift(shift).bfill().fillna(0.0)
        params = base_report["selected_params"]
        path = compute_strategy_path("P", base_report["matrices"]["baseline_weight"], shifted_state, params, base_report["matrices"], config)
        periods = combine_strategy_paths(path, base_report["path_b"], base_report["predictions"], params, base_report["matrices"]["market_state"])
        reduced = replace(config, bootstrap_paths=min(config.bootstrap_paths, 600))
        boot = bootstrap_summary(periods, reduced, config.seed + shift)
        summary = boot["summary"]
        candidates.append(
            {
                "shift_days": shift,
                "turnover_gap": abs(float(path["turnover"].sum()) - base_turnover),
                "placebo_turnover": float(path["turnover"].sum()),
                "delta_ce": summary["delta_ce"],
                "p_win": summary["p_win"],
                "delta_es95": summary["delta_es95"],
                "selected": False,
                "path": path,
                "bootstrap": boot,
            }
        )
    selected = min(candidates, key=lambda row: row["turnover_gap"])
    selected["selected"] = True
    summary_rows = pd.DataFrame([{k: v for k, v in row.items() if k not in {"path", "bootstrap"}} for row in candidates])
    return {"path": selected["path"], "bootstrap": selected["bootstrap"], "summary_table": summary_rows}


def run_delay_decay(base_report: dict, config: Config) -> pd.DataFrame:
    rows = []
    reduced = replace(config, bootstrap_paths=min(config.bootstrap_paths, 600))
    for lag in [0, 1, 2, 5]:
        delayed_state = base_report["matrices"]["state"].shift(lag).bfill().fillna(0.0)
        path_a = compute_strategy_path("A", base_report["matrices"]["baseline_weight"], delayed_state, base_report["selected_params"], base_report["matrices"], config)
        periods = combine_strategy_paths(path_a, base_report["path_b"], base_report["predictions"], base_report["selected_params"], base_report["matrices"]["market_state"])
        boot = bootstrap_summary(periods, reduced, config.seed + 300 + lag)
        rows.append(
            {
                "extra_lag_days": lag,
                "delta_ce": boot["summary"]["delta_ce"],
                "p_win": boot["summary"]["p_win"],
                "delta_es95": boot["summary"]["delta_es95"],
                "overlay_turnover": float(path_a["turnover"].sum()),
            }
        )
    return pd.DataFrame(rows)


def run_stress_suite(base_report: dict, config: Config) -> pd.DataFrame:
    base_boot = bootstrap_summary(base_report["periods"], replace(config, bootstrap_paths=config.stress_bootstrap_paths), config.seed + 500)
    rows = [
        {
            "stress_name": "base",
            **base_boot["summary"],
            "breach_diff": float(base_report["path_a"]["breach_flag"].mean() - base_report["path_b"]["breach_flag"].mean()),
        }
    ]

    rng = np.random.default_rng(config.seed + 700)
    base_state = base_report["matrices"]["state"]
    market_component = pd.DataFrame(
        np.repeat(base_report["matrices"]["market_state"].to_numpy()[:, None], base_state.shape[1], axis=1),
        index=base_state.index,
        columns=base_state.columns,
    )
    scenarios = {
        "liquidity_freeze": {
            "state": base_state,
            "matrices": build_variant_matrices(base_report["matrices"], spread_scale=1.75, impact_scale=1.60, realized_scale=0.92, depth_scale=0.35, vol_scale=1.30),
            "config": replace(config, linear_cost_bps=config.linear_cost_bps * 2.0, quadratic_cost_scale=config.quadratic_cost_scale * 1.8),
        },
        "volatility_jump": {
            "state": base_state + 0.25 * market_component,
            "matrices": build_variant_matrices(base_report["matrices"], spread_scale=1.15, impact_scale=1.35, realized_scale=0.96, depth_scale=0.75, vol_scale=2.25),
            "config": config,
        },
        "market_wide_fragility": {
            "state": base_state + 0.75 * market_component.abs(),
            "matrices": build_variant_matrices(base_report["matrices"], spread_scale=1.40, impact_scale=1.45, realized_scale=0.95, depth_scale=0.55, vol_scale=1.60),
            "config": config,
        },
        "stale_signal_noise": {
            "state": base_state.shift(2).bfill().fillna(0.0) + pd.DataFrame(
                rng.normal(scale=0.35, size=base_state.shape), index=base_state.index, columns=base_state.columns
            ),
            "matrices": build_variant_matrices(base_report["matrices"], spread_scale=1.10, impact_scale=1.10, realized_scale=0.98, depth_scale=0.95, vol_scale=1.05),
            "config": config,
        },
        "slippage_convexity": {
            "state": base_state,
            "matrices": build_variant_matrices(base_report["matrices"], spread_scale=1.25, impact_scale=1.20, realized_scale=0.98, depth_scale=0.70, vol_scale=1.10),
            "config": replace(config, quadratic_cost_scale=config.quadratic_cost_scale * 2.5),
        },
    }
    for name, spec in scenarios.items():
        result = apply_variant(name, base_report, spec["state"], spec["matrices"], spec["config"])
        rows.append(
            {
                "stress_name": name,
                **result["bootstrap"]["summary"],
                "breach_diff": float(result["path_a"]["breach_flag"].mean() - result["path_b"]["breach_flag"].mean()),
            }
        )
    return pd.DataFrame(rows)


def build_decision_card(
    bundle: DataBundle,
    base_report: dict,
    bootstrap: dict,
    placebo: dict,
    delay_decay: pd.DataFrame,
    stress_summary: pd.DataFrame,
) -> pd.DataFrame:
    summary = bootstrap["summary"]
    placebo_ce = float(placebo["bootstrap"]["summary"]["delta_ce"])
    delay0_ce = float(delay_decay.loc[delay_decay["extra_lag_days"] == 0, "delta_ce"].iloc[0])
    stressed = stress_summary.loc[stress_summary["stress_name"] != "base", "delta_ce"]
    if summary["delta_ce"] > 0.0 and summary["p_win"] > 0.55 and summary["delta_es95"] <= 0.0 and placebo_ce < 0.5 * summary["delta_ce"] and stressed.median() > -0.02:
        recommendation = "Adopt A"
    elif summary["delta_ce"] > -0.02 or (summary["delta_es95"] < 0.0 and summary["p_win"] > 0.45):
        recommendation = "Use only as risk cap / monitor"
    else:
        recommendation = "Keep B"

    row = {
        "mode": bundle.mode,
        "sample_start": str(base_report["panel"]["date"].min().date()),
        "sample_end": str(base_report["panel"]["date"].max().date()),
        "oos_periods": int(len(base_report["periods"])),
        "crowding_sources": "TAQ order-flow imbalance, spreads, depth, and price-impact fragility state",
        "baseline_mode": "liquidity-scaled market-making inventory budget",
        "delta_ce": summary["delta_ce"],
        "p_win": summary["p_win"],
        "delta_es95": summary["delta_es95"],
        "turnover_diff": float(base_report["path_a"]["turnover"].sum() - base_report["path_b"]["turnover"].sum()),
        "breach_diff": float(base_report["path_a"]["breach_flag"].mean() - base_report["path_b"]["breach_flag"].mean()),
        "max_drawdown_diff": max_drawdown(base_report["path_a"]["wealth"]) - max_drawdown(base_report["path_b"]["wealth"]),
        "placebo_delta_ce": placebo_ce,
        "delay0_delta_ce": delay0_ce,
        "selected_slope_median": float(base_report["selected_params"]["selected_slope"].median()),
        "selected_threshold_median": float(base_report["selected_params"]["selected_threshold"].median()),
        "recommendation": recommendation,
    }
    return pd.DataFrame([row])


def run_base_backtest(bundle: DataBundle, config: Config) -> dict:
    panel, audit = enrich_panel_with_state(bundle.panel, config)
    matrices = build_matrices(panel)
    baseline_weights = matrices["baseline_weight"].fillna(0.0)
    state = matrices["state"].fillna(0.0)
    selected_params = select_policy_parameters(baseline_weights, state, matrices, config)
    predictions = fit_predictive_snapshots(panel, baseline_weights.index, config)
    path_b = compute_strategy_path("B", baseline_weights, state * 0.0, selected_params, matrices, config)
    path_a = compute_strategy_path("A", baseline_weights, state, selected_params, matrices, config)
    periods = combine_strategy_paths(path_a, path_b, predictions, selected_params, matrices["market_state"])
    inventory_controls = path_a[["inventory_limit_base", "inventory_limit_overlay", "quote_width_base", "quote_width_overlay"]].copy()
    inventory_controls.index.name = "decision_date"
    return {
        "panel": panel,
        "audit": audit,
        "matrices": matrices,
        "selected_params": selected_params,
        "predictions": predictions,
        "path_a": path_a,
        "path_b": path_b,
        "periods": periods,
        "inventory_controls": inventory_controls,
    }


def write_tables(
    base_report: dict,
    bootstrap: dict,
    decision_card: pd.DataFrame,
    placebo: dict,
    delay_decay: pd.DataFrame,
    stress_summary: pd.DataFrame,
) -> None:
    backtest = base_report["periods"].copy()
    backtest["net_pnl_P"] = placebo["path"]["net_pnl"].reindex(backtest.index)
    backtest["net_pnl_scaled_P"] = placebo["path"]["net_pnl_scaled"].reindex(backtest.index)
    backtest["wealth_P"] = placebo["path"]["wealth"].reindex(backtest.index)
    backtest["turnover_P"] = placebo["path"]["turnover"].reindex(backtest.index)
    backtest.to_csv(TABLE_DIR / "backtest_panel.csv")
    pd.DataFrame([bootstrap["summary"]]).to_csv(TABLE_DIR / "bootstrap_summary.csv", index=False)
    base_report["audit"].to_csv(TABLE_DIR / "crowding_audit.csv", index=False)
    decision_card.to_csv(TABLE_DIR / "decision_card.csv", index=False)
    delay_decay.to_csv(TABLE_DIR / "delay_decay.csv", index=False)
    placebo["summary_table"].to_csv(TABLE_DIR / "placebo_summary.csv", index=False)
    stress_summary.to_csv(TABLE_DIR / "stress_summary.csv", index=False)
    base_report["inventory_controls"].to_csv(TABLE_DIR / "inventory_controls.csv")
    base_report["selected_params"].to_csv(TABLE_DIR / "policy_parameter_history.csv")
    base_report["predictions"].to_csv(TABLE_DIR / "predictive_snapshots.csv")


def mechanism_bins(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel[["state", "next_realized_spread_dollar", "next_price_impact_dollar"]].dropna().copy()
    frame["bin"] = pd.qcut(frame["state"], q=10, labels=False, duplicates="drop")
    grouped = frame.groupby("bin", observed=False)
    return grouped.agg(
        state_mid=("state", "median"),
        realized_spread=("next_realized_spread_dollar", "mean"),
        price_impact=("next_price_impact_dollar", "mean"),
    ).reset_index(drop=True)


def render_figures(base_report: dict, bootstrap: dict, placebo: dict, delay_decay: pd.DataFrame, stress_summary: pd.DataFrame) -> list[dict]:
    figures: list[dict] = []
    periods = base_report["periods"]
    market_state = periods["market_state"]
    crowding_mult = base_report["path_a"]["avg_multiplier"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axes[0].plot(market_state.index, market_state, color="#8f2d56", lw=1.2)
    axes[0].axhline(0.0, color="black", lw=0.7)
    axes[0].set_title("TAQ microstructure fragility state")
    axes[0].set_ylabel("Composite fragility z-score")
    axes[1].plot(crowding_mult.index, crowding_mult, color="#0b6e4f", lw=1.2)
    axes[1].set_title("Median inventory multiplier")
    axes[1].set_ylabel("g(z)")
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["crowding"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 1. TAQ fragility state and the bounded inventory multiplier for the market-making overlay.",
            "paragraph": "This figure shows the live control variable. One-sided flow, wider quotes, thinner depth, and larger price impact raise the TAQ fragility state, and the overlay responds by shrinking inventory budgets rather than pretending to discover a direct queue-level alpha.",
        }
    )

    bins = mechanism_bins(base_report["panel"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(bins["state_mid"], bins["realized_spread"], marker="o", color="#0b6e4f")
    axes[0].set_title("Fragility vs next-day realized spread")
    axes[0].set_xlabel("Fragility state bin")
    axes[0].set_ylabel("Avg realized spread ($)")
    axes[1].plot(bins["state_mid"], bins["price_impact"], marker="o", color="#c75100")
    axes[1].set_title("Fragility vs next-day price impact")
    axes[1].set_xlabel("Fragility state bin")
    axes[1].set_ylabel("Avg price impact ($)")
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["mechanism"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 2. Binned mechanism check: TAQ fragility versus next-day realized spread and next-day price impact.",
            "paragraph": "This is the TAQ-native mechanism check. A useful market-making control state should coincide with weaker spread capture and stronger adverse selection once the market becomes one-sided and depth thins out.",
        }
    )

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(base_report["path_b"].index, base_report["path_b"]["wealth"], label="Strategy B", color="#4c78a8", lw=1.2)
    ax.plot(base_report["path_a"].index, base_report["path_a"]["wealth"], label="Strategy A", color="#0b6e4f", lw=1.4)
    ax.plot(placebo["path"].index, placebo["path"]["wealth"], label="Placebo", color="#8f5fd7", lw=1.2, ls="--")
    ax.set_title("Out-of-sample wealth paths under matched TAQ market-making accounting")
    ax.set_ylabel("Wealth index")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["backtest"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 3. Out-of-sample wealth comparison for Strategy A, Strategy B, and the turnover-matched placebo.",
            "paragraph": "The comparison is still apples-to-apples. The overlay, the baseline, and the placebo all use the same TAQ liquidity budget, the same turnover caps, and the same spread-impact accounting, so any difference comes from the fragility overlay rather than hidden benchmark drift.",
        }
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(bootstrap["total_delta_paths"], bins=40, color="#0b6e4f", alpha=0.75)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_title("Bootstrap distribution of total incremental net P&L")
    ax.set_xlabel("Total delta P&L (scaled): Strategy A minus Strategy B")
    ax.set_ylabel("Bootstrap path count")
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["distribution"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 4. Bootstrap distribution of total incremental net P&L from the TAQ fragility overlay.",
            "paragraph": "The governance object is still a distribution, not a point estimate. This figure shows whether the TAQ-native overlay improves market-making outcomes often enough once spread capture, adverse selection, turnover, and path dependence are propagated through the bootstrap.",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(delay_decay["extra_lag_days"], delay_decay["delta_ce"], marker="o", color="#0b6e4f")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Extra lag (business days)")
    axes[0].set_ylabel("Delta CE")
    axes[0].set_title("Delay-decay of TAQ overlay value")
    axes[1].plot(delay_decay["extra_lag_days"], delay_decay["overlay_turnover"], marker="o", color="#c75100")
    axes[1].set_xlabel("Extra lag (business days)")
    axes[1].set_ylabel("Overlay turnover")
    axes[1].set_title("Turnover under stale TAQ fragility states")
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["delay"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 5. Delay-decay diagnostics for the TAQ fragility overlay.",
            "paragraph": "A legitimate intraday control state should lose value when the state is made stale. If extra delay improved the overlay, the state would be acting like noise or a disguised cost proxy instead of a market-making control signal.",
        }
    )

    stress_plot = stress_summary.set_index("stress_name")[["delta_ce", "p_win", "delta_es95", "breach_diff"]]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    image = ax.imshow(stress_plot.to_numpy(), aspect="auto", cmap="RdYlGn", interpolation="nearest")
    ax.set_xticks(range(stress_plot.shape[1]), stress_plot.columns)
    ax.set_yticks(range(stress_plot.shape[0]), stress_plot.index)
    ax.set_title("Stress scorecard for the TAQ fragility overlay")
    for row in range(stress_plot.shape[0]):
        for col in range(stress_plot.shape[1]):
            ax.text(col, row, f"{stress_plot.iloc[row, col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["stress"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 6. Stress summary for the TAQ fragility overlay across the named market-making failure modes.",
            "paragraph": "This is the real governance scorecard for the HFT-native rewrite. A positive base case is not enough if the overlay falls apart once spreads widen, depth vanishes, volatility jumps, or adverse selection becomes more convex.",
        }
    )

    controls = base_report["inventory_controls"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(controls.index, controls["inventory_limit_base"], label="Base inventory limit", color="#444444")
    axes[0].plot(controls.index, controls["inventory_limit_overlay"], label="Fragility-conditioned", color="#0b6e4f")
    axes[0].set_title("Inventory tolerance")
    axes[0].legend(loc="upper left")
    axes[1].plot(controls.index, controls["quote_width_base"], label="Base quote width", color="#444444")
    axes[1].plot(controls.index, controls["quote_width_overlay"], label="Fragility-conditioned", color="#c75100")
    axes[1].set_title("Quote-width control")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    path = FIG_DIR / FIGURE_FILES["inventory"]
    fig.savefig(path, format="svg")
    plt.close(fig)
    figures.append(
        {
            "filename": path.name,
            "caption": "Figure 7. Inventory and quote-width controls implied by the TAQ fragility overlay.",
            "paragraph": "This is the concrete HFT control output. The TAQ state does not serve as a queue-position forecast; it tells the desk when to tolerate less inventory and when to widen quotes because spread capture is more likely to turn into adverse selection.",
        }
    )
    return figures


def parse_project_rows(markdown: str) -> list[dict]:
    rows = []
    for line in markdown.splitlines():
        if not line.startswith("|"):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) != 12 or not parts[0].isdigit():
            continue
        rows.append({"Ch": int(parts[0]), "Size": parts[1], "Title": parts[2], "P": parts[3], "M": parts[4], "R": parts[5], "Fake": parts[6], "Abst": parts[7], "Edge": parts[8], "AI": parts[9], "Words": int(parts[10]), "Figs": int(parts[11])})
    return rows


def render_project_table(rows: list[dict]) -> str:
    header = [
        "| Ch  | Size         | Title                                                                                    | P   | M   | R   | Fake | Abst | Edge | AI  | Words | Figs |",
        "| --- | ------------ | ---------------------------------------------------------------------------------------- | --- | --- | --- | ---- | ---- | ---- | --- | ----- | ---- |",
    ]
    body = [
        f"| {row['Ch']:<3} | {row['Size']:<12} | {row['Title']:<88} | {row['P']:<3} | {row['M']:<3} | {row['R']:<3} | {row['Fake']:<4} | {row['Abst']:<4} | {row['Edge']:<4} | {row['AI']:<3} | {row['Words']:>5} | {row['Figs']:>4} |"
        for row in rows
    ]
    return "\n".join(header + body)


def parse_summary_names(markdown: str) -> dict[int, str]:
    return {int(ch): name.strip() for ch, name in re.findall(r"^\| (\d+) \| ([^|]+) \|", markdown, flags=re.M)}


def render_summary_table(rows: list[dict], names: dict[int, str]) -> str:
    header = ["| # | Chapter Name | Words | Figs | %Code |", "| --- | --- | --- | --- | --- |"]
    by_chapter: dict[int, list[dict]] = {}
    for row in rows:
        by_chapter.setdefault(row["Ch"], []).append(row)
    lines = []
    total_words = total_figs = code_yes = project_count = 0
    for chapter in sorted(by_chapter):
        items = by_chapter[chapter]
        words = sum(item["Words"] for item in items)
        figs = sum(item["Figs"] for item in items)
        yes = sum(1 for item in items for col in ("P", "M", "R") if item[col] == "Y")
        lines.append(f"| {chapter} | {names.get(chapter, f'Chapter {chapter}')} | {words} | {figs} | {100.0 * yes / (3 * len(items)):.1f}% |")
        total_words += words
        total_figs += figs
        code_yes += yes
        project_count += len(items)
    lines.append(f"| Total | All Chapters | {total_words} | {total_figs} | {100.0 * code_yes / (3 * project_count):.1f}% |")
    return "\n".join(header + lines)


def build_results_markdown(bundle: DataBundle, decision_card: pd.DataFrame, figures: list[dict]) -> str:
    row = decision_card.iloc[0]
    if row["recommendation"] == "Adopt A":
        rationale = "In this run the TAQ-native overlay survives the placebo and the named market-making stresses well enough to count as a genuine inventory and quote-control improvement rather than decorative microstructure monitoring."
    elif row["recommendation"] == "Use only as risk cap / monitor":
        rationale = "The edge is not strong enough for unconditional deployment, but the TAQ fragility state still looks useful as a supervisory risk cap that tightens inventory and quoting when one-sided flow and price impact become dangerous."
    else:
        rationale = "The live evidence is not strong enough to justify additional HFT control complexity, so the correct lesson is that even plausible TAQ fragility overlays still have to survive delay, turnover, and stress before they graduate from monitoring to production."

    mode_sentence = {
        "local_real": "The live-local build uses the quote-aware WRDS Intraday Indicators TAQ symbol-day panel from `Intraday Indicators by WRDS/miwy0bstv3xy8plv.csv.gz` to construct a market-making fragility state from order-flow imbalance, spreads, depth, realized spread, and price impact.[^flow_live_data][^flow_crowding_paper][^flow_liquidity_paper]",
        "synthetic": "The companion code fell back to the fully reproducible synthetic TAQ-like market-making contract, so the figures illustrate the TAQ-native control logic without claiming live TAQ validation.[^flow_live_data][^flow_crowding_paper][^flow_liquidity_paper]",
    }[bundle.mode]

    lines = [
        "###### Results summary (required)",
        "",
        f"{mode_sentence} The out-of-sample window runs from {row['sample_start']} through {row['sample_end']}, and the matched overlay comparison lands at $\\Delta CE={row['delta_ce']:.4f}$, $p_{{win}}={row['p_win']:.1%}$, and $\\Delta ES_{{95\\%}}={row['delta_es95']:.4f}$. The governance recommendation is therefore **{row['recommendation']}**.[^flow_tail_metric][^flow_external_code]",
        "",
        rationale,
        "",
        "**Companion Python harness.** The repo companion script stays close to notebook style even though it is packaged as one audit-friendly Python file. It supports a TAQ-first local real-data path, a synthetic TAQ-like fallback, a turnover-matched placebo, delay-decay diagnostics, a pooled predictive layer, and the named market-making stress suite without requiring queue-level exchange simulation.",
        "",
    ]
    for figure in figures:
        lines.extend([f"![[{figure['filename']}]]", f"*{figure['caption']}*", figure["paragraph"], ""])
    lines.extend(
        [
            "Together these figures support the chapter's revised claim: TAQ-derived flow and positioning states matter here mainly as market-making control variables for inventory tolerance, quote width, and adverse-selection management. If the signal cannot survive placebo tests, stale-state lags, and liquidity stresses, it belongs in monitoring rather than deployment.",
            "",
        ]
    )
    return "\n".join(lines)


def replace_heading_block(markdown: str, start_heading: str, end_heading: str, new_block: str) -> str:
    pattern = re.compile(
        rf"^{re.escape(start_heading)}\n.*?(?=^{re.escape(end_heading)})",
        flags=re.M | re.S,
    )
    if not pattern.search(markdown):
        raise ValueError(f"Could not find block starting at {start_heading!r}.")
    return pattern.sub(lambda _: new_block.rstrip() + "\n\n", markdown)


def build_chapter_rewrites(bundle: DataBundle, decision_card: pd.DataFrame, figures: list[dict]) -> dict[str, str]:
    row = decision_card.iloc[0]
    front_matter = """
This chapter now treats the title literally: the live implementation is a **TAQ-native HFT market-making control study**, not a slow 13F overlay in HFT clothing. The empirical object is a quote-aware symbol-day microstructure state built from order-flow imbalance, quoted spread, quoted depth, realized spread, price impact, and intraday volatility across a liquid universe.

A useful mental model is still a crowded theater, but the exit is now measured with TAQ diagnostics rather than weekly positioning reports: when flow becomes one-sided, depth thins, spreads widen, and short-horizon price impact rises, the desk should carry less inventory and quote more carefully.

> **Scope clarification**
> This implementation is TAQ-native and HFT-relevant, but it is still **not** a full queue-position simulator.
> It operates at the symbol-day / session-control level:
> - how much inventory the desk is willing to run,
> - how wide it should quote,
> - and whether a market-making sleeve should de-risk when microstructure fragility is high.
>
> If you want exchange-level latency or fill-probability modeling, keep this control layer and replace the symbol-day TAQ panel with full order-book and queue-state data.

**Reader contract (explicit).** I assume you are comfortable with microstructure notation, linear regression, simulation-based backtesting, and translating a market-making control policy into P&L accounting. What is **estimated**: the relation between TAQ fragility and next-day spread-capture economics. What is **calibrated**: inventory budget, turnover caps, and the convex depth-sensitive cost layer. What is **robust**: the A/B/placebo accounting identity. What is **fragile**: the stability of the fragility-to-edge mapping when liquidity regimes change.

**Learning objectives.** By the end of the chapter you should be able to:

- build a TAQ-native microstructure fragility state from quote-aware order-flow, spread, depth, and impact measures;
- map that state into inventory and quote-width controls for a matched market-making overlay;
- evaluate the overlay on the **distribution of incremental net spread-capture P&L** rather than a single return coefficient;
- stress the overlay under stale-state, liquidity-freeze, volatility-jump, and convex-slippage scenarios;
- decide whether the control should be deployed, monitored, or rejected using certainty equivalent, tail risk, and breach diagnostics.

***
""".strip()

    abstract = """
##### Abstract
A desk that already runs a liquid-universe market-making sleeve wants to decide whether to add a **TAQ fragility overlay** that cuts inventory budgets and widens quotes when microstructure conditions become one-sided and fragile. The central object is not a return t-stat; it is the **distribution of incremental market-making P&L** from the overlay after spread capture, adverse selection, turnover costs, convex depth-sensitive slippage, and inventory-risk penalties.

We formalize:

- **Strategy B (baseline):** the desk's baseline inventory and quote budget implied by current liquidity capacity.
- **Strategy A (overlay):** the *same* baseline budget, scaled by a bounded function of a TAQ fragility state.

The economic mechanism is microstructure-native. When order flow becomes more one-sided and price impact rises while quoted depth thins out, the desk is more likely to convert quoted spread into adverse selection instead of realized spread capture. The chapter therefore asks a control question: *should the desk run less inventory and quote wider when the TAQ state says the book is fragile?*

**Decision rule:** adopt the overlay only if its certainty equivalent is positive **and** it does not materially worsen tail risk or breach probability under the named market-making stresses.

> [!edge]
> Most weak HFT writeups try to turn every TAQ variable into a direct alpha. The repeatable
> advantage is to treat TAQ microstructure conditions as a **control state for inventory and
> quote aggressiveness**. The desk benefits when it avoids carrying too much inventory exactly
> when spread capture is most likely to turn into adverse selection.

> **Industry practice**
> Professional market-making desks typically do one of two bad things:
> - hold inventory budgets fixed even when depth collapses and impact rises; or
> - respond ad hoc to "bad tape" without a matched baseline, placebo, or stress framework.
>
> The correct practice is to:
> 1. build a quote-aware TAQ fragility state;
> 2. map that state into bounded inventory and quote-width controls;
> 3. compare the overlay against a **matched baseline** and a **turnover-matched placebo**; and
> 4. insist on stress survival before promoting the control from monitoring to deployment.

> [!ai]
> The correct AI role here is constrained and audit-friendly. Use ML or LLM tooling to
> compress heterogeneous TAQ diagnostics into interpretable regime labels, monitor drift in
> the fragility-to-edge mapping, and standardize review notes about abnormal tape behavior.
> Do **not** let a black-box model replace the matched A/B/placebo accounting layer.

***
""".strip()

    where_hft = """
###### Where HFT fits (and where it does not)
In this TAQ-native rewrite, HFT enters directly through the market-making control layer. At each session close, the desk observes:

- a **microstructure fragility state** built from TAQ order-flow imbalance, quoted spread, quoted depth, price impact, and intraday volatility; and
- a **baseline liquidity budget** that says how much inventory the desk would normally carry across the liquid universe.

The clean control mapping is:

$$
\\text{inventory budget}_{i,t}^{(A)} = \\text{inventory budget}_{i,t}^{(B)} \\, g(z_{i,t}),
$$

and the quote control is:

$$
\\text{quote width}_{i,t}^{(A)} = \\text{quote width}_{i,t}^{(B)} \\left[1 + \\lambda_q \\max(0, z_{i,t}-z^\\star)\\right].
$$

This is HFT-relevant because the state is built from TAQ microstructure data, not because it predicts the next microsecond. The claim is narrower and more useful: when the TAQ state says the tape is one-sided and fragile, the desk should carry less inventory and quote less aggressively.
""".strip()

    data_inventory = """
###### Data inventory (required)
The live implementation uses a **quote-aware TAQ symbol-day panel** from the replacement WRDS `Intraday Indicators by WRDS/miwy0bstv3xy8plv.csv.gz` extract. This is not a raw queue-message feed; it is a rich daily/session microstructure panel with the exact objects a market-making control layer cares about.

|Series|TAQ field(s)|Role in the build|Notes|
|---|---|---|---|
|Session date|`DATE`|decision calendar|session-level close-to-next-session control|
|Symbol identifier|`symbol`, `SYM_ROOT`, `SYM_SUFFIX`|liquid-universe construction|live build filters to blank suffix for common shares / standard roots|
|Quoted spread|`QuotedSpread_Dollar_tw`, `QuotedSpread_Percent_tw`|quote aggressiveness and baseline liquidity capacity|wider quotes usually mean less room to scale inventory|
|Quoted depth|`BestOfrDepth_*`, `BestBidDepth_*`|depth-sensitive turnover / slippage cost|thinner depth increases convex cost and fragility|
|Realized spread|`DollarRealizedSpread_LR_Ave`|spread-capture benefit|positive realized spread is what the desk hopes to keep|
|Price impact|`DollarPriceImpact_LR_Ave`|adverse-selection cost|the main "being wrong while holding inventory" penalty|
|Intraday volatility|`ivol_t`, `ivol_q`|inventory-risk penalty and fragility state|more volatile symbols require smaller budgets|
|Order-flow imbalance|`bs_ratio_num`, `bs_ratio_vol`|one-sided flow / crowding state|extreme imbalance is a core TAQ fragility input|
|Trading activity|`total_trade_wrds`, `total_dv_wrds`, `total_vol_wrds`|universe filter and liquidity ranking|used to define the liquid universe and baseline capacity|

The live code filters to a liquid universe, builds a trailing TAQ fragility state per symbol, and evaluates whether that state improves the next-day spread-capture versus adverse-selection trade-off. The synthetic fallback mirrors the same fields so the notebook-style contract stays stable even without local TAQ access.
""".strip()

    results = build_results_markdown(bundle, decision_card, figures)

    limitations = """
###### Model risk & limitations (required)
The first model risk is **aggregation risk**. This TAQ build is quote-aware and HFT-relevant, but it is still a symbol-day control panel rather than a full message-level queue simulator. It can say something useful about inventory budgets, quote width, realized spread, and price impact; it cannot recover queue priority, hidden-liquidity interaction, or venue-routing microdynamics.

The second risk is **selection and survivorship inside the liquid universe**. The code intentionally keeps the liquid subset small and operational, but that means the estimated control is conditioned on where quotes and trades were thick enough to survive the filters. A wider universe or venue-specific study could change the conclusion.

Third, the control can be **self-defeating under feedback**. If many desks shrink inventory and widen quotes at the same fragility threshold, the threshold itself can become a cliff: spreads widen endogenously, depth vanishes faster, and the next unit of de-risking becomes more expensive than the backtest assumed.

Finally, the overlay is still a **decision model**, not a causal proof. Even if TAQ fragility predicts weaker next-day market-making economics, the correct governance posture is still conservative sizing, explicit monitoring, and a willingness to turn the control off when the mechanism stops surviving placebo, delay, and stress diagnostics.
""".strip()

    appendix = """
##### Appendix: Minimal implementation skeleton (swap-friendly)
A practical TAQ-native codebase separates *data loading*, *state construction*, *control policy*, *accounting*, and *reporting* so you can swap the market-making layer without rewriting the chapter.

```text
data/
load_taq_symbol_day_panel(path, filters) -> panel
select_liquid_universe(panel, rules) -> panel_live

state/
compute_fragility_state(panel_live) -> {state, audit}
fit_edge_diagnostics(panel_live, state) -> predictive_snapshots

engine/
build_baseline_inventory_budget(panel_live) -> budget_B
apply_overlay_policy(budget_B, state, params) -> budget_A
price_market_making_pnl(budget, spreads, impact, depth, vol) -> pnl

validation/
run_turnover_matched_placebo(engine_outputs) -> placebo
run_delay_decay(engine_outputs) -> delay_table
run_stress_suite(engine_outputs) -> stress_table

reporting/
render_figures(results) -> svgs
stage_chapter_markdown(chapter_path, figures, results) -> markdown
```
""".strip()

    return {
        "front_matter": front_matter,
        "abstract": abstract,
        "where_hft": where_hft,
        "data_inventory": data_inventory,
        "results": results,
        "limitations": limitations,
        "appendix": appendix,
        "decision_window": f"{row['sample_start']} through {row['sample_end']}",
    }


def stage_chapter_markdown(bundle: DataBundle, decision_card: pd.DataFrame, figures: list[dict]) -> Path | None:
    chapter_path = resolve_chapter_path()
    if chapter_path is None or not chapter_path.exists():
        return None
    chapter_text = chapter_path.read_text(encoding="utf-8")
    rewrites = build_chapter_rewrites(bundle, decision_card, figures)

    front_pattern = re.compile(
        r"(^#### L3 Flow and Positioning-Based Factor Forecasts for High Frequency Trading \(HFT\)\n).*?(?=^##### Abstract)",
        flags=re.M | re.S,
    )
    if not front_pattern.search(chapter_text):
        raise ValueError("Could not find the chapter front matter block.")
    updated = front_pattern.sub(lambda m: m.group(1) + rewrites["front_matter"] + "\n\n", chapter_text)
    updated = replace_heading_block(updated, "##### Abstract", "##### PART I: Theory", rewrites["abstract"])
    updated = replace_heading_block(updated, "###### Where HFT fits (and where it does not)", "###### Notation and timing conventions (required)", rewrites["where_hft"])
    updated = replace_heading_block(updated, "###### Data inventory (required)", "###### Signal construction (practitioner-level details)", rewrites["data_inventory"])
    updated = replace_heading_block(updated, "###### Results summary (required)", "###### Model risk & limitations (required)", rewrites["results"])
    updated = replace_heading_block(updated, "###### Model risk & limitations (required)", "***", rewrites["limitations"] + "\n\n***")
    updated = replace_heading_block(updated, "##### Appendix: Minimal implementation skeleton (swap-friendly)", "##### Exercises (for a master's-level course)", rewrites["appendix"])

    footnotes = {
        "flow_live_data": "The live-local build reads the quote-aware NYSE ICE TAQ symbol-day panel from the replacement WRDS `Intraday Indicators by WRDS/miwy0bstv3xy8plv.csv.gz` extract, filters to a liquid symbol universe, and caches only summary-safe derived symbol-day features and static figures inside the repo example outputs.",
        "flow_crowding_paper": "The control logic keeps the crowded-unwind intuition from Khandani and Lo (2007), but the empirical live state is TAQ-native: realized spread, quoted spread, depth, order-flow imbalance, and price impact are treated as the relevant market-making fragility objects.",
        "flow_liquidity_paper": "The stress design for liquidity freezes and fragility shocks follows the funding-liquidity and market-liquidity interaction emphasized by Brunnermeier and Pedersen (2009), which is why depth-sensitive convex costs are first-class objects in the companion code.",
        "flow_tail_metric": "The tail comparison is framed in the same spirit as Rockafellar and Uryasev (2000): the question is whether the overlay improves expected shortfall after realistic spread, impact, and turnover costs, not whether an average daily edge looks attractive in isolation.",
        "flow_external_code": "The implementation is original to this repo. It uses `statsmodels` for the pooled predictive diagnostics and `matplotlib` / `pandas` / `numpy` for reporting and accounting; no external trading-strategy code was copied into the chapter harness.",
    }
    for key, value in footnotes.items():
        footnote_pattern = re.compile(rf"^\[\^{re.escape(key)}\]:.*$", flags=re.M)
        replacement = f"[^{key}]: {value}"
        if footnote_pattern.search(updated):
            updated = footnote_pattern.sub(replacement, updated)
        else:
            updated = updated.rstrip() + f"\n\n{replacement}\n"

    stage_path = VAULT_STAGE_DIR / "L3_11x_flow_positioning_hft.md"
    stage_path.write_text(updated, encoding="utf-8")
    return stage_path


def stage_checklist_markdown(chapter_stage_path: Path | None) -> Path | None:
    if chapter_stage_path is None or not CHECKLIST_PATH.exists():
        return None
    checklist_text = CHECKLIST_PATH.read_text(encoding="utf-8")
    chapter_text = chapter_stage_path.read_text(encoding="utf-8")
    rows = parse_project_rows(checklist_text)
    target = next(
        (
            row
            for row in rows
            if row["Ch"] == 11
            and row["Size"] == "Supplemental"
            and row["Title"] == "Flow and Positioning-Based Factor Forecasts for High Frequency Trading (HFT)"
        ),
        None,
    )
    if target is None:
        target = {
            "Ch": 11,
            "Size": "Supplemental",
            "Title": "Flow and Positioning-Based Factor Forecasts for High Frequency Trading (HFT)",
            "P": "x",
            "M": "x",
            "R": "x",
            "Fake": "x",
            "Abst": "x",
            "Edge": "x",
            "AI": "x",
            "Words": 0,
            "Figs": 0,
        }
        rows.append(target)
    target.update(
        {
            "P": "Y",
            "M": "x",
            "R": "x",
            "Fake": "Y",
            "Abst": "Y" if re.search(r"^##### Abstract$", chapter_text, flags=re.M) else "x",
            "Edge": "Y" if has_callout(chapter_text, "edge") else "x",
            "AI": "Y" if has_callout(chapter_text, "ai") else "x",
            "Words": count_prose_words(chapter_text),
            "Figs": count_embedded_figures(chapter_text),
        }
    )
    names = parse_summary_names(checklist_text)
    header_match = re.search(
        r"^\| Ch\s+\| Size\s+\| Title\s+\| P\s+\| M\s+\| R\s+\| Fake\s+\| Abst\s+\| Edge\s+\| AI\s+\| Words\s+\| Figs\s+\|\s*$",
        checklist_text,
        flags=re.M,
    )
    if header_match is None:
        raise ValueError("Could not find the checklist project-table header.")
    top_text = checklist_text[: header_match.start()]
    updated = (
        top_text.rstrip()
        + "\n\n"
        + render_project_table(rows)
        + "\n## Chapter Summary\n\n"
        + "`%Code` is chapter-level language coverage: `Y` in the `P`, `M`, and `R` cells divided by total possible language cells for that chapter (`3 x project count`).\n\n"
        + render_summary_table(rows, names)
        + "\n"
    )
    stage_path = VAULT_STAGE_DIR / "L2_Project_Checklist.md"
    stage_path.write_text(updated, encoding="utf-8")
    return stage_path


def write_notes(
    bundle: DataBundle,
    bootstrap: dict,
    decision_card: pd.DataFrame,
    figures: list[dict],
    chapter_stage_path: Path | None,
    checklist_stage_path: Path | None,
) -> None:
    summary = {
        "bundle_mode": bundle.mode,
        "decision_card": decision_card.to_dict(orient="records")[0],
        "bootstrap_summary": bootstrap["summary"],
        "figure_files": [figure["filename"] for figure in figures],
        "chapter_stage_path": str(chapter_stage_path) if chapter_stage_path else None,
        "checklist_stage_path": str(checklist_stage_path) if checklist_stage_path else None,
    }
    (NOTE_DIR / "figure_manifest.json").write_text(json.dumps(figures, indent=2), encoding="utf-8")
    (NOTE_DIR / "source_metadata.json").write_text(json.dumps(bundle.metadata, indent=2), encoding="utf-8")
    (NOTE_DIR / "decision_memo.md").write_text(
        "\n".join(
            [
                "# Flow and Positioning HFT Decision Memo",
                "",
                f"- Mode: `{bundle.mode}`",
                f"- Recommendation: **{decision_card.iloc[0]['recommendation']}**",
                f"- Delta CE: `{decision_card.iloc[0]['delta_ce']:.4f}`",
                f"- p_win: `{decision_card.iloc[0]['p_win']:.1%}`",
                f"- Delta ES95: `{decision_card.iloc[0]['delta_es95']:.4f}`",
                "",
                "The staged markdown and checklist copies in `vault_staging/` are intended to be copied into the Obsidian vault after review.",
                "",
                "```json",
                json.dumps(summary, indent=2),
                "```",
            ]
        ),
        encoding="utf-8",
    )


def summarize_to_console(bundle: DataBundle, decision_card: pd.DataFrame, chapter_stage_path: Path | None, checklist_stage_path: Path | None) -> None:
    row = decision_card.iloc[0]
    print(f"Mode: {bundle.mode}")
    print(f"Recommendation: {row['recommendation']}")
    print(f"Delta CE: {row['delta_ce']:.4f}")
    print(f"p_win: {row['p_win']:.1%}")
    print(f"Delta ES95: {row['delta_es95']:.4f}")
    if chapter_stage_path is not None:
        print(f"Staged chapter markdown: {chapter_stage_path}")
    if checklist_stage_path is not None:
        print(f"Staged checklist markdown: {checklist_stage_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TAQ-native market-making overlay harness for Chapter 11.")
    parser.add_argument("--mode", choices=["auto", "local_real", "synthetic"], default="auto")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--bootstrap-paths", type=int, default=2000)
    parser.add_argument("--stress-bootstrap-paths", type=int, default=500)
    parser.add_argument("--sample-months", type=int, default=36)
    parser.add_argument("--universe-size", type=int, default=50)
    parser.add_argument("--min-training", type=int, default=126)
    parser.add_argument("--training-window", type=int, default=252)
    parser.add_argument("--crowding-window", type=int, default=126)
    parser.add_argument("--crowding-min-obs", type=int, default=26)
    parser.add_argument("--parameter-refresh-step", type=int, default=21)
    parser.add_argument("--min-observations-per-symbol", type=int, default=30)
    parser.add_argument("--min-symbols-per-day", type=int, default=10)
    parser.add_argument("--taq-path", type=Path, default=TAQ_INTRADAY_INDICATORS)
    parser.add_argument("--no-stage-obsidian", action="store_true", default=False)
    args = parser.parse_args()

    config = Config(
        mode=args.mode,
        taq_path=args.taq_path,
        seed=args.seed,
        bootstrap_paths=args.bootstrap_paths,
        stress_bootstrap_paths=args.stress_bootstrap_paths,
        sample_months=args.sample_months,
        universe_size=args.universe_size,
        min_training=args.min_training,
        training_window=args.training_window,
        crowding_window=args.crowding_window,
        crowding_min_obs=args.crowding_min_obs,
        parameter_refresh_step=args.parameter_refresh_step,
        min_observations_per_symbol=args.min_observations_per_symbol,
        min_symbols_per_day=args.min_symbols_per_day,
        stage_obsidian=not args.no_stage_obsidian,
    )
    ensure_dirs(config)
    bundle = load_inputs(config)
    base_report = run_base_backtest(bundle, config)
    bootstrap = bootstrap_summary(base_report["periods"], config, config.seed + 1)
    placebo = select_turnover_matched_placebo(base_report, config)
    delay_decay = run_delay_decay(base_report, config)
    stress_summary = run_stress_suite(base_report, config)
    decision_card = build_decision_card(bundle, base_report, bootstrap, placebo, delay_decay, stress_summary)
    figures = render_figures(base_report, bootstrap, placebo, delay_decay, stress_summary)
    write_tables(base_report, bootstrap, decision_card, placebo, delay_decay, stress_summary)
    chapter_stage_path = stage_chapter_markdown(bundle, decision_card, figures) if config.stage_obsidian else None
    checklist_stage_path = stage_checklist_markdown(chapter_stage_path) if config.stage_obsidian else None
    write_notes(bundle, bootstrap, decision_card, figures, chapter_stage_path, checklist_stage_path)
    summarize_to_console(bundle, decision_card, chapter_stage_path, checklist_stage_path)


if __name__ == "__main__":
    main()
