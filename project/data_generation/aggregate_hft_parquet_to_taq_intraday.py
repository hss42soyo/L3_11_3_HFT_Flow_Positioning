"""
Aggregate local Quote/Trade parquet partitions into the symbol-day schema
accepted by project/flow_positioning_hft_overlay.py.

The output is a csv.gz with WRDS-Intraday-Indicators-like column names.
It is not a licensed WRDS Intraday Indicators file; it is a compatible
local proxy built from the existing TAQ quote/trade parquet metrics.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_QUOTE_ROOT = Path(r"E:\Data_HFT\Quote_1_parquet_metrics")
DEFAULT_TRADE_ROOT = Path(r"E:\Data_HFT\Trade_1_parquet_metrics")
DEFAULT_OUTPUT = Path(
    r"E:\Data_HFT\Flow_Positioning_HFT_Input\Intraday Indicators by WRDS\data.csv.gz"
)

REGULAR_SESSION_START = "09:30:00"
REGULAR_SESSION_END = "16:00:00"
BAR_FREQ = "1min"
MARKOUT_HORIZON = "1min"

OUTPUT_COLUMNS = [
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


def discover_partitions(root: Path) -> set[tuple[str, str]]:
    partitions: set[tuple[str, str]] = set()
    for symbol_dir in root.glob("symbol=*"):
        if not symbol_dir.is_dir():
            continue
        symbol = symbol_dir.name.split("=", 1)[1]
        for date_dir in symbol_dir.glob("date=*"):
            if date_dir.is_dir():
                date = date_dir.name.split("=", 1)[1]
                partitions.add((symbol, date))
    return partitions


def choose_partitions(
    quote_root: Path,
    trade_root: Path,
    symbols: list[str] | None,
    start_date: str | None,
    end_date: str | None,
    max_days: int | None,
) -> list[tuple[str, str]]:
    common = sorted(
        discover_partitions(quote_root) & discover_partitions(trade_root),
        key=lambda item: (item[1], item[0]),
    )
    if symbols:
        allowed = set(symbols)
        common = [item for item in common if item[0] in allowed]
    if start_date:
        common = [item for item in common if item[1] >= start_date]
    if end_date:
        common = [item for item in common if item[1] <= end_date]
    if max_days is not None:
        keep_dates = set(sorted({date for _, date in common})[:max_days])
        common = [item for item in common if item[1] in keep_dates]
    return common


def read_partition(root: Path, symbol: str, trading_date: str, columns: list[str]) -> pd.DataFrame:
    path = root / f"symbol={symbol}" / f"date={trading_date}"
    if not path.exists():
        return pd.DataFrame()
    files = sorted(path.glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = []
    for file in files:
        try:
            frames.append(pd.read_parquet(file, columns=columns))
        except Exception:
            frame = pd.read_parquet(file)
            frames.append(frame[[column for column in columns if column in frame.columns]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def session_filter(frame: pd.DataFrame, trading_date: str) -> pd.Series:
    start = pd.Timestamp(f"{trading_date} {REGULAR_SESSION_START}")
    end = pd.Timestamp(f"{trading_date} {REGULAR_SESSION_END}")
    timestamp = pd.to_datetime(frame["timestamp"], errors="coerce")
    return timestamp.notna() & timestamp.ge(start) & timestamp.lt(end)


def prepare_quotes(quotes: pd.DataFrame, trading_date: str) -> pd.DataFrame:
    if quotes.empty or "timestamp" not in quotes.columns:
        return pd.DataFrame()
    q = quotes.copy()
    q["timestamp"] = pd.to_datetime(q["timestamp"], errors="coerce")
    for column in ["BID", "ASK", "BIDSIZ", "ASKSIZ", "midquote", "quoted_spread", "relative_spread"]:
        if column in q.columns:
            q[column] = numeric(q, column)
    if "is_valid_quote" in q.columns:
        valid = q["is_valid_quote"].fillna(False).astype(bool)
    else:
        valid = q["BID"].gt(0) & q["ASK"].gt(0) & q["ASK"].ge(q["BID"]) & q["BIDSIZ"].gt(0) & q["ASKSIZ"].gt(0)
    valid &= session_filter(q, trading_date)
    valid &= q["midquote"].gt(0) & q["quoted_spread"].gt(0) & q["relative_spread"].gt(0)
    q = q.loc[valid].copy()
    if q.empty:
        return q
    q["bid_dollar"] = q["BID"] * q["BIDSIZ"]
    q["ask_dollar"] = q["ASK"] * q["ASKSIZ"]
    q = q.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["timestamp", "midquote", "quoted_spread", "relative_spread", "BIDSIZ", "ASKSIZ", "bid_dollar", "ask_dollar"]
    )
    sort_columns = ["timestamp"] + (["QU_SEQNUM"] if "QU_SEQNUM" in q.columns else [])
    return q.sort_values(sort_columns, kind="stable")


def quote_bars(quotes: pd.DataFrame, trading_date: str) -> pd.DataFrame:
    if quotes.empty:
        return pd.DataFrame()
    q = quotes.copy()
    q["bar_time"] = q["timestamp"].dt.floor(BAR_FREQ)
    columns = [
        "midquote",
        "quoted_spread",
        "relative_spread",
        "BIDSIZ",
        "ASKSIZ",
        "bid_dollar",
        "ask_dollar",
    ]
    bars = q.groupby("bar_time", sort=True)[columns].last()
    start = pd.Timestamp(f"{trading_date} {REGULAR_SESSION_START}")
    end = pd.Timestamp(f"{trading_date} {REGULAR_SESSION_END}") - pd.Timedelta(BAR_FREQ)
    index = pd.date_range(start=start, end=end, freq=BAR_FREQ)
    bars = bars.reindex(index).ffill()
    bars.index.name = "bar_time"
    return bars.reset_index()


def trade_sign_quote_tick_rule(trades: pd.DataFrame) -> pd.Series:
    price = numeric(trades, "PRICE")
    mid_before = numeric(trades, "mid_before")
    quote_sign = pd.Series(
        np.where(price > mid_before, 1.0, np.where(price < mid_before, -1.0, 0.0)),
        index=trades.index,
        dtype="float64",
    )
    tick_sign = np.sign(price.diff()).replace(0.0, np.nan).ffill().fillna(0.0)
    out = quote_sign.where(quote_sign != 0.0, tick_sign)
    return out.where(price.notna() & mid_before.notna(), 0.0).astype("int8")


def prepare_trades(trades: pd.DataFrame, quotes: pd.DataFrame, trading_date: str) -> pd.DataFrame:
    if trades.empty or quotes.empty or "timestamp" not in trades.columns:
        return pd.DataFrame()
    t = trades.copy()
    t["timestamp"] = pd.to_datetime(t["timestamp"], errors="coerce")
    t["PRICE"] = numeric(t, "PRICE")
    t["SIZE"] = numeric(t, "SIZE")
    if "is_valid_trade" in t.columns:
        valid = t["is_valid_trade"].fillna(False).astype(bool)
    else:
        valid = t["PRICE"].gt(0) & t["SIZE"].gt(0)
    valid &= session_filter(t, trading_date)
    t = t.loc[valid].dropna(subset=["timestamp", "PRICE", "SIZE"]).copy()
    if t.empty:
        return t
    sort_columns = ["timestamp"] + (["TR_SEQNUM"] if "TR_SEQNUM" in t.columns else [])
    t = t.sort_values(sort_columns, kind="stable")
    q = quotes[["timestamp", "midquote"]].dropna().sort_values("timestamp", kind="stable")
    t = pd.merge_asof(
        t,
        q.rename(columns={"midquote": "mid_before"}),
        on="timestamp",
        direction="backward",
        allow_exact_matches=True,
        tolerance=pd.Timedelta("60s"),
    )
    future = q.rename(columns={"timestamp": "future_time", "midquote": "mid_after"}).copy()
    t["target_time"] = t["timestamp"] + pd.Timedelta(MARKOUT_HORIZON)
    t = pd.merge_asof(
        t.sort_values("target_time", kind="stable"),
        future,
        left_on="target_time",
        right_on="future_time",
        direction="forward",
        allow_exact_matches=True,
        tolerance=pd.Timedelta("5min"),
    ).sort_values(sort_columns, kind="stable")
    t = t.dropna(subset=["mid_before", "mid_after"]).copy()
    if t.empty:
        return t
    t["trade_sign"] = trade_sign_quote_tick_rule(t)
    t["effective_spread"] = 2.0 * t["trade_sign"] * (t["PRICE"] - t["mid_before"])
    t["realized_spread"] = 2.0 * t["trade_sign"] * (t["PRICE"] - t["mid_after"])
    t["price_impact"] = 2.0 * t["trade_sign"] * (t["mid_after"] - t["mid_before"])
    t["signed_volume"] = t["trade_sign"] * t["SIZE"]
    t["dollar_value"] = t["PRICE"] * t["SIZE"]
    return t.replace([np.inf, -np.inf], np.nan)


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce")
    mask = values.notna() & weights.notna() & weights.gt(0)
    if not mask.any():
        return float("nan")
    return float(np.average(values.loc[mask], weights=weights.loc[mask]))


def price_at_or_before(bars: pd.DataFrame, trading_date: str, time_text: str) -> float:
    if bars.empty:
        return float("nan")
    cutoff = pd.Timestamp(f"{trading_date} {time_text}")
    use = bars.loc[bars["bar_time"].le(cutoff), "midquote"].dropna()
    return float(use.iloc[-1]) if not use.empty else float("nan")


def aggregate_symbol_day(
    quote_root: Path,
    trade_root: Path,
    symbol: str,
    trading_date: str,
) -> dict | None:
    quote_columns = [
        "timestamp",
        "BID",
        "ASK",
        "BIDSIZ",
        "ASKSIZ",
        "midquote",
        "quoted_spread",
        "relative_spread",
        "is_valid_quote",
        "QU_SEQNUM",
    ]
    trade_columns = ["timestamp", "PRICE", "SIZE", "is_valid_trade", "TR_SEQNUM"]
    quotes = prepare_quotes(read_partition(quote_root, symbol, trading_date, quote_columns), trading_date)
    bars = quote_bars(quotes, trading_date)
    if quotes.empty or bars.empty:
        return None
    trades = prepare_trades(read_partition(trade_root, symbol, trading_date, trade_columns), quotes, trading_date)
    if trades.empty:
        return None

    buy = trades["trade_sign"].gt(0)
    sell = trades["trade_sign"].lt(0)
    returns = bars["midquote"].dropna().pct_change()
    quote_log_returns = np.log(bars["midquote"].dropna()).diff()
    sum_volume = float(trades["SIZE"].sum())
    sum_value = float(trades["dollar_value"].sum())
    vwap = sum_value / sum_volume if sum_volume > 0 else float("nan")

    row = {
        "date": trading_date,
        "symbol": symbol,
        "Price_1pm": price_at_or_before(bars, trading_date, "13:00:00"),
        "Price_4pm": float(bars["midquote"].dropna().iloc[-1]),
        "Price_M": float(bars["midquote"].mean()),
        "CPrc": float(bars["midquote"].dropna().iloc[-1]),
        "CPrc2": float(bars["midquote"].dropna().iloc[-1]),
        "VWAP_tot": vwap,
        "QSpreadDollar_TW_m": float(bars["quoted_spread"].mean()),
        "QSpreadDollar_EW_m": float(quotes["quoted_spread"].mean()),
        "QSpreadPct_TW_m": float(bars["relative_spread"].mean()),
        "QSpreadPct_EW_m": float(quotes["relative_spread"].mean()),
        "TOfrDollar_TW_m": float(bars["ask_dollar"].mean()),
        "TBidDollar_TW_m": float(bars["bid_dollar"].mean()),
        "BOfrDollar_TW_m": float(quotes["ask_dollar"].mean()),
        "BBidDollar_TW_m": float(quotes["bid_dollar"].mean()),
        "TOfrShares_TW_m": float(bars["ASKSIZ"].mean()),
        "TBidShares_TW_m": float(bars["BIDSIZ"].mean()),
        "BOfrShares_TW_m": float(quotes["ASKSIZ"].mean()),
        "BBidShares_TW_m": float(quotes["BIDSIZ"].mean()),
        "ESpreadDollar_Avg1": float(trades["effective_spread"].mean()),
        "ESpreadDollar_Avgi": weighted_mean(trades["effective_spread"], trades["SIZE"]),
        "RSpreadDollar_Avg1": float(trades["realized_spread"].mean()),
        "RSpreadDollar_Avgi": weighted_mean(trades["realized_spread"], trades["SIZE"]),
        "PriceImpactDollar_Avg1": float(trades["price_impact"].mean()),
        "PriceImpactDollar_VW1": weighted_mean(trades["price_impact"], trades["SIZE"]),
        "PriceImpactDollar_SW1": weighted_mean(trades["price_impact"], trades["dollar_value"]),
        "IVol_t_b": float(returns.std(ddof=0)),
        "IVol_t_m": float(returns.std(ddof=0)),
        "IVol_q_m": float(quote_log_returns.std(ddof=0)),
        "IVol_q_a": float(quote_log_returns.std(ddof=0)),
        "BuyNumTrades_LR1": int(buy.sum()),
        "SellNumTrades_LR1": int(sell.sum()),
        "BuyVol_LR1": float(trades.loc[buy, "SIZE"].sum()),
        "SellVol_LR1": float(trades.loc[sell, "SIZE"].sum()),
        "BuyDollar_LR1": float(trades.loc[buy, "dollar_value"].sum()),
        "SellDollar_LR1": float(trades.loc[sell, "dollar_value"].sum()),
        "BuyNumTrades_TICK": int(buy.sum()),
        "SellNumTrades_TICK": int(sell.sum()),
        "BuyVol_TICK": float(trades.loc[buy, "SIZE"].sum()),
        "SellVol_TICK": float(trades.loc[sell, "SIZE"].sum()),
        "NumTrades_t": int(len(trades)),
        "MFCount": int(len(trades)),
        "SumVolume_t": sum_volume,
        "SumValue_t": sum_value,
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate local HFT parquet partitions into flow_positioning_hft_overlay input.")
    parser.add_argument("--quote-root", type=Path, default=DEFAULT_QUOTE_ROOT)
    parser.add_argument("--trade-root", type=Path, default=DEFAULT_TRADE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--max-days", type=int, default=None)
    args = parser.parse_args()

    partitions = choose_partitions(
        quote_root=args.quote_root,
        trade_root=args.trade_root,
        symbols=args.symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        max_days=args.max_days,
    )
    if not partitions:
        raise RuntimeError("No common quote/trade partitions matched the requested filters.")

    rows = []
    skipped = []
    for idx, (symbol, trading_date) in enumerate(partitions, start=1):
        try:
            row = aggregate_symbol_day(args.quote_root, args.trade_root, symbol, trading_date)
            if row is None:
                skipped.append({"symbol": symbol, "date": trading_date, "reason": "empty quote/trade aggregate"})
                print(f"[{idx}/{len(partitions)}] SKIP {symbol} {trading_date}")
                continue
            rows.append(row)
            print(f"[{idx}/{len(partitions)}] OK   {symbol} {trading_date}")
        except Exception as exc:
            skipped.append({"symbol": symbol, "date": trading_date, "reason": repr(exc)})
            print(f"[{idx}/{len(partitions)}] FAIL {symbol} {trading_date}: {exc}")

    if not rows:
        raise RuntimeError("No symbol-day rows were created.")

    output = pd.DataFrame(rows)
    for column in OUTPUT_COLUMNS:
        if column not in output.columns:
            output[column] = np.nan
    output = output[OUTPUT_COLUMNS].sort_values(["date", "symbol"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8", newline="") as handle:
        output.to_csv(handle, index=False)

    if skipped:
        skip_path = args.output.with_suffix(args.output.suffix + ".skipped.csv")
        pd.DataFrame(skipped).to_csv(skip_path, index=False)
        print(f"Skipped partition log: {skip_path}")

    print(f"Wrote {len(output):,} symbol-day rows to {args.output}")
    print("Use it with:")
    print(f"  python project\\flow_positioning_hft_overlay.py --mode local_real --taq-path \"{args.output}\" --no-stage-obsidian")


if __name__ == "__main__":
    main()
