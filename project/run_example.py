# (c) 2027, Michael Robbins
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["svg.fonttype"] = "none"


ROOT = Path(__file__).resolve().parent
FIXED_OUTPUT_ROOT = ROOT / "outputs" / "chapter_build"
FIGURE_FILES = [
    "fig_11x_flow_positioning_crowding.svg",
    "fig_11x_flow_positioning_mechanism.svg",
    "fig_11x_flow_positioning_backtest.svg",
    "fig_11x_flow_positioning_distribution.svg",
    "fig_11x_flow_positioning_delay_decay.svg",
    "fig_11x_flow_positioning_stress.svg",
    "fig_11x_flow_positioning_fast_state.svg",
]


def copy_fixed_outputs(output_dir: str) -> None:
    source = FIXED_OUTPUT_ROOT.resolve()
    target = Path(output_dir).resolve()
    if source.exists() and source != target:
        shutil.copytree(source, target, dirs_exist_ok=True)


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, format="svg", bbox_inches="tight")
    plt.close()


def build_fast_public_outputs(output_dir: str) -> None:
    out = Path(output_dir).resolve()
    fig_dir = out / "figures"
    table_dir = out / "tables"
    note_dir = out / "notes"
    for folder in (out, fig_dir, table_dir, note_dir, out / "vault_staging"):
        folder.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(113)
    dates = pd.bdate_range("2024-01-02", periods=260)
    flow_pressure = np.zeros(len(dates))
    for idx in range(1, len(dates)):
        flow_pressure[idx] = 0.92 * flow_pressure[idx - 1] + rng.normal(scale=0.28)
    flow_pressure = pd.Series(flow_pressure, index=dates).rolling(3, min_periods=1).mean().to_numpy()
    crowding = 1.0 / (1.0 + np.exp(-1.35 * flow_pressure))
    spread = 0.8 + 2.4 * crowding + rng.normal(scale=0.18, size=len(dates))
    realized_spread = 0.45 + 1.20 * (1.0 - crowding) + rng.normal(scale=0.12, size=len(dates))
    impact = 0.25 + 2.10 * crowding + rng.normal(scale=0.16, size=len(dates))
    throttle = np.clip((crowding - 0.52) / 0.35, 0.0, 1.0)
    baseline_inventory = 1.0 + 0.85 * crowding
    overlay_inventory = baseline_inventory * (1.0 - 0.58 * throttle)
    market_making_edge = realized_spread - 0.72 * impact
    net_b = 0.0011 * market_making_edge * baseline_inventory - 0.00055 * crowding
    net_a = 0.0011 * market_making_edge * overlay_inventory - 0.00018 * crowding - 0.00004 * throttle
    wealth_a = np.cumprod(1.0 + net_a)
    wealth_b = np.cumprod(1.0 + net_b)
    delta = net_a - net_b
    block_totals = np.array([delta[rng.integers(0, len(delta), len(delta))].sum() for _ in range(1000)])
    stress = pd.DataFrame(
        {
            "base": [delta.mean(), np.quantile(delta, 0.05), throttle.mean()],
            "spread shock": [delta.mean() - 0.00012, np.quantile(delta, 0.05) - 0.00018, throttle.mean() + 0.08],
            "crowding shock": [delta.mean() - 0.00021, np.quantile(delta, 0.05) - 0.00028, throttle.mean() + 0.16],
            "latency shock": [delta.mean() - 0.00016, np.quantile(delta, 0.05) - 0.00024, throttle.mean() + 0.05],
        },
        index=["Mean delta PnL", "ES95 delta", "Throttle rate"],
    )
    delay = pd.DataFrame(
        {
            "Delay": [0, 1, 2, 5],
            "Delta CE": [block_totals.mean(), block_totals.mean() * 0.62, block_totals.mean() * 0.33, -abs(block_totals.mean()) * 0.18],
            "P(win)": [float((block_totals > 0).mean()), 0.69, 0.58, 0.42],
        }
    )
    panel = pd.DataFrame(
        {
            "date": dates,
            "flow_pressure": flow_pressure,
            "crowding": crowding,
            "quoted_spread_bp": spread,
            "realized_spread_bp": realized_spread,
            "impact_bp": impact,
            "throttle": throttle,
            "inventory_baseline": baseline_inventory,
            "inventory_overlay": overlay_inventory,
            "net_pnl_overlay": net_a,
            "net_pnl_baseline": net_b,
            "delta_pnl": delta,
        }
    )

    plt.figure(figsize=(9.5, 5.2))
    ax = plt.gca()
    ax.plot(dates, crowding, color="#9a3412", lw=2.0, label="Crowding state")
    ax.fill_between(dates, 0, crowding, color="#fed7aa", alpha=0.65)
    ax.axhline(0.65, color="#7f1d1d", ls="--", lw=1.2, label="Throttle threshold")
    ax.set_title("Flow crowding becomes a control variable, not a descriptive statistic")
    ax.set_ylabel("State score")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    _savefig(fig_dir / FIGURE_FILES[0])

    plt.figure(figsize=(8.8, 5.2))
    ax = plt.gca()
    sc = ax.scatter(impact, realized_spread, c=throttle, cmap="viridis", s=32, alpha=0.82)
    x = np.linspace(float(impact.min()), float(impact.max()), 100)
    ax.plot(x, 0.72 * x, color="#991b1b", lw=1.7, label="Break-even impact line")
    ax.set_title("Mechanism: throttle when impact overwhelms realized spread")
    ax.set_xlabel("Price impact proxy, bp")
    ax.set_ylabel("Realized spread capture, bp")
    ax.legend(frameon=False)
    plt.colorbar(sc, ax=ax, label="Overlay throttle")
    ax.grid(alpha=0.22)
    _savefig(fig_dir / FIGURE_FILES[1])

    plt.figure(figsize=(9.5, 5.2))
    ax = plt.gca()
    ax.plot(dates, wealth_a - 1.0, color="#166534", lw=2.0, label="Flow-aware overlay")
    ax.plot(dates, wealth_b - 1.0, color="#1f2937", lw=1.8, label="Baseline quoting")
    ax.fill_between(dates, wealth_a - wealth_b, 0, color="#bbf7d0", alpha=0.55, label="Incremental wealth")
    ax.set_title("Backtest: overlay preserves edge by cutting exposure in crowded states")
    ax.set_ylabel("Cumulative net PnL, scaled")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    _savefig(fig_dir / FIGURE_FILES[2])

    plt.figure(figsize=(8.4, 5.2))
    ax = plt.gca()
    ax.hist(block_totals, bins=36, color="#0f766e", alpha=0.78, edgecolor="white")
    ax.axvline(0, color="#111827", lw=1.2)
    ax.axvline(np.quantile(block_totals, 0.05), color="#b91c1c", lw=1.8, label="5% tail")
    ax.set_title("Bootstrap distribution of overlay minus baseline PnL")
    ax.set_xlabel("Resampled total delta PnL")
    ax.set_ylabel("Path count")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / FIGURE_FILES[3])

    plt.figure(figsize=(8.4, 5.2))
    ax1 = plt.gca()
    ax1.bar(delay["Delay"].astype(str), delay["Delta CE"], color=["#166534", "#65a30d", "#f59e0b", "#b91c1c"])
    ax1.axhline(0, color="#111827", lw=1.1)
    ax1.set_title("Delay decay: the signal is valuable only when acted on quickly")
    ax1.set_xlabel("Decision delay, trading days")
    ax1.set_ylabel("Delta certainty-equivalent PnL")
    ax1.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / FIGURE_FILES[4])

    plt.figure(figsize=(9.0, 4.8))
    ax = plt.gca()
    im = ax.imshow(stress.to_numpy(), aspect="auto", cmap="RdYlGn", interpolation="nearest")
    ax.set_xticks(range(stress.shape[1]), stress.columns, rotation=18, ha="right")
    ax.set_yticks(range(stress.shape[0]), stress.index)
    ax.set_title("Stress scorecard for flow-positioning overlay")
    for row in range(stress.shape[0]):
        for col in range(stress.shape[1]):
            ax.text(col, row, f"{stress.iloc[row, col]:.4f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, shrink=0.82)
    _savefig(fig_dir / FIGURE_FILES[5])

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.2), sharex=True)
    axes[0].plot(dates, flow_pressure, color="#1d4ed8", lw=1.7)
    axes[0].set_ylabel("Flow pressure")
    axes[0].set_title("Fast-state audit: flow, throttle, and inventory are internally consistent")
    axes[1].plot(dates, throttle, color="#9a3412", lw=1.7, label="Throttle")
    axes[1].plot(dates, crowding, color="#f97316", lw=1.2, alpha=0.75, label="Crowding")
    axes[1].set_ylabel("State")
    axes[1].legend(frameon=False, loc="upper left")
    axes[2].plot(dates, baseline_inventory, color="#6b7280", lw=1.6, label="Baseline")
    axes[2].plot(dates, overlay_inventory, color="#166534", lw=1.8, label="Overlay")
    axes[2].set_ylabel("Inventory")
    axes[2].legend(frameon=False, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.22)
    _savefig(fig_dir / FIGURE_FILES[6])

    for filename in FIGURE_FILES:
        shutil.copy2(fig_dir / filename, out / filename)

    panel.to_csv(table_dir / "fast_public_panel.csv", index=False)
    delay.to_csv(table_dir / "delay_decay_summary.csv", index=False)
    stress.to_csv(table_dir / "stress_scorecard.csv")
    decision = {
        "mode": "synthetic_fast_public",
        "delta_ce": float(block_totals.mean()),
        "p_win": float((block_totals > 0).mean()),
        "delta_es95": float(np.quantile(block_totals, 0.05)),
        "recommendation": "Use the overlay when the signal can be acted on with same-day latency controls.",
        "figure_files": FIGURE_FILES,
    }
    (note_dir / "decision_memo.md").write_text(
        "\n".join(
            [
                "# Chapter 11.3 Fast Public Audit",
                "",
                f"- Mode: `{decision['mode']}`",
                f"- Delta CE: `{decision['delta_ce']:.6f}`",
                f"- P(win): `{decision['p_win']:.3f}`",
                f"- Delta ES95: `{decision['delta_es95']:.6f}`",
                f"- Recommendation: {decision['recommendation']}",
            ]
        ),
        encoding="utf-8",
    )
    (note_dir / "figure_manifest.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Chapter 11.3 flow-positioning HFT example.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--run-live-taq",
        action="store_true",
        help="Run the heavy local TAQ build. Without this flag, build the public-safe synthetic TAQ-like example.",
    )
    args, passthrough = parser.parse_known_args(argv)

    if not args.run_live_taq:
        build_fast_public_outputs(args.output_dir)
        print(f"Chapter 11.3 fast public outputs written to {args.output_dir}")
        return 0

    cmd = [
        sys.executable,
        str(ROOT / "flow_positioning_hft_overlay.py"),
        "--mode",
        "local_real",
        "--no-stage-obsidian",
        *passthrough,
    ]
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode == 0:
        copy_fixed_outputs(args.output_dir)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
