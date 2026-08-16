# (c) 2027, Michael Robbins
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parent / "flow_positioning_hft_overlay.py"
SPEC = importlib.util.spec_from_file_location("flow_positioning_hft_overlay", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_synthetic_smoke() -> None:
    scratch_root = Path.cwd() / "_tmp_flow_positioning_hft_smoke"
    output_root = scratch_root / "chapter_build"
    MODULE.OUTPUT_ROOT = output_root
    MODULE.TABLE_DIR = output_root / "tables"
    MODULE.FIG_DIR = output_root / "figures"
    MODULE.NOTE_DIR = output_root / "notes"
    MODULE.VAULT_STAGE_DIR = output_root / "vault_staging"
    MODULE.CACHE_DIR = output_root / "cache"
    config = MODULE.Config(
        mode="synthetic",
        seed=5,
        gamma=6.0,
        bootstrap_paths=40,
        stress_bootstrap_paths=20,
        min_training=40,
        training_window=80,
        crowding_window=40,
        crowding_min_obs=10,
        parameter_refresh_step=10,
        output_root=output_root,
        stage_obsidian=False,
    )
    try:
        MODULE.ensure_dirs(config)
        bundle = MODULE.load_inputs(config)
        keep_dates = sorted(bundle.panel["date"].unique())[:260]
        keep_symbols = sorted(bundle.panel["symbol"].unique())[:25]
        bundle.panel = bundle.panel.loc[
            bundle.panel["date"].isin(keep_dates) & bundle.panel["symbol"].isin(keep_symbols)
        ].copy()
        assert bundle.mode == "synthetic"

        base_report = MODULE.run_base_backtest(bundle, config)
        bootstrap = MODULE.bootstrap_summary(base_report["periods"], config, config.seed + 1)
        placebo = MODULE.select_turnover_matched_placebo(base_report, config)
        delay_decay = MODULE.run_delay_decay(base_report, config)
        stress_summary = MODULE.run_stress_suite(base_report, config)
        decision_card = MODULE.build_decision_card(bundle, base_report, bootstrap, placebo, delay_decay, stress_summary)
        figures = MODULE.render_figures(base_report, bootstrap, placebo, delay_decay, stress_summary)

        MODULE.write_tables(base_report, bootstrap, decision_card, placebo, delay_decay, stress_summary)
        MODULE.write_notes(bundle, bootstrap, decision_card, figures, None, None)

        assert not base_report["periods"].empty
        assert decision_card.iloc[0]["recommendation"] in {"Adopt A", "Keep B", "Use only as risk cap / monitor"}
        assert len(figures) == 7
        assert (MODULE.TABLE_DIR / "decision_card.csv").exists()
        assert (MODULE.TABLE_DIR / "inventory_controls.csv").exists()
        assert (MODULE.FIG_DIR / MODULE.FIGURE_FILES["backtest"]).exists()
        assert (MODULE.NOTE_DIR / "decision_memo.md").exists()
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)
