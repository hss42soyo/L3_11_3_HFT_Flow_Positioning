# Flow and Positioning HFT Decision Memo

- Mode: `local_real`
- Recommendation: **Keep B**
- Delta CE: `-0.3168`
- p_win: `0.0%`
- Delta ES95: `0.4206`

The staged markdown and checklist copies in `vault_staging/` are intended to be copied into the Obsidian vault after review.

```json
{
  "bundle_mode": "local_real",
  "decision_card": {
    "mode": "local_real",
    "sample_start": "2026-03-02",
    "sample_end": "2026-06-29",
    "oos_periods": 83,
    "crowding_sources": "TAQ order-flow imbalance, spreads, depth, and price-impact fragility state",
    "baseline_mode": "liquidity-scaled market-making inventory budget",
    "delta_ce": -0.3167695224228271,
    "p_win": 0.0,
    "delta_es95": 0.42058121795454495,
    "turnover_diff": 1.3796006103523482,
    "breach_diff": 0.0,
    "max_drawdown_diff": -0.20110733131123526,
    "placebo_delta_ce": -0.041963250065961244,
    "delay0_delta_ce": -0.34799560952314623,
    "selected_slope_median": 0.25,
    "selected_threshold_median": 1.5,
    "recommendation": "Keep B"
  },
  "bootstrap_summary": {
    "delta_ce": -0.3167695224228271,
    "p_win": 0.0,
    "delta_es95": 0.42058121795454495,
    "mean_delta_total": -0.19556534521527022,
    "median_delta_total": -0.18765171499044042,
    "paths": 2000
  },
  "figure_files": [
    "fig_11x_flow_positioning_crowding.svg",
    "fig_11x_flow_positioning_mechanism.svg",
    "fig_11x_flow_positioning_backtest.svg",
    "fig_11x_flow_positioning_distribution.svg",
    "fig_11x_flow_positioning_delay_decay.svg",
    "fig_11x_flow_positioning_stress.svg",
    "fig_11x_flow_positioning_fast_state.svg"
  ],
  "chapter_stage_path": null,
  "checklist_stage_path": null
}
```