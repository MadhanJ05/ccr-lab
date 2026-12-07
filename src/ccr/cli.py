"""Command line interface: ``python -m ccr <command> --config config/base.yaml``.

Commands
    fetch   download fresh market data into a new snapshot folder (needs internet)
    load    snapshot -> DuckDB tables and data-quality report
    curve   bootstrap the Treasury curve, write repricing tables and the curve figure
    calibrate  derive config/market_params_<date>.yaml (needs the licensed data)
    models  simulate the risk factors, write martingale checks and the fan chart
    products  price the portfolio analytically and on the paths, DV01 tables
    exposure  netting set EE, PFE, EPE, EEPE with and without collateral
    cva     unilateral CVA per counterparty, CS01 and curve-shift sensitivity
    attribution  Euler attribution of EPE, EEPE and CVA to trades, incremental CVA
    assumptions  discounting and valuation assumption study
    sft     securities financing exposure (repo, securities lending), Basel E* benchmark
    saccr   SA-CCR EAD per netting set against 1.4 x EEPE
    fetch-scenario  download the Fed stress scenario into the snapshot (needs internet)
    stress  Fed severely adverse scenario as instantaneous shocks
    ml      surrogate pricers in the exposure engine against full repricing
    backtest  PFE and VaR backtests (needs the licensed data)
    monitor  monitoring report with green, amber and red thresholds (needs the licensed data)
    run     everything that runs offline from the snapshot (load, curve, ...)
"""

from __future__ import annotations

import argparse
import logging
import time

from ccr.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ccr", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("fetch", "download market data into a new snapshot (needs internet)"),
        ("load", "load the snapshot into DuckDB and run data-quality checks"),
        ("curve", "bootstrap the Treasury curve and write curve reports"),
        ("calibrate", "derive the market parameters file (needs the licensed data)"),
        ("models", "simulate the risk factors and run the martingale checks"),
        ("products", "price the portfolio and run the pricing checks"),
        ("exposure", "compute exposure profiles and metrics"),
        ("cva", "compute CVA, CS01 and curve sensitivities"),
        ("attribution", "attribute exposure and CVA to trades; incremental CVA"),
        ("assumptions", "run the discounting and valuation assumption study"),
        ("sft", "securities financing exposure and the Basel E* benchmark"),
        ("saccr", "SA-CCR EAD against 1.4 x EEPE from the simulation"),
        ("fetch-scenario", "download the Fed stress scenario files (needs internet)"),
        ("stress", "Fed severely adverse scenario as instantaneous shocks"),
        ("ml", "surrogate pricers in the exposure engine against full repricing"),
        ("backtest", "PFE and VaR backtests (needs the licensed data)"),
        ("monitor", "monitoring report as of the valuation date (needs the licensed data)"),
        ("run", "run every offline stage from the snapshot"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", default="config/base.yaml", help="path to the YAML config")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(args.config)

    from ccr import pipeline  # imported here so `--help` stays fast

    t0 = time.perf_counter()
    if args.command == "fetch":
        out = pipeline.stage_fetch(cfg)
        print(f"Snapshot written to {out}. Point paths.snapshot in the config at it to use it.")
    elif args.command == "load":
        res = pipeline.stage_load(cfg)
        print(
            f"Loaded snapshot {res.snapshot_date:%Y-%m-%d}: {res.n_raw} raw rows, "
            f"{res.n_clean} clean rows, {len(res.exceptions)} DQ exceptions"
        )
        print(res.summary.to_string(index=False))
    elif args.command == "curve":
        res = pipeline.stage_curve(cfg)
        print(f"Curve on {res.valuation_date:%Y-%m-%d}, {res.curve}")
        print(f"max repricing error: {res.max_abs_error_bp:.2e} bp")
    elif args.command == "calibrate":
        mp = pipeline.stage_calibrate(cfg)
        print(mp.summary().to_string(index=False))
    elif args.command == "models":
        pipeline.stage_models(cfg)
    elif args.command == "products":
        _, table, _ = pipeline.stage_products(cfg)
        cols = ["netting_set", "trade_id", "type", "side", "strike", "pv_t0", "pv_mc", "z_t0"]
        print(table[cols].to_string(index=False))
    elif args.command == "exposure":
        _, summary = pipeline.stage_exposure(cfg)
        print(summary.to_string(index=False))
    elif args.command == "cva":
        table = pipeline.stage_cva(cfg)
        cols = ["netting_set", "basis", "spread_bp", "cva", "cva_se", "cva_bp_of_notional", "cs01"]
        print(table[cols].to_string(index=False))
    elif args.command == "attribution":
        table, inc = pipeline.stage_attribution(cfg)
        cols = ["netting_set", "basis", "trade_id", "epe_share", "eepe_share", "cva_contribution"]
        print(table[cols].to_string(index=False))
        cols = ["trade_id", "netting_set", "basis", "incremental_cva", "marginal_cva"]
        print(inc[cols].to_string(index=False))
    elif args.command == "assumptions":
        table = pipeline.stage_assumptions(cfg)
        cols = ["scenario", "netting_set", "basis", "pv", "eepe", "peak_pfe_97_5", "cva", "pct_cva"]
        print(table[cols].to_string(index=False))
    elif args.command == "sft":
        run = pipeline.stage_sft(cfg)
        cols = ["netting_set", "epe", "eepe", "peak_pfe_97_5", "peak_pfe_99", "e_star"]
        print(run.summary[cols].to_string(index=False))
    elif args.command == "saccr":
        run = pipeline.stage_saccr(cfg)
        cols = ["netting_set", "basis", "rc", "addon", "multiplier", "ead", "ead_imm", "ratio"]
        print(run.summary[cols].to_string(index=False))
    elif args.command == "fetch-scenario":
        out = pipeline.stage_fetch_scenario(cfg)
        print(f"Scenario files in the snapshot; jump-off written to {out}")
    elif args.command == "stress":
        run = pipeline.stage_stress(cfg)
        cols = ["scenario", "netting_set", "basis", "pv", "eepe", "peak_pfe_97_5", "cva", "pct_cva"]
        print(f"worst quarter: {run.worst_quarter}")
        print(run.summary[cols].to_string(index=False))
    elif args.command == "ml":
        run = pipeline.stage_ml(cfg)
        cols = ["netting_set", "basis", "method", "n_train", "ee_error", "pfe_error", "cva_error"]
        print(run.accuracy[cols].to_string(index=False))
        cols = ["netting_set", "method", "n_train", "fit_s", "predict_s", "reprice_s"]
        print(run.timings[cols].to_string(index=False))
    elif args.command == "backtest":
        bt = pipeline.stage_backtest(cfg)
        cols = ["frequency", "portfolio", "n", "expected", "x_hi", "kupiec_p_hi", "zone_hi"]
        print(bt.pfe_summary[cols].to_string(index=False))
        print(bt.var_summary.T.to_string(header=False))
        pipeline.stage_monitoring(cfg, bt.history)
    elif args.command == "monitor":
        rep = pipeline.stage_monitoring(cfg)
        print(rep[["metric", "value", "green", "amber", "status"]].to_string(index=False))
    elif args.command == "run":
        pipeline.stage_all(cfg)
    print(f"[{args.command}] done in {time.perf_counter() - t0:.1f}s")
    return 0
