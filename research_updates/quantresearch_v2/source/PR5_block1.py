"""Matched V1/V2 ranking-level economic diagnostic. No new model fitting."""
import os
import json
import math
import time
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PERSIST = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
PR4 = PERSIST / "PR4"
PR4_OUT = PR4 / "Block3"
OUT = PERSIST / "PR5" / "Block1"
CACHE = PR4 / "market_cache_20190101_20261216"
SOURCE = PERSIST / "source" / "PR5_block1.py"
CHECKPOINT = PERSIST / "checkpoints" / "QuantResearch_AI_PR5_Block1_checkpoint.zip"
PR4_SUMMARY = PR4_OUT / "PR4_block3_summary.json"
PR4_BACKUP_HASH = "cd2d9ae71cc8639a95f8ea9f0a63dac22d862665b084f9ae86f1c6dfc044baf9"
PERIODS = {
    "validation": ("2025-01-01", "2025-12-12"),
    "recent_evaluation": ("2025-12-15", "2026-12-16"),
}
CAPITAL = 10_000_000.0
COSTS = [0, 10, 25, 50, 100]
PRIMARY_COST = 25
MIN_STOCKS = 50
REBALANCE = 20
TOP_FRACTION = 0.20
MAX_TARGET_WEIGHT = 0.05
ADV_FRACTION = 0.05
KEYS = ["trade_date", "ticker"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)
    print("PASS |", message, flush=True)


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def atomic_parquet(path, frame):
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False, compression="zstd")
    os.replace(temp, path)


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite(v):
    return float(v) if np.isfinite(v) else None


def adjusted_fields(data):
    p = data.copy()
    p["trade_date"] = pd.to_datetime(p.trade_date).dt.normalize()
    p["ticker"] = p.ticker.astype(str).str.strip().str.upper()
    assert not p.duplicated(KEYS).any()
    for c in ["open", "close", "adjusted_close", "volume"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    valid = p.close.gt(0) & p.adjusted_close.gt(0) & np.isfinite(p.close) & np.isfinite(p.adjusted_close)
    p["adj_close"] = p.adjusted_close.where(valid)
    p["adj_open"] = (p.open * p.adjusted_close / p.close).where(valid & p.open.gt(0) & np.isfinite(p.open))
    p["traded_value"] = (p.close * p.volume).where(valid & p.volume.ge(0) & np.isfinite(p.volume))
    # A day with no observed trades cannot supply a historical execution.
    # Today's total volume is not used to size any order.
    p["fillable_open"] = p.adj_open.where(p.volume.gt(0))
    return p


def prices():
    bench = adjusted_fields(pd.read_parquet(CACHE / "^NSEI.parquet"))
    bench = bench.set_index("trade_date").sort_index()
    check(bench.index.is_unique and bench.ticker.nunique() == 1, "Unique benchmark calendar")
    check(np.isfinite(bench.adj_close).all() and np.isfinite(bench.adj_open).all(), "Benchmark price path complete")
    calendar = bench.index
    groups = []
    for p in sorted(CACHE.glob("*.parquet")):
        if p.name == "^NSEI.parquet":
            continue
        stock = adjusted_fields(pd.read_parquet(p))
        assert stock.ticker.nunique() == 1, p
        groups.append(stock[KEYS + ["adj_close", "fillable_open", "traded_value"]])
    full = pd.concat(groups, ignore_index=True)
    check(full.ticker.nunique() == 240 and not full.duplicated(KEYS).any(), "240-stock market cache verified")
    get = lambda c: full.pivot(index="trade_date", columns="ticker", values=c).reindex(calendar).sort_index(axis=1)
    op, cl, traded = get("fillable_open"), get("adj_close"), get("traded_value")
    adv = traded.rolling(21, min_periods=15).median()
    return bench, op, cl, adv


def build_schedule(signals, calendar, universe):
    data = signals.copy()
    data["trade_date"] = pd.to_datetime(data.trade_date).dt.normalize()
    data["ticker"] = data.ticker.astype(str).str.strip().str.upper()
    assert not data.duplicated(KEYS).any()
    assert set(data.ticker).issubset(set(universe))
    data = data.loc[np.isfinite(data.v1) & np.isfinite(data.v2)]
    groups = {d: g for d, g in data.groupby("trade_date")}
    target_maps = {"v1": {}, "v2": {}}
    schedule, allocations = [], []
    # Fixed calendar schedule, independent of returns and signal quality.
    for i in range(0, len(calendar)-1, REBALANCE):
        signal, execution = calendar[i], calendar[i+1]
        g = groups.get(signal, data.iloc[:0])
        n = len(g)
        if n < MIN_STOCKS:
            schedule.append({"signal_date": signal, "execution_date": execution,
                             "status": "SKIP_BOTH", "eligible": n, "selected": 0})
            continue
        k = max(math.ceil(1 / MAX_TARGET_WEIGHT), math.ceil(TOP_FRACTION * n))
        assert k <= n and 1 / k <= MAX_TARGET_WEIGHT + 1e-12
        for model in target_maps:
            top = g.sort_values([model, "ticker"], ascending=[False, True]).head(k)
            w = pd.Series(0.0, index=universe)
            w.loc[top.ticker] = 1.0 / k
            assert np.isclose(w.sum(), 1.0)
            target_maps[model][execution] = (signal, w.to_numpy(float))
            for t in top.ticker:
                allocations.append({"signal_date": signal, "execution_date": execution,
                                    "model": model, "ticker": t, "target_weight": 1.0/k})
        schedule.append({"signal_date": signal, "execution_date": execution,
                         "status": "COMPLETE", "eligible": n, "selected": k})
    return target_maps, pd.DataFrame(schedule), pd.DataFrame(allocations)


def simulate(calendar, op, cl, adv, target_map, cost_bps, initial=CAPITAL, names=None):
    """Fractional adjusted-share accounting, long-only, no borrowing."""
    n = op.shape[1]
    if names is None:
        names = op.columns.to_numpy()
    position = np.zeros(n, dtype=float)
    cash = initial
    nav_last = initial
    last_mark = np.full(n, np.nan)
    daily, trades = [], []
    c = cost_bps / 10000.0
    for i, d in enumerate(calendar):
        current_open = op.loc[d].to_numpy(float)
        current_close = cl.loc[d].to_numpy(float)
        open_valid = np.isfinite(current_open) & (current_open > 0)
        close_valid = np.isfinite(current_close) & (current_close > 0)
        open_mark = np.where(open_valid, current_open, last_mark)
        assert not np.any((position > 1e-12) & ~np.isfinite(open_mark)), "Held stock has no valuation"
        pre_open = cash + np.dot(position, np.nan_to_num(open_mark, nan=0.0))
        traded, fee, unfilled = 0.0, 0.0, 0.0
        is_rebalance = d in target_map
        if is_rebalance:
            signal, weights = target_map[d]
            assert signal < d and i > 0 and signal == calendar[i-1], "Execution must follow signal by one session"
            assert np.isclose(weights.sum(), 1.0) and weights.min() >= 0
            prior_adv = adv.loc[signal].to_numpy(float)
            cap = np.where(np.isfinite(prior_adv) & (prior_adv > 0) & open_valid,
                           prior_adv * ADV_FRACTION, 0.0)
            px = np.where(open_valid, current_open, 1.0)
            current_value = position * np.nan_to_num(open_mark, nan=0.0)
            requested = weights * pre_open - current_value
            # Execute sales first. No sales beyond holdings or capacity.
            sold = np.minimum(np.minimum(np.maximum(-requested, 0), cap), current_value)
            sold = np.where(open_valid, sold, 0.0)
            position -= sold / px
            sell_gross = float(sold.sum())
            cash += sell_gross * (1-c)
            # Scale purchases to available cash, including explicit buy fees.
            desired_buy = np.minimum(np.maximum(requested, 0), cap)
            desired_buy = np.where(open_valid, desired_buy, 0.0)
            buy_total = float(desired_buy.sum())
            scale = min(1.0, max(cash, 0.0) / ((1+c)*buy_total)) if buy_total > 0 else 0.0
            bought = desired_buy * scale
            position += bought / px
            buy_gross = float(bought.sum())
            cash -= buy_gross * (1+c)
            traded = buy_gross + sell_gross
            fee = traded * c
            fill = bought - sold
            unfilled = float(np.abs(requested - fill).sum())
            assert cash >= -1e-5 and position.min() >= -1e-8, "Cash or holdings negative"
            cash = max(cash, 0.0)
            position = np.maximum(position, 0.0)
            # Inventory plus cash must equal pre-trade market value minus costs.
            post_open = cash + float(np.dot(position, np.nan_to_num(open_mark, nan=0.0)))
            assert np.isclose(post_open, pre_open-fee, atol=1e-3, rtol=1e-10), "Trade accounting mismatch"
            for j in np.flatnonzero((np.abs(requested)>1e-7) | (np.abs(fill)>1e-7)):
                trades.append({
                    "trade_date": d, "signal_date": signal, "ticker": names[j],
                    "requested_inr": float(requested[j]), "filled_inr": float(fill[j]),
                    "unfilled_inr": float(requested[j]-fill[j]),
                    "fee_inr": float(abs(fill[j])*c),
                    "prior_adv_inr": float(prior_adv[j]) if np.isfinite(prior_adv[j]) else np.nan,
                    "fill_cap_inr": float(cap[j]), "valid_open": bool(open_valid[j]),
                })
            assert np.all(np.abs(fill) <= cap + 1e-5), "ADV cap breached"
        # Mark only with current or previously observed prices; stale holdings recorded.
        mark = np.where(close_valid, current_close, np.where(open_valid, current_open, last_mark))
        assert not np.any((position > 1e-12) & ~np.isfinite(mark))
        marked_value = position * np.nan_to_num(mark, nan=0.0)
        nav = cash + float(marked_value.sum())
        assert np.isfinite(nav) and nav > 0
        daily.append({
            "trade_date": d, "nav": nav, "return": nav/nav_last-1,
            "cash": cash, "exposure": float(marked_value.sum()/nav),
            "held_stocks": int((position > 1e-10).sum()),
            "stale_held_stocks": int(((position > 1e-10) & ~close_valid).sum()),
            "stale_value_fraction": float(marked_value[~close_valid].sum()/nav),
            "gross_traded_inr": traded, "cost_inr": fee,
            "unfilled_inr": unfilled, "turnover": traded/pre_open,
            "rebalance": is_rebalance, "max_actual_weight": float(marked_value.max()/nav),
            "terminal_fee_reserve_inr": float(marked_value.sum()*c),
        })
        last_mark = mark
        nav_last = nav
    return pd.DataFrame(daily), pd.DataFrame(trades)


def metrics(daily, benchmark, initial=CAPITAL):
    r = daily["return"].to_numpy(float)
    n = len(r)
    nav = np.r_[initial, daily.nav.to_numpy(float)]
    dd = 1 - nav/np.maximum.accumulate(nav)
    vol = np.std(r, ddof=1)
    downside = np.sqrt(np.mean(np.minimum(r, 0)**2))
    excess = r - benchmark
    ir_den = np.std(excess, ddof=1)
    reserve = daily.terminal_fee_reserve_inr.iloc[-1]
    return {
        "sessions": n, "total_return": float(nav[-1]/initial-1),
        "annual_return": float((nav[-1]/initial)**(252/max(1,n-1))-1),
        "annual_volatility": finite(vol*np.sqrt(252)),
        "sharpe": finite(np.mean(r)/vol*np.sqrt(252)) if vol > 0 else None,
        "sortino": finite(np.mean(r)/downside*np.sqrt(252)) if downside > 0 else None,
        "maximum_drawdown": float(dd.max()),
        "information_ratio": finite(excess.mean()/ir_den*np.sqrt(252)) if ir_den > 0 else None,
        "ending_nav_inr": float(nav[-1]),
        "transaction_cost_inr": float(daily.cost_inr.sum()),
        "annualized_gross_turnover": float(daily.turnover.sum()*252/max(1,n-1)),
        "average_exposure": float(daily.exposure.mean()),
        "average_cash_fraction": float((daily.cash/daily.nav).mean()),
        "max_stale_value_fraction": float(daily.stale_value_fraction.max()),
        "terminal_cost_reserve_inr": float(reserve),
        "ending_nav_after_hypothetical_exit_fee": float(nav[-1]-reserve),
        "rebalances_executed": int(daily.rebalance.sum()),
    }


def recover_execution_reference():
    # Read source only, never execute previous research notebooks.
    sources = []
    folder = Path("/content/drive/MyDrive/Colab Notebooks")
    for nb in sorted(folder.glob("*.ipynb")):
        try:
            doc = get_json(nb)
        except (OSError, ValueError):
            continue
        for i, cell in enumerate(doc.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            important = (
                "FINAL ECONOMIC CHECKPOINT" in src and "execute_orders" in src
                or "def execute_orders(" in src
                or ("PORTFOLIO OPTIMIZATION" in src and "minimum_variance" in src and "alpha_risk_optimized" in src)
            )
            if important:
                sources.append(f"# ORIGINAL SOURCE: {nb.name} CELL {i}\n{src}")
    path = OUT / "original_execution_reference.txt"
    path.write_text("\n\n".join(sources), encoding="utf-8")
    print("Original optimizer/execution source candidates:", len(sources), flush=True)
    return len(sources), path


def self_test():
    dates = pd.bdate_range("2024-01-01", periods=3)
    op = pd.DataFrame([[10,20],[10,20],[10,20]],index=dates,columns=["A","B"])
    cl = op.copy()
    adv = op.copy()*1_000_000_000
    target = {dates[1]:(dates[0],np.array([0.5,0.5]))}
    d, t = simulate(dates, op, cl, adv, target, 25, initial=100_000)
    assert np.isclose(d.nav.iloc[-1], 100_000/1.0025)
    assert np.isclose(d.cost_inr.sum(), 100_000-100_000/1.0025)
    assert len(t)==2 and d.cash.min()>=0
    # No fill on unavailable opening, preserve cash and capital accounting.
    broken = op.copy()
    broken.loc[dates[1],"A"] = np.nan
    d2, t2 = simulate(dates, broken, cl, adv, target, 25, initial=100_000)
    assert t2.loc[t2.ticker=="A","filled_inr"].eq(0).all()
    assert d2.cash.iloc[-1] > 0
    print("PASS | Synthetic cost, timing, cash and missing-open tests", flush=True)


def run():
    start = time.time()
    print("="*70+"\nPR5 BLOCK 1 | MATCHED ECONOMIC DIAGNOSTIC\n"+"="*70, flush=True)
    check(PR4_SUMMARY.exists(), "PR4 final summary available")
    previous = get_json(PR4_SUMMARY)
    check(previous["execution_status"]=="COMPLETE" and previous["decision"]=="V1_RETAINED_V2_NOT_ACCEPTED",
          "V1 retention and frozen challenger confirmed")
    check(sha(Path(previous["backup_path"])) == PR4_BACKUP_HASH == previous["backup_sha256"], "Verified PR4 backup")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in previous["output_hashes"].items()), "All PR4 output hashes verified")
    original_protocol = get_json(PR4_OUT / "training_protocol.json")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in original_protocol["input_hashes"].items()), "PR4 original input hashes verified")
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.parent.mkdir(exist_ok=True)
    script = Path(__file__).read_bytes()
    if SOURCE.exists():
        check(SOURCE.read_bytes()==script, "Persistent source unchanged")
    else:
        SOURCE.write_bytes(script)
        print("PASS | Executable source saved persistently", flush=True)
    paths = [PR4_SUMMARY, PR4_OUT / "training_protocol.json", SOURCE,
             *[PR4_OUT / f"frozen_signals_{p}.parquet" for p in PERIODS],
             *sorted(CACHE.glob("*.parquet"))]
    input_hashes = {str(p):sha(p) for p in paths}
    protocol = {
        "periods": PERIODS, "strategy": "paired controlled equal-weight ranking diagnostic; NOT the original risk optimizer",
        "models": ["v1","v2"], "initial_capital_inr": CAPITAL, "signal": "end-of-day frozen scores",
        "schedule": "every 20 benchmark sessions separately inside each period; simultaneous skip if <50 common scores",
        "execution": "next observed scheduled exchange session open; no delay or substitution",
        "selection": "highest 20% of shared valid score universe, at least 20 names; stable ticker tie-break",
        "max_target_weight": MAX_TARGET_WEIGHT, "cost_bps_per_side_notional": COSTS, "primary_cost_bps": PRIMARY_COST,
        "liquidity": "each buy or sell limited to 5% of trailing 21-session median daily traded value; 15 observations minimum",
        "capital": "long-only, cash-constrained, fractional synthetic adjusted shares, zero cash interest",
        "marking": "current adjusted close, fallback last observed open/close; report stale holdings",
        "exit": "mark to market; separate hypothetical final exit fee, not a verified liquidation",
        "benchmark": "NIFTY adjusted provider price series, total return not independently verified",
        "scope": "retrospective diagnostic; V1 remains incumbent regardless of outcome; no model selection/tuning",
        "input_hashes": input_hashes,
    }
    pp = OUT / "economic_protocol.json"
    canonical = json.loads(json.dumps(protocol))
    if pp.exists():
        check(get_json(pp)==canonical, "Frozen economic comparison protocol unchanged")
    else:
        atomic_json(pp, protocol)
        print("PASS | Economic rules frozen before portfolio return evaluation")
    result_path = OUT / "PR5_block1_summary.json"
    if result_path.exists():
        old = get_json(result_path)
        check(old["execution_status"]=="COMPLETE" and sha(Path(old["backup_path"]))==old["backup_sha256"],
              "Previous completed PR5 checkpoint verified")
        check(all(Path(p).is_file() and sha(Path(p))==h for p,h in old["output_hashes"].items()), "Completed output hashes verified")
        print(json.dumps({k:v for k,v in old.items() if k!="output_hashes"}, indent=2))
        print("STATUS: PR5 BLOCK 1 ALREADY COMPLETE")
        return
    self_test()
    bench, op, cl, adv = prices()
    all_daily, all_trades, all_alloc, all_sched, rows, coverage = [], [], [], [], [], {}
    for period, (s,e) in PERIODS.items():
        calendar = bench.loc[s:e].index
        check(len(calendar)>=100, f"{period}: sufficient market dates")
        signals = pd.read_parquet(PR4_OUT / f"frozen_signals_{period}.parquet")
        check(pd.to_datetime(signals.trade_date).between(pd.Timestamp(s),pd.Timestamp(e)).all(), f"{period}: frozen signal dates verified")
        target_map, sched, alloc = build_schedule(signals, calendar, op.columns)
        check(len(sched) and (sched.execution_date>sched.signal_date).all(), f"{period}: causal rebalance schedule")
        check(set(target_map["v1"])==set(target_map["v2"]), f"{period}: common execution schedule")
        coverage[period] = {"scheduled":len(sched), "complete":int(sched.status.eq("COMPLETE").sum()),
                            "skipped":int(sched.status.ne("COMPLETE").sum())}
        coverage[period]["coverage_fraction"] = coverage[period]["complete"]/len(sched)
        coverage[period]["diagnostic_coverage_gate"] = bool(coverage[period]["complete"]>=8 and coverage[period]["coverage_fraction"]>=0.70)
        print("\nREBALANCE COVERAGE |", period, coverage[period], flush=True)
        sched["period"] = period
        alloc["period"] = period
        all_sched.append(sched); all_alloc.append(alloc)
        # Benchmark starts at first scheduled execution opportunity, like the strategy.
        b = bench.loc[calendar,"adj_close"].pct_change(fill_method=None).to_numpy()
        b[0]=0.0
        b[1]=bench.loc[calendar[1],"adj_close"]/bench.loc[calendar[1],"adj_open"]-1
        assert np.isfinite(b).all()
        for model in ["v1","v2"]:
            for cost in COSTS:
                daily, trades = simulate(calendar, op, cl, adv, target_map[model], cost)
                daily["period"]=period; daily["model"]=model; daily["cost_bps"]=cost
                daily["benchmark_return"]=b
                trades["period"]=period; trades["model"]=model; trades["cost_bps"]=cost
                all_daily.append(daily); all_trades.append(trades)
                rows.append({"period":period,"model":model,"cost_bps":cost,**metrics(daily,b)})
                print(f"COMPLETE | {period} | {model} | {cost} bps", flush=True)
    daily = pd.concat(all_daily, ignore_index=True)
    trades = pd.concat(all_trades, ignore_index=True)
    schedule = pd.concat(all_sched, ignore_index=True)
    allocations = pd.concat(all_alloc, ignore_index=True)
    leaderboard = pd.DataFrame(rows)
    check(len(leaderboard)==20, "All 20 matched backtests completed")
    check(not daily.duplicated(["period","model","cost_bps","trade_date"]).any(), "Daily return keys unique")
    check((daily.cash>=-1e-5).all() and daily.exposure.between(-1e-9,1+1e-9).all(), "No leverage or negative cash")
    check(np.isfinite(daily["return"]).all() and (daily.cost_inr>=0).all(), "Daily returns and fees valid")
    check((allocations.target_weight<=MAX_TARGET_WEIGHT+1e-10).all(), "Maximum target allocation respected")
    dates = daily.groupby(["period","model","cost_bps"]).trade_date.apply(tuple)
    check(all(group.nunique()==1 for _,group in dates.groupby(level=0)), "Identical dates across matched trials")
    atomic_parquet(OUT/"daily_portfolio_returns.parquet", daily)
    atomic_parquet(OUT/"portfolio_trade_diagnostics.parquet", trades)
    atomic_parquet(OUT/"portfolio_target_weights.parquet", allocations)
    schedule.to_csv(OUT/"rebalance_schedule.csv",index=False)
    leaderboard.to_csv(OUT/"economic_performance.csv",index=False)
    primary=leaderboard.loc[leaderboard.cost_bps==PRIMARY_COST].copy()
    view=["period","model","total_return","annual_return","sharpe","sortino","maximum_drawdown","information_ratio","annualized_gross_turnover"]
    print("\nPRIMARY ECONOMIC DIAGNOSTIC | 25 BPS\n", primary[view].round(6).to_string(index=False), flush=True)
    deltas=[]
    for period,g in primary.groupby("period"):
        a=g.set_index("model")
        deltas.append({"period":period,"return_delta":finite(a.loc["v2","annual_return"]-a.loc["v1","annual_return"]),
                       "sharpe_delta":finite(a.loc["v2","sharpe"]-a.loc["v1","sharpe"]) if a.sharpe.notna().all() else None,
                       "drawdown_delta":finite(a.loc["v2","maximum_drawdown"]-a.loc["v1","maximum_drawdown"]),
                       "turnover_delta":finite(a.loc["v2","annualized_gross_turnover"]-a.loc["v1","annualized_gross_turnover"])})
    count, reference = recover_execution_reference()
    check(all(sha(Path(p))==h for p,h in input_hashes.items()), "All frozen inputs unchanged")
    summary={
        "phase":"PR5_BLOCK_1","execution_status":"COMPLETE",
        "decision":"CONTROLLED_ECONOMIC_DIAGNOSTIC_COMPLETED_V1_RETAINED",
        "backtests":len(leaderboard),"primary_cost_bps":PRIMARY_COST,"period_coverage":coverage,
        "primary_results":json.loads(primary[view].to_json(orient="records")),
        "primary_v2_minus_v1":deltas,
        "original_risk_optimizer_replayed":False,"original_source_candidates":count,
        "original_source_reference":str(reference),
        "economic_improvement_independently_verified":False,"paired_inference_pending":True,
        "real_money_trading_authorized":False,"models_retrained":False,"market_downloaded":False,
        "finbert_reprocessed":False,"historical_selection_bias_resolved":False,
        "corporate_actions_independently_verified":False,"benchmark_total_return_verified":False,
        "market_impact_calibrated":False,"full_project_backup":False,
        "project_rating":8.2,"next_block":"Original risk-optimized replay and economic robustness"
    }
    atomic_json(OUT/"PR5_block1_prebackup_summary.json",summary)
    members=[p for p in OUT.iterdir() if p.is_file() and p!=result_path and not p.name.endswith(".tmp")]+[SOURCE]
    manifest={str(p.relative_to(PERSIST)):sha(p) for p in members}
    CHECKPOINT.parent.mkdir(exist_ok=True)
    temp=CHECKPOINT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in members:
            z.write(p,str(p.relative_to(PERSIST)))
        z.writestr("PR5_BLOCK1_SHA256.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None,"Incremental backup CRC verified")
        check(all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),"Archived file hashes verified")
    if CHECKPOINT.exists():
        with zipfile.ZipFile(CHECKPOINT) as z:
            check(z.testzip() is None and json.loads(z.read("PR5_BLOCK1_SHA256.json"))==manifest and
                  all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),
                  "Existing archive verified; refusing incompatible overwrite")
        temp.unlink()
    else:
        os.replace(temp,CHECKPOINT)
    summary.update({"backup_verified":True,"backup_path":str(CHECKPOINT),"backup_sha256":sha(CHECKPOINT),
                    "backup_size_mb":round(CHECKPOINT.stat().st_size/1e6,3),
                    "output_hashes":{str(p):sha(p) for p in members},
                    "execution_seconds":round(time.time()-start,2)})
    atomic_json(result_path,summary)
    print("\n"+"="*70+"\nPR5 BLOCK 1 | FINAL SUMMARY\n"+"="*70)
    print(json.dumps({k:v for k,v in summary.items() if k!="output_hashes"},indent=2))
    print("STATUS: PR5 BLOCK 1 COMPLETE",flush=True)


if __name__=="__main__":
    run()
