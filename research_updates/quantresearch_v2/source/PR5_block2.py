"""Exact original portfolio optimizer and close-execution replay for frozen V1/V2."""
import ast
import re
import os
import time
import json
import math
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import cvxpy as cp
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

PERSIST = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
PR4 = PERSIST / "PR4"
B1 = PERSIST / "PR5/Block1"
OUT = PERSIST / "PR5/Block2"
SOURCE = PERSIST / "source/PR5_block2.py"
REF = B1 / "original_execution_reference.txt"
CACHE = PR4 / "market_cache_20190101_20261216"
CHECKPOINT = PERSIST / "checkpoints/QuantResearch_AI_PR5_Final_checkpoint.zip"
EXPECTED_REF = "0177acd331587d73a2d1e09919d4884967a1422217a1852a17003d28f03dec2e"
EXPECTED_B1_BACKUP = "03f3dbc245b4cd08658aa000bc9678fef2ceb0ca07beaaa2d04b33ee93ea8bd0"
PERIODS = {"validation": ("2025-01-01","2025-12-12"),
           "recent_evaluation": ("2025-12-15","2026-12-16")}
HORIZON = 20
LOOKBACK, MIN_HISTORY, REBALANCE = 126, 100, 20
MAX_WEIGHT, MIN_STOCKS, TOP_FRACTION = 0.05, 20, 0.20
RISK_AVERSION, ALPHA_SCALE, MAX_PARTICIPATION = 5.0, 0.05, 0.05
INITIAL_CAPITAL, TRADING_DAYS, RISK_FREE_RATE = 10_000_000, 252, 0.0
COSTS, PRIMARY_COST = [0,10,25,50,100], 25
STRATEGIES = ["v1_risk", "v2_risk", "v1_equal", "v2_equal"]
SEED = 42


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(condition,message):
    if not bool(condition):
        raise AssertionError(message)
    print("PASS |",message,flush=True)


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def atomic_pq(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    data.to_parquet(temp,index=False,compression="zstd")
    os.replace(temp,path)


def finite(x):
    return float(x) if np.isfinite(x) else None


def recover_original():
    check(sha(REF)==EXPECTED_REF,"Original execution reference SHA256 verified")
    source=REF.read_text(encoding="utf-8")
    required={
        "Untitled0.ipynb CELL 103":["capped_normalize","valid_weights","optimize_weights"],
        "Untitled0.ipynb CELL 104":["execute_orders","run_backtest","performance_metrics"]
    }
    functions={}
    for segment in re.split(r"(?m)^# ORIGINAL SOURCE: ",source):
        if not segment.strip():
            continue
        header,code=segment.split("\n",1)
        header=header.strip()
        if header not in required:
            continue
        tree=ast.parse(code)
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in required[header]:
                functions[node.name]=ast.get_source_segment(code,node)
    names=[n for group in required.values() for n in group]
    check(set(functions)==set(names),"All six original functions recovered exactly")
    module="\n\n".join(functions[name] for name in names)+"\n"
    saved=OUT/"original_optimizer_execution_functions.py"
    if saved.exists():
        check(saved.read_text(encoding="utf-8")==module,"Recovered function source unchanged")
    else:
        saved.write_text(module,encoding="utf-8")
    # Execute only the six inspected function definitions, not prior notebook cells.
    env={"np":np,"pd":pd,"cp":cp,"MAX_WEIGHT":MAX_WEIGHT,"RISK_AVERSION":RISK_AVERSION,
         "MAX_PARTICIPATION":MAX_PARTICIPATION,"INITIAL_CAPITAL":INITIAL_CAPITAL,
         "TRADING_DAYS":TRADING_DAYS,"RISK_FREE_RATE":RISK_FREE_RATE}
    exec(compile(module,str(saved),"exec"),env)
    check(env["valid_weights"](env["capped_normalize"](np.arange(1,51),MAX_WEIGHT)),
          "Original capped allocation synthetic test")
    weights,solver=env["optimize_weights"](np.eye(25)*0.04)
    check(weights is not None and np.max(np.abs(weights-1/25))<0.001,"Original optimizer synthetic test")
    result=env["execute_orders"](np.zeros(20),1_000_000,np.ones(20)/20,
                                 np.ones(20,dtype=bool),np.ones(20)*1_000_000,0.0025)
    check(np.isclose(result[0].sum()+result[1]+result[4],1_000_000),"Original self-financing synthetic test")
    blocked=env["execute_orders"](np.zeros(20),1_000_000,np.ones(20)/20,
                                 np.zeros(20,dtype=bool),np.ones(20)*1_000_000,0.0025)
    check(blocked[0].sum()==0 and blocked[1]==1_000_000,"Original nonexecutable order test")
    return env, {name:hashlib.sha256(functions[name].encode()).hexdigest() for name in names}


def market_inputs():
    benchmark=pd.read_parquet(CACHE/"^NSEI.parquet")
    benchmark["trade_date"]=pd.to_datetime(benchmark.trade_date).dt.normalize()
    benchmark=benchmark.set_index("trade_date").sort_index()
    check(benchmark.index.is_unique,"Unique benchmark sessions")
    bp=pd.to_numeric(benchmark.adjusted_close,errors="coerce")
    check(bp.gt(0).all() and np.isfinite(bp).all(),"Benchmark adjusted-close path valid")
    benchmark["benchmark_return"]=bp.pct_change(fill_method=None)
    calendar=benchmark.index
    prices,closes,volumes,returns=[],[],[],[]
    names=set()
    for path in sorted(CACHE.glob("*.parquet")):
        if path.name=="^NSEI.parquet":
            continue
        f=pd.read_parquet(path)
        f["trade_date"]=pd.to_datetime(f.trade_date).dt.normalize()
        assert f.trade_date.is_unique and f.ticker.nunique()==1
        ticker=str(f.ticker.iloc[0]).upper().strip()
        assert ticker not in names
        names.add(ticker)
        f=f.set_index("trade_date").sort_index().reindex(calendar)
        adj=pd.to_numeric(f.adjusted_close,errors="coerce")
        raw=pd.to_numeric(f.close,errors="coerce")
        vol=pd.to_numeric(f.volume,errors="coerce")
        observed=adj.gt(0)&raw.gt(0)&vol.ge(0)&np.isfinite(adj)&np.isfinite(raw)&np.isfinite(vol)
        p=adj.where(observed)
        prices.append(p.rename(ticker))
        closes.append(raw.where(observed).rename(ticker))
        volumes.append(vol.where(observed).rename(ticker))
        returns.append(p.pct_change(fill_method=None).rename(ticker))
    check(len(names)==240,"Original comparison universe preserved")
    p=pd.concat(prices,axis=1).sort_index(axis=1)
    raw=pd.concat(closes,axis=1).reindex(columns=p.columns)
    volume=pd.concat(volumes,axis=1).reindex(columns=p.columns)
    ret=pd.concat(returns,axis=1).reindex(columns=p.columns)
    # Exact original close-based accounting and prior-session liquidity.
    valuation=p.ffill()
    liquidity=(raw*volume).rolling(21,min_periods=15).median().shift(1)
    check(p.shape==valuation.shape==volume.shape==liquidity.shape==ret.shape,"Execution matrices aligned")
    return benchmark,p,valuation,volume,liquidity,ret


def construct(period,benchmark,p,returns,env):
    start,end=PERIODS[period]
    cal=benchmark.loc[start:end].index
    ticker_positions={t:i for i,t in enumerate(p.columns)}
    signals=pd.read_parquet(PR4/"Block3"/f"frozen_signals_{period}.parquet")
    signals["trade_date"]=pd.to_datetime(signals.trade_date).dt.normalize()
    signals["ticker"]=signals.ticker.astype(str).str.strip().str.upper()
    check(signals.trade_date.between(start,end).all() and not signals.duplicated(["trade_date","ticker"]).any(),
          f"{period}: causal frozen score keys verified")
    signals=signals.loc[np.isfinite(signals.v1)&np.isfinite(signals.v2)]
    groups={d:g for d,g in signals.groupby("trade_date")}
    maps={(HORIZON,strategy):{} for strategy in STRATEGIES}
    records,allocations=[],[]
    for step in range(0,len(cal)-1,REBALANCE):
        date,execution=cal[step],cal[step+1]
        group=groups.get(date,signals.iloc[:0])
        # Exact original 126-session sample and common-stock history gate.
        history=returns.loc[:date].tail(LOOKBACK)
        assert history.empty or history.index.max()<=date
        valid=history.columns[history.notna().sum().ge(MIN_HISTORY)]
        group=group.loc[group.ticker.isin(valid)]
        if len(group)<MIN_STOCKS:
            records.append(dict(period=period,signal_date=date,execution_date=execution,status="INSUFFICIENT_STOCKS",eligible=len(group),selected=0))
            continue
        n_select=max(MIN_STOCKS,int(np.ceil(len(group)*TOP_FRACTION)))
        pending={}
        failed=False
        for model in ["v1","v2"]:
            selected=group.sort_values([model,"ticker"],ascending=[False,True]).head(n_select)
            assets=selected.ticker.tolist()
            common=history[assets].dropna()
            if len(common)<MIN_HISTORY:
                failed=True
                break
            with threadpool_limits(limits=2):
                cov=LedoitWolf().fit(common.to_numpy(float)).covariance_*TRADING_DAYS
                cov=(cov+cov.T)/2
                eigenvalues,eigenvectors=np.linalg.eigh(cov)
                cov=eigenvectors@np.diag(np.maximum(eigenvalues,1e-10))@eigenvectors.T
            alpha=selected[model].rank(pct=True,method="average").to_numpy(float)
            alpha=ALPHA_SCALE*(alpha-alpha.mean())
            risk,solver=env["optimize_weights"](cov,alpha)
            if risk is None:
                failed=True
                break
            equal=np.ones(len(assets))/len(assets)
            for name,w,solver_name in [(f"{model}_risk",risk,solver),(f"{model}_equal",equal,"deterministic")]:
                assert env["valid_weights"](w)
                target=np.zeros(len(ticker_positions))
                target[[ticker_positions[t] for t in assets]]=w
                pending[name]=(target,assets,w,solver_name,len(common))
        if failed:
            records.append(dict(period=period,signal_date=date,execution_date=execution,status="OPTIMIZATION_OR_HISTORY_FAILURE",eligible=len(group),selected=n_select))
            continue
        assert set(pending)==set(STRATEGIES)
        for strategy,(target,assets,w,solver,hist) in pending.items():
            maps[(HORIZON,strategy)][execution]=target
            for ticker,weight in zip(assets,w):
                allocations.append(dict(period=period,signal_date=date,execution_date=execution,
                                        strategy=strategy,ticker=ticker,target_weight=float(weight),
                                        solver=solver,risk_history_sessions=hist))
        records.append(dict(period=period,signal_date=date,execution_date=execution,status="COMPLETE",eligible=len(group),selected=n_select))
    schedule=pd.DataFrame(records)
    complete=schedule.loc[schedule.status.eq("COMPLETE")]
    check(len(complete)>0,f"{period}: executable portfolio schedules constructed")
    check(all(set(maps[(HORIZON,m)])==set(complete.execution_date) for m in STRATEGIES),
          f"{period}: identical risk and equal-weight schedules")
    # Original economic checkpoint starts at first common execution CLOSE.
    test_calendar=cal[cal>=complete.execution_date.min()]
    check(len(test_calendar)>=100,f"{period}: sufficient common economic sessions")
    coverage = {"scheduled":len(schedule),"completed":len(complete),"skipped":len(schedule)-len(complete),
                "coverage_fraction":len(complete)/len(schedule),
                "first_execution":str(test_calendar[0].date()),"last_session":str(test_calendar[-1].date()),
                "sessions":len(test_calendar)}
    coverage["coverage_gate"]=len(complete)>=8 and coverage["coverage_fraction"]>=0.70
    print("\nORIGINAL CLOSE-EXECUTION SCHEDULE |",period,flush=True)
    print(schedule.to_string(index=False),flush=True)
    return maps,test_calendar,schedule,pd.DataFrame(allocations),coverage


def bootstrap_delta(x):
    result={}
    for length in [20,40,60]:
        if len(x)//length<4:
            result[str(length)]={"status":"INSUFFICIENT_BLOCKS"}
            continue
        rng=np.random.default_rng(SEED+length)
        blocks=int(np.ceil(len(x)/length))
        starts=rng.integers(0,len(x)-length+1,(3000,blocks))
        ix=(starts[:,:,None]+np.arange(length)).reshape(3000,-1)[:,:len(x)]
        draws=x[ix].mean(axis=1)*TRADING_DAYS
        lo,hi=np.quantile(draws,[0.025,0.975])
        result[str(length)]={"status":"COMPLETE","ci_lower":float(lo),"ci_upper":float(hi),
                             "positive_fraction":float(np.mean(draws>0))}
    return result


def paired(a,b):
    x=np.asarray(a,float)-np.asarray(b,float)
    assert len(x)>=100 and np.isfinite(x).all()
    hac={}
    for lag in [19,39,59]:
        fit=sm.OLS(x,np.ones((len(x),1))).fit(cov_type="HAC",cov_kwds={"maxlags":min(lag,len(x)-1)},use_t=True)
        ci=np.asarray(fit.conf_int())[0]*TRADING_DAYS
        hac[str(lag)]={"p":finite(fit.pvalues[0]),"ci_lower":finite(ci[0]),"ci_upper":finite(ci[1])}
    return {"sessions":len(x),"annualized_mean_advantage":float(x.mean()*TRADING_DAYS),
            "hac":hac,"bootstrap":bootstrap_delta(x)}


def alpha_test(r,b):
    fit=sm.OLS(r,sm.add_constant(b,has_constant="add")).fit(cov_type="HAC",cov_kwds={"maxlags":19},use_t=True)
    ci=np.asarray(fit.conf_int())[0]*TRADING_DAYS
    return {"annualized_alpha":finite(fit.params[0]*TRADING_DAYS),
            "alpha_hac_p":finite(fit.pvalues[0]),"alpha_ci_lower":finite(ci[0]),
            "alpha_ci_upper":finite(ci[1]),"market_beta":finite(fit.params[1])}


def benchmark_delta(daily,period,kind):
    selected=daily.loc[(daily.period==period)&(daily.cost_bps==PRIMARY_COST)]
    pivot=selected.pivot(index="trade_date",columns="strategy",values="portfolio_return").sort_index()
    a,b=f"v2_{kind}",f"v1_{kind}"
    assert pivot[[a,b]].notna().all().all()
    return paired(pivot[a],pivot[b])


def run():
    started=time.time()
    print("="*70+"\nPR5 BLOCK 2 | ORIGINAL RISK-OPTIMIZED ECONOMIC REPLAY\n"+"="*70,flush=True)
    previous=get_json(B1/"PR5_block1_summary.json")
    pr4=get_json(PR4/"Block3/PR4_block3_summary.json")
    check(previous["execution_status"]=="COMPLETE" and pr4["decision"]=="V1_RETAINED_V2_NOT_ACCEPTED",
          "Original V1 retained and PR5 Block 1 completed")
    check(sha(Path(previous["backup_path"]))==EXPECTED_B1_BACKUP==previous["backup_sha256"],"PR5 Block 1 checkpoint verified")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in previous["output_hashes"].items()),"PR5 Block 1 outputs verified")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in pr4["output_hashes"].items()),"PR4 frozen outputs verified")
    input_protocol=get_json(PR4/"Block3/training_protocol.json")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in input_protocol["input_hashes"].items()),"Original inputs verified")
    OUT.mkdir(parents=True,exist_ok=True)
    src=Path(__file__).read_bytes()
    if SOURCE.exists():
        check(SOURCE.read_bytes()==src,"Persistent source unchanged")
    else:
        SOURCE.write_bytes(src)
        print("PASS | Executable source saved persistently",flush=True)
    paths=[B1/"PR5_block1_summary.json",PR4/"Block3/PR4_block3_summary.json",REF,SOURCE,
           B1/"daily_portfolio_returns.parquet",
           *[PR4/"Block3"/f"frozen_signals_{p}.parquet" for p in PERIODS],
           *sorted(CACHE.glob("*.parquet"))]
    hashes={str(p):sha(p) for p in paths}
    env,fn_hashes=recover_original()
    protocol={
        "periods":PERIODS,"original_functions_sha256":fn_hashes,"input_hashes":hashes,
        "lookback":LOOKBACK,"minimum_history":MIN_HISTORY,"rebalance":REBALANCE,
        "maximum_weight":MAX_WEIGHT,"minimum_stocks":MIN_STOCKS,"top_fraction":TOP_FRACTION,
        "risk_aversion":RISK_AVERSION,"alpha_scale":ALPHA_SCALE,"max_participation":MAX_PARTICIPATION,
        "costs_bps":COSTS,"primary_cost_bps":PRIMARY_COST,"initial_capital":INITIAL_CAPITAL,
        "risk_free_rate":RISK_FREE_RATE,"execution":"Exact original next-session CLOSE engine; historical close-volume observed for fill feasibility; past median liquidity",
        "matched_schedule":"Skip both models and both controls on any covariance or optimization failure",
        "comparison":"Two periods x two models x risk/equal controls x five costs; V1 remains incumbent",
        "primary_test":"V2 risk minus V1 risk daily arithmetic return, annualized; paired HAC19 and moving blocks 20/40/60; BY across two primary periods",
        "diagnostics":"HAC39/59, equal-weight close and prior equal-weight open comparisons; secondary diagnostic intervals not globally adjusted",
        "acceptance":"Both period primary risk tests positive with local BY q<0.05, >=2 feasible bootstrap lower bounds positive in each, positive Sharpe delta, no worse drawdown, complete coverage. V2 cannot be promoted because PR4 rejected.",
        "alpha":"HAC19 market regression; local BY across eight primary-cost standalone comparisons",
        "independence":"Retrospective; already examined periods; not deployment authorization",
    }
    pp=OUT/"risk_replay_protocol.json"
    if pp.exists():
        check(get_json(pp)==json.loads(json.dumps(protocol)),"Frozen risk replay protocol unchanged")
    else:
        atomic_json(pp,protocol)
        print("PASS | Original configuration and economic tests frozen",flush=True)
    final=OUT/"PR5_final_summary.json"
    if final.exists():
        old=get_json(final)
        check(sha(Path(old["backup_path"]))==old["backup_sha256"],"Prior PR5 final checkpoint verified")
        check(all(Path(p).is_file() and sha(Path(p))==h for p,h in old["output_hashes"].items()),"Prior PR5 final outputs verified")
        print(json.dumps({k:v for k,v in old.items() if k!="output_hashes"},indent=2))
        print("STATUS: PR5 ALREADY COMPLETE")
        return
    benchmark,p,v,q,l,returns=market_inputs()
    env.update({"P":p.to_numpy(float),"V":v.to_numpy(float),"Q":q.to_numpy(float),"L":l.to_numpy(float),
                "date_positions":{d:i for i,d in enumerate(benchmark.index)},"tickers":list(p.columns)})
    frames,trade_frames,schedules,targets,metrics_rows=[],[],[],[],[]
    coverage={}
    for period in PERIODS:
        maps,test_calendar,schedule,weights,cover=construct(period,benchmark,p,returns,env)
        coverage[period]=cover
        schedules.append(schedule);targets.append(weights)
        env.update({"target_schedules":maps,"test_calendar":test_calendar})
        for strategy in STRATEGIES:
            for cost in COSTS:
                daily,trades=env["run_backtest"](HORIZON,strategy,cost)
                daily["period"]=period;trades["period"]=period
                daily["benchmark_return"]=daily.trade_date.map(benchmark.benchmark_return)
                daily.loc[daily.index[0],"benchmark_return"]=0.0
                check(daily.benchmark_return.notna().all(),f"{period}/{strategy}/{cost}: benchmark aligned")
                r=daily.portfolio_return.to_numpy(float);b=daily.benchmark_return.to_numpy(float)
                met=env["performance_metrics"](r,b)
                met={k:finite(x) if isinstance(x,(float,np.floating)) else int(x) for k,x in met.items()}
                final_exit_fee=float((daily.nav.iloc[-1]-daily.cash.iloc[-1])*cost/10000)
                metrics_rows.append({
                    "period":period,"strategy":strategy,"cost_bps":cost,**met,
                    **alpha_test(r,b),"ending_nav_inr":float(daily.nav.iloc[-1]),
                    "transaction_cost_inr":float(daily.transaction_cost.sum()),
                    "annualized_turnover":float(daily.two_way_turnover.mean()*252),
                    "average_exposure":float(daily.invested_exposure.mean()),
                    "maximum_stale_exposure":float(daily.stale_price_exposure.max()),
                    "hypothetical_terminal_fee_inr":final_exit_fee,
                    "ending_nav_after_hypothetical_exit_fee":float(daily.nav.iloc[-1]-final_exit_fee)
                })
                frames.append(daily);trade_frames.append(trades)
            print("COMPLETE |",period,strategy,"| 5 costs",flush=True)
    daily=pd.concat(frames,ignore_index=True)
    trades=pd.concat(trade_frames,ignore_index=True)
    weights=pd.concat(targets,ignore_index=True)
    schedule=pd.concat(schedules,ignore_index=True)
    score=pd.DataFrame(metrics_rows)
    check(len(score)==40,"All 40 exact-engine backtests completed")
    check(not daily.duplicated(["period","strategy","cost_bps","trade_date"]).any(),"Unique daily results")
    check(np.isfinite(daily.portfolio_return).all() and (daily.cash>=-1e-6).all(),"Finite returns and no borrowing")
    check(weights.target_weight.between(0,MAX_WEIGHT+1e-6).all(),"Original target-weight cap preserved")
    check(np.allclose(weights.groupby(["period","strategy","execution_date"]).target_weight.sum(),1),"Fully invested target schedules")
    dates=daily.groupby(["period","strategy","cost_bps"]).trade_date.apply(tuple)
    check(all(group.nunique()==1 for _,group in dates.groupby(level=0)),"All matched strategies use identical calendar")
    mask=score.cost_bps.eq(PRIMARY_COST)
    score["local_primary_alpha_by_q"]=np.nan
    score.loc[mask,"local_primary_alpha_by_q"]=multipletests(score.loc[mask,"alpha_hac_p"].fillna(1),method="fdr_by")[1]
    score["numeric_targets_passed"]=(
        score.sharpe.ge(2).astype(int)+score.sortino.ge(3).astype(int)+score.maximum_drawdown.le(.15).astype(int)+
        score.information_ratio.ge(1).astype(int)+score.local_primary_alpha_by_q.lt(.05).astype(int)
    )
    primary=score.loc[mask].copy()
    view=["period","strategy","annual_return","sharpe","sortino","maximum_drawdown","information_ratio",
          "annualized_turnover","local_primary_alpha_by_q","numeric_targets_passed"]
    print("\nORIGINAL RISK REPLAY | 25 BPS\n",primary[view].round(6).to_string(index=False),flush=True)
    inference={}
    block1_daily=pd.read_parquet(B1/"daily_portfolio_returns.parquet")
    for period in PERIODS:
        inference[period]={}
        for kind in ["risk","equal"]:
            inference[period][kind+"_close"]=benchmark_delta(daily,period,kind)
        g=block1_daily.loc[(block1_daily.period==period)&(block1_daily.cost_bps==PRIMARY_COST)]
        x=g.pivot(index="trade_date",columns="model",values="return").sort_index()
        inference[period]["equal_open"]=paired(x.v2,x.v1)
    periods=list(PERIODS)
    qvalues=multipletests([inference[period]["risk_close"]["hac"]["19"]["p"]
                           if inference[period]["risk_close"]["hac"]["19"]["p"] is not None else 1.
                           for period in periods],method="fdr_by")[1]
    for period,qv in zip(periods,qvalues):
        r=inference[period]["risk_close"];r["local_by_q"]=float(qv)
        feasible=[b for b in r["bootstrap"].values() if b["status"]=="COMPLETE"]
        pscore=primary.loc[primary.period==period].set_index("strategy")
        a,b=pscore.loc["v2_risk"],pscore.loc["v1_risk"]
        r["annual_return_delta"]=finite(a.annual_return-b.annual_return)
        r["sharpe_delta"]=finite(a.sharpe-b.sharpe)
        r["drawdown_delta"]=finite(a.maximum_drawdown-b.maximum_drawdown)
        r["paired_economic_gate"]=bool(coverage[period]["coverage_gate"] and r["annualized_mean_advantage"]>0 and
            r["local_by_q"]<.05 and r["hac"]["19"]["ci_lower"] is not None and r["hac"]["19"]["ci_lower"]>0 and
            len(feasible)>=2 and all(b["ci_lower"]>0 for b in feasible) and
            r["sharpe_delta"] is not None and r["sharpe_delta"]>0 and
            r["drawdown_delta"] is not None and r["drawdown_delta"]<=0)
    print("\nPAIRED ECONOMIC INFERENCE\n",json.dumps(inference,indent=2),flush=True)
    sensitivity=score.loc[score.strategy.isin(["v1_risk","v2_risk"])].pivot(index=["period","cost_bps"],
                            columns="strategy",values="annual_return").reset_index()
    sensitivity["v2_minus_v1"]=sensitivity.v2_risk-sensitivity.v1_risk
    print("\nRISK-OPTIMIZED COST SENSITIVITY\n",sensitivity.round(6).to_string(index=False),flush=True)
    supported=all(inference[p]["risk_close"]["paired_economic_gate"] for p in periods)
    decision="V1_RETAINED_V2_ECONOMICALLY_UNCONFIRMED" if not supported else "V1_RETAINED_V2_RETROSPECTIVE_ECONOMIC_SUPPORT_ONLY"
    atomic_pq(OUT/"daily_portfolio_returns.parquet",daily)
    atomic_pq(OUT/"executed_trades.parquet",trades)
    atomic_pq(OUT/"portfolio_target_weights.parquet",weights)
    schedule.to_csv(OUT/"rebalance_schedule.csv",index=False)
    score.to_csv(OUT/"economic_performance.csv",index=False)
    sensitivity.to_csv(OUT/"cost_sensitivity.csv",index=False)
    atomic_json(OUT/"paired_economic_inference.json",inference)
    check(all(sha(Path(p))==h for p,h in hashes.items()),"All frozen models, signals and input artifacts unchanged")
    summary={
        "phase":"PR5_FINAL","execution_status":"COMPLETE","decision":decision,
        "original_optimizer_and_execution_functions_replayed":True,
        "execution_convention":"Next-session close; Block 1 used next-session open; compare models within each convention",
        "backtests_block1":20,"backtests_block2":40,"total_economic_backtests":60,
        "coverage":coverage,"primary_results":json.loads(primary[view].to_json(orient="records")),
        "paired_risk_comparisons":{p:inference[p]["risk_close"] for p in periods},
        "cost_sensitivity":json.loads(sensitivity.to_json(orient="records")),
        "retrospective_economic_improvement_supported":supported,
        "independent_predictive_improvement_verified":False,"independent_profitability_verified":False,
        "prospective_validation_completed":False,"V1_retained":True,"V2_deployment_authorized":False,
        "real_money_trading_authorized":False,"models_retrained":False,"market_downloads":False,
        "corporate_actions_independently_verified":False,"point_in_time_fundamentals_verified":False,
        "survivorship_bias_resolved":False,"benchmark_total_return_verified":False,
        "market_impact_calibrated":False,"integer_share_execution":False,
        "terminal_liquidation_verified":False,"dsr_pbo_reestimated":False,
        "github_update_prepared":True,"github_push_performed":False,"project_rating":8.2,
        "next_phase":"PR6: prospective shadow inference and project documentation"
    }
    md=["# PR5 — Matched economic evaluation","","The original V1 model is retained. Frozen V2 is an experimental challenger.",
        "60 historical economic backtests (20 next-open equal-weight diagnostics; 40 original next-close risk/equal-weight replays).",
        "Both models use identical comparison periods and trading assumptions within each replay.","",
        "| Period | Strategy | Annual return | Sharpe | Max drawdown |","|---|---|---:|---:|---:|"]
    for row in primary.itertuples():
        md.append(f"| {row.period} | {row.strategy} | {row.annual_return:.2%} | {row.sharpe:.3f} | {row.maximum_drawdown:.2%} |")
    md+=["",f"Decision: {decision}.","Retrospective only, not verified prospective performance. No live real-money deployment."]
    (OUT/"PR5_GITHUB_MILESTONE.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    atomic_json(OUT/"PR5_prebackup_summary.json",summary)
    members=sorted(set([p for p in OUT.iterdir() if p.is_file() and p!=final and not p.name.endswith(".tmp")]
                       +[SOURCE,B1/"PR5_block1_summary.json"]))
    manifest={str(p.relative_to(PERSIST)):sha(p) for p in members}
    temp=CHECKPOINT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in members:
            z.write(path,str(path.relative_to(PERSIST)))
        z.writestr("PR5_FINAL_SHA256.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None,"PR5 final incremental backup CRC verified")
        check(all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),"PR5 final archive hashes verified")
    if CHECKPOINT.exists():
        with zipfile.ZipFile(CHECKPOINT) as z:
            check(z.testzip() is None and json.loads(z.read("PR5_FINAL_SHA256.json"))==manifest and
                  all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),"Existing backup contents match")
        temp.unlink()
    else:
        os.replace(temp,CHECKPOINT)
    summary.update({"backup_verified":True,"backup_path":str(CHECKPOINT),"backup_sha256":sha(CHECKPOINT),
                    "backup_size_mb":round(CHECKPOINT.stat().st_size/1e6,3),
                    "output_hashes":{str(p):sha(p) for p in members},"full_project_backup":False,
                    "execution_seconds":round(time.time()-started,2)})
    atomic_json(final,summary)
    print("\n"+"="*70+"\nPR5 | FINAL SUMMARY\n"+"="*70,flush=True)
    print(json.dumps({k:v for k,v in summary.items() if k!="output_hashes"},indent=2),flush=True)
    print("STATUS: PR5 COMPLETE",flush=True)


if __name__=="__main__":
    run()
