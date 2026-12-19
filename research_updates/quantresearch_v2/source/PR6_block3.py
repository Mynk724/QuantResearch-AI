"""PR6/3 — prospective forecast outcomes and V1 simulated paper ledger.
Consumes verified existing caches only. Never downloads, fits, sends orders or
turns delayed observations into same-session fills.
"""
import ast
import hashlib
import json
import os
import runpy
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

P = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R = Path("/content/quantresearch-ai")
PR4 = P/"PR4"
PR6 = P/"PR6"
B2 = PR6/"Block2"
OUT = PR6/"Block3"
SOURCE = P/"source/PR6_block3.py"
B1_SOURCE = P/"source/PR6_block1.py"
B2_SOURCE = P/"source/PR6_block2.py"
EXEC = P/"PR5/Block2/original_optimizer_execution_functions.py"
CACHE = PR4/"market_cache_20190101_20261216"
V1 = R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2 = PR4/"Block3/V2_frozen_20d_challenger.joblib"
ENGINE = PR4/"frozen_engine_verified.py"
DB = R/"database/quantresearch.duckdb"
FIXED = {
    V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
    V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
    ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
    DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
    B2_SOURCE:"71cb7fdfad60b518d59e4ecd3c91998446183d84397e783a9bc39bcacee8eddb",
}
IST=ZoneInfo("Asia/Kolkata")
CAPITAL=10_000_000.
COST=.0025
MAX_PARTICIPATION=.05
MIN_STOCKS=50
MIN_CURRENT=228
HORIZON=20
KEY=["trade_date","ticker"]


def now():
    return datetime.now(IST)


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(ok,msg):
    if not bool(ok):
        raise AssertionError(msg)
    print("PASS |",msg,flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def date_str(d):
    return str(pd.Timestamp(d).date())


def normalized(frame):
    f=frame.copy()
    f["trade_date"]=pd.to_datetime(f.trade_date).dt.tz_localize(None).dt.normalize()
    f["ticker"]=f.ticker.astype(str).str.strip().str.upper()
    assert not f.duplicated(KEY).any()
    return f


def finite(x):
    return float(x) if np.isfinite(x) else None


def verified_dir(path):
    m=read(path/"manifest.json")
    assert all((path/n).is_file() and sha(path/n)==h for n,h in m["files"].items()),path
    return m


def commit(path,frames,meta):
    # Write transactionally to a temporary sibling before publishing an
    # immutable outcome or paper-session directory.
    assert not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(".tmp_"+now().strftime("%Y%m%dT%H%M%S%f"))
    tmp.mkdir()
    for name,frame in frames.items():
        frame.to_parquet(tmp/name,index=False,compression="zstd")
    meta={**meta,"files":{n:sha(tmp/n) for n in frames},"recorded_at":now().isoformat()}
    save(tmp/"manifest.json",meta)
    os.replace(tmp,path)
    return verified_dir(path)


def verify_zip(path,expected):
    check(sha(path)==expected,"Checkpoint SHA256 verified: "+path.name)
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,"Checkpoint CRC verified")


def registry(v1_protocol,shadow_protocol,monitor_path):
    """Only post-freeze, same-session immutable signals are allowed."""
    monitor=read(monitor_path)
    records={}
    for path in sorted((PR6/"prospective_forecasts").glob("*/manifest.json")):
        m=verified_dir(path.parent)
        d=pd.Timestamp(m["signal_session"])
        at=pd.Timestamp(m["registered_at"]).tz_convert("Asia/Kolkata")
        assert path.parent.name==date_str(d)
        assert m["prospective"] and m["paper_orders_executed"]==0 and not m["real_money"]
        assert at.date()==d.date() and at.hour>=18 and d>pd.Timestamp(v1_protocol["freeze_local_date"])
        assert m["model_sha256"]==FIXED[V1] and m["engine_sha256"]==FIXED[ENGINE]
        assert m["optimizer_source_sha256"]==sha(EXEC) and m["protocol_sha256"]==sha(PR6/"prospective_protocol.json")
        assert m["current_stocks"]>=MIN_CURRENT and m["valid_predictions"]>=MIN_STOCKS
        # Monitor protocol written before any usable forecast. Earlier records
        # cannot be retroactively described as this protocol's prospective test.
        if at<=pd.Timestamp(monitor["freeze_at"]):
            print("EXCLUDED | Pre-monitor registration:",date_str(d),flush=True)
            continue
        pred=normalized(pd.read_parquet(path.parent/"v1_forecasts.parquet"))
        weight=pd.read_parquet(path.parent/"v1_target_weights.parquet")
        assert pred.trade_date.eq(d).all() and len(pred)>=MIN_STOCKS and np.isfinite(pred.accepted_score).all()
        weight["ticker"]=weight.ticker.astype(str).str.strip().str.upper()
        assert weight.ticker.is_unique and np.isfinite(weight.target_weight).all()
        assert weight.target_weight.ge(-1e-8).all() and weight.target_weight.le(.050001).all()
        assert np.isclose(weight.target_weight.sum(),1.,atol=1e-6)
        assert set(weight.ticker)<=set(pred.ticker)
        rec={"date":d,"v1":pred,"weights":weight,"m":m,"manifest_sha":sha(path),"v2":None,"shadow_sha":None}
        sp=B2/"prospective_shadow"/date_str(d)
        if (sp/"manifest.json").is_file():
            sm=read(sp/"manifest.json")
            st=pd.Timestamp(sm["registered_at"]).tz_convert("Asia/Kolkata")
            assert sm["prospective"] and sm["V2_shadow_only"] and sm["joint_predictions"]>=MIN_STOCKS
            assert sm["signal_date"]==date_str(d) and st.date()==d.date() and st.hour>=18 and st>=at
            assert st>pd.Timestamp(shadow_protocol["freeze_at"])
            assert sm["v1_manifest_sha256"]==sha(path) and sm["model_sha256"]==FIXED[V2]
            assert sm["protocol_sha256"]==sha(B2/"shadow_protocol.json")
            assert sha(sp/"shadow_forecasts.parquet")==sm["forecast_sha256"]
            for receipts in ["source_receipts","sentiment_receipts"]:
                for rp,h in sm.get(receipts,{}).items():
                    assert sha(Path(rp))==h,"Shadow source receipt changed"
            q=normalized(pd.read_parquet(sp/"shadow_forecasts.parquet"))
            assert q.trade_date.eq(d).all() and len(q)==len(pred) and set(q.ticker)==set(pred.ticker)
            aligned=q.merge(pred[KEY+["accepted_score"]],on=KEY,suffixes=("_shadow","_v1"),validate="one_to_one")
            assert np.allclose(aligned.accepted_score_shadow,aligned.accepted_score_v1,rtol=0,atol=1e-12)
            assert int(q.joint_data.sum())==sm["joint_predictions"]
            assert np.isfinite(q[["v1","v2"]]).all().all()
            rec.update(v2=q,shadow_sha=sha(sp/"manifest.json"))
        records[d]=rec
    return records


def market(ns,cutoff):
    # Reuse the exact validated PR6 input loader. No network access.
    bp=CACHE/"^NSEI.parquet"
    original=read(PR4/"Block3/training_protocol.json")["input_hashes"]
    assert sha(bp)==original[str(bp)],"Original benchmark checksum mismatch"
    old=pd.read_parquet(bp)
    old["trade_date"]=pd.to_datetime(old.trade_date).dt.normalize()
    newest=ns["old_cache"](bp,"^NSEI")
    b=pd.concat([old.loc[old.trade_date.lt(newest.trade_date.min())],newest],ignore_index=True)
    b=b.loc[b.trade_date.le(cutoff)].set_index("trade_date").sort_index()
    assert b.index.is_unique and len(b)
    cal=b.index
    frames={}; hashes={}
    for path in sorted(p for p in CACHE.glob("*.parquet") if p.name!="^NSEI.parquet"):
        t=str(pd.read_parquet(path,columns=["ticker"]).ticker.iloc[0]).strip().upper()
        assert t not in frames
        f=ns["old_cache"](path,t)
        rp=ns["ROLL"]/ns["filename"](t)
        hashes[t]=sha(rp if rp.exists() else path)
        frames[t]=f.set_index("trade_date").reindex(cal)
    assert len(frames)==240
    mats={c:pd.DataFrame({t:pd.to_numeric(f[c],errors="coerce") for t,f in frames.items()},index=cal) for c in ["open","close","adjusted_close","volume"]}
    raw=mats["close"];adj=mats["adjusted_close"];vol=mats["volume"]
    observed=raw.gt(0)&adj.gt(0)&vol.ge(0)&np.isfinite(raw)&np.isfinite(adj)&np.isfinite(vol)
    valid=observed&vol.gt(0)
    p=adj.where(observed)
    q=vol.where(observed)
    l=(raw.where(observed)*q).rolling(21,min_periods=15).median().shift(1)
    opened=(mats["open"]*adj/raw).where(valid&mats["open"].gt(0)&np.isfinite(mats["open"]))
    bo=(b.open*b.adjusted_close/b.close).where(b.open.gt(0)&b.adjusted_close.gt(0)&b.close.gt(0))
    return {"calendar":cal,"latest":cal[-1],"benchmark":b,"benchmark_open":bo,
            "p":p,"q":q,"l":l,"opened":opened,"valid":valid,"raw":raw,
            "cache_hashes":hashes}


def calc_ic(x,y):
    if len(x)<MIN_STOCKS or pd.Series(x).nunique()<2 or pd.Series(y).nunique()<2:
        return None
    return finite(pd.Series(x).rank(method="average").corr(pd.Series(y).rank(method="average")))


def outcome_rows(rec,market,i):
    cal=market["calendar"];d=rec["date"];entry=cal[i+1];end=cal[i+21]
    bench=market["benchmark_open"]
    if not np.isfinite(bench.loc[[entry,end]]).all() or (bench.loc[[entry,end]]<=0).any():
        return None
    br=float(bench.loc[end]/bench.loc[entry]-1)
    p=rec["v1"][KEY+["accepted_score"]].copy()
    p["entry_adjusted_open"]=p.ticker.map(market["opened"].loc[entry])
    p["exit_adjusted_open"]=p.ticker.map(market["opened"].loc[end])
    p["entry_date"]=entry;p["label_end_date"]=end
    p["benchmark_forward_return"]=br
    p["forward_20d_excess_return"]=(p.exit_adjusted_open/p.entry_adjusted_open-1-br)
    p["v1"] = p.accepted_score.rank(pct=True,method="average")
    if rec["v2"] is not None:
        sh=rec["v2"][KEY+["v1","v2","joint_data"]].rename(columns={"v1":"paired_v1"})
        p=p.merge(sh,on=KEY,validate="one_to_one")
        assert np.allclose(p.v1,p.paired_v1,atol=1e-12,rtol=0)
    p["outcome_available"]=np.isfinite(p.forward_20d_excess_return)&p.entry_adjusted_open.gt(0)&p.exit_adjusted_open.gt(0)
    p["market_cache_sha256"]=p.ticker.map(market["cache_hashes"])
    return p


def monitor_outcomes(records,mkt,policy_hash,new_files):
    root=OUT/"matured_forecasts";root.mkdir(exist_ok=True)
    cal=mkt["calendar"];rows=[]
    for d,rec in sorted(records.items()):
        dest=root/date_str(d)
        row={"signal_date":date_str(d),"shadow_registered":rec["v2"] is not None,
             "status":"PENDING_20_SESSION_LABEL","matched_stocks":0,
             "v1_ic":None,"paired_v1_ic":None,"v2_ic":None,"incremental_ic":None}
        if dest.exists():
            m=verified_dir(dest)
            assert m["v1_manifest_sha256"]==rec["manifest_sha"] and m["v2_manifest_sha256"]==rec["shadow_sha"]
            assert m["protocol_sha256"]==policy_hash
            row=m["result"]
        else:
            i=cal.get_indexer([d])[0]
            if i<0:
                row["status"]="SIGNAL_SESSION_NOT_IN_VERIFIED_CALENDAR"
            elif i+21<len(cal):
                p=outcome_rows(rec,mkt,i)
                if p is None:
                    row["status"]="BENCHMARK_OUTCOME_MISSING"
                else:
                    use=p.loc[p.outcome_available].copy()
                    row["matched_stocks"]=len(use)
                    v1=calc_ic(use.v1,use.forward_20d_excess_return)
                    if v1 is None:
                        row["status"]="INSUFFICIENT_MATURED_LABELS"
                    else:
                        row.update(status="MATURED_RECORDED",v1_ic=v1,
                                   entry_date=date_str(cal[i+1]),label_end_date=date_str(cal[i+21]))
                        if rec["v2"] is not None:
                            pair=use.dropna(subset=["paired_v1","v2"])
                            a=calc_ic(pair.paired_v1,pair.forward_20d_excess_return)
                            b=calc_ic(pair.v2,pair.forward_20d_excess_return)
                            if a is not None and b is not None:
                                row.update(paired_v1_ic=a,v2_ic=b,incremental_ic=b-a,paired_stocks=len(pair))
                        commit(dest,{"realized_outcomes.parquet":p},{"protocol_sha256":policy_hash,
                               "v1_manifest_sha256":rec["manifest_sha"],"v2_manifest_sha256":rec["shadow_sha"],
                               "result":row,"price_source":"provider-adjusted observed opens; not broker fills"})
                        new_files.extend(dest.iterdir())
        rows.append(row)
        print("FORECAST |",row["signal_date"],row["status"],"stocks:",row["matched_stocks"],flush=True)
    return rows


def execution_function():
    tree=ast.parse(EXEC.read_text(encoding="utf-8"))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="execute_orders"]
    assert len(nodes)==1
    env={"np":np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(EXEC),"exec"),env)
    return env["execute_orders"]


def paper_step(holdings,cash,previous,current,volume,liquidity,target,execute,fn):
    """INR-notional adjusted-close simulation, exact original fill accounting."""
    holdings=np.asarray(holdings,float).copy()
    previous,current,volume,liquidity=map(lambda x:np.asarray(x,float),(previous,current,volume,liquidity))
    before_nav=float(holdings.sum()+cash)
    held=holdings>1e-8
    mark_ok=np.isfinite(previous)&np.isfinite(current)&(previous>0)&(current>0)
    if np.any(held&~mark_ok):
        return None
    ratio=np.ones(len(holdings));ratio[held]=current[held]/previous[held]
    holdings*=ratio
    marked=holdings.copy()
    pre_nav=float(marked.sum()+cash)
    cap=np.zeros(len(holdings))
    executable=np.isfinite(current)&(current>0)&np.isfinite(volume)&(volume>0)&np.isfinite(liquidity)&(liquidity>0)
    cap[executable]=liquidity[executable]*MAX_PARTICIPATION
    buy=sell=cost=unfilled=0.
    if target is not None and execute:
        holdings,cash,sell,buy,cost,unfilled=fn(marked,cash,target,executable,cap,COST)
        delta=holdings-marked
        assert np.all(np.abs(delta)<=cap+1e-5) and np.abs(delta[~executable]).sum()<1e-6
        assert np.isclose(np.abs(delta).sum()*COST,cost,atol=1e-5)
    nav=float(holdings.sum()+cash)
    assert cash>=-1e-6 and holdings.min()>=-1e-6 and nav>0
    assert np.isclose(nav,pre_nav-cost,rtol=1e-10,atol=1e-5)
    return {"holdings":holdings,"cash":float(cash),"marked":marked,"nav":nav,"return":nav/before_nav-1,
            "mark_return":pre_nav/before_nav-1,"buy":float(buy),"sell":float(sell),"cost":float(cost),
            "unfilled":float(unfilled),"executable":executable,"cap":cap}


def synthetic(fn):
    n=20;z=np.zeros(n);one=np.ones(n);target=one/n
    a=paper_step(z,CAPITAL,one,one,one,one*1e9,target,True,fn)
    check(a is not None and a["buy"]>0 and abs(a["nav"]+a["cost"]-CAPITAL)<1e-5,"Synthetic exact self-financing paper fill")
    b=paper_step(z,CAPITAL,one,one,one,one*1e9,target,False,fn)
    check(b["buy"]==0 and b["cash"]==CAPITAL,"Synthetic missed-session no-fill guard")
    c=paper_step(a["holdings"],a["cash"],one,one*1.01,one,one*1e9,None,False,fn)
    check(c["nav"]>a["nav"] and c["buy"]==0,"Synthetic mark-only accounting")
    missing=one.copy();missing[0]=np.nan
    check(paper_step(a["holdings"],a["cash"],one,missing,one,one*1e9,None,False,fn) is None,"Synthetic missing held-price fail-closed")
    cap=paper_step(z,CAPITAL,one,one,one,one*100_000,target,True,fn)
    check(cap["holdings"].max()<=5000+1e-6,"Synthetic liquidity participation cap")


def paper_ledger(records,mkt,policy_hash,fn,new_files):
    root=OUT/"paper_sessions";root.mkdir(exist_ok=True)
    cal=mkt["calendar"];tickers=list(mkt["p"].columns);n=len(tickers)
    positions={t:i for i,t in enumerate(tickers)}
    schedule={}
    for d,rec in records.items():
        i=cal.get_indexer([d])[0]
        if rec["m"]["rebalance_due"] and 0<=i<len(cal)-1:
            assert d<cal[i+1]
            schedule[cal[i+1]]=rec
    old_days=sorted(root.glob("*/manifest.json"))
    if not schedule and not old_days:
        return [],"AWAITING_FIRST_REGISTERED_REBALANCE"
    rows=[];holdings=np.zeros(n);cash=CAPITAL;prev_hash=None;last_day=None;prior_observed=None
    for path in old_days:
        m=verified_dir(path.parent);d=pd.Timestamp(m["session"])
        assert m["protocol_sha256"]==policy_hash and m["previous_manifest_sha256"]==prev_hash
        rec=schedule.get(d)
        if rec is not None:
            assert m["target_manifest_sha256"]==rec["manifest_sha"],"Paper target lineage mismatch"
        elif d in cal:
            assert m["target_manifest_sha256"] is None,"Paper target no longer matches registered schedule"
        if last_day is not None:
            loc=cal.get_indexer([last_day,d])
            assert d>last_day and (min(loc)<0 or loc[1]-loc[0]==1),"Paper session chain gap"
        state=pd.read_parquet(path.parent/"state.parquet")
        assert state.ticker.is_unique and set(state.ticker)==set(tickers)
        holdings=state.set_index("ticker").holdings_inr.reindex(tickers).to_numpy(float)
        cash=float(m["result"]["cash"])
        prior_observed=state.set_index("ticker").current_adjusted_close.reindex(tickers).to_numpy(float)
        assert np.isclose(holdings.sum()+cash,m["result"]["nav"],rtol=1e-10,atol=1e-5)
        rows.append(m["result"]);last_day=d;prev_hash=sha(path)
    if last_day is not None:
        i0=cal.get_indexer([last_day])[0]
        if i0<0:
            return rows,"PAPER_MARK_CALENDAR_GAP"
        todo=cal[i0+1:]
    else:
        todo=cal[cal>=min(schedule)]
    for d in todo:
        i=cal.get_indexer([d])[0]
        assert i>0
        target=None;rec=schedule.get(d)
        if rec is not None:
            target=np.zeros(n)
            for t,w in zip(rec["weights"].ticker,rec["weights"].target_weight):
                target[positions[t]]=float(w)
        previous=mkt["p"].iloc[i-1].to_numpy(float);current=mkt["p"].iloc[i].to_numpy(float)
        volume=mkt["q"].iloc[i].to_numpy(float);liq=mkt["l"].iloc[i].to_numpy(float)
        coverage=int(mkt["valid"].iloc[i].sum())
        revised=0
        if prior_observed is not None:
            same=np.isfinite(previous)&np.isfinite(prior_observed)&(prior_observed>0)&(holdings>1e-8)
            revised=int(np.sum(np.abs(previous[same]/prior_observed[same]-1)>1e-4))
        benchmark=mkt["benchmark"].adjusted_close
        if not np.isfinite(benchmark.iloc[i-1:i+1]).all() or (benchmark.iloc[i-1:i+1]<=0).any():
            return rows,"PAPER_BENCHMARK_MARK_MISSING"
        current_session=d.date()==now().date() and now().hour>=18
        # Missed trading sessions can be *marked* when later observed, never
        # treated as on-time paper orders. No fill on stale coverage.
        can_fill=bool(target is not None and current_session and coverage>=MIN_CURRENT)
        step=paper_step(holdings,cash,previous,current,volume,liq,target,can_fill,fn)
        if step is None:
            print("PAPER BLOCKED | missing held marks",date_str(d),flush=True)
            return rows,"PAPER_HELD_PRICE_MISSING"
        delta=step["holdings"]-step["marked"]
        traded=np.abs(delta)>1e-8
        count=int(traded.sum())
        status=("SIMULATED_FILL" if count else "NO_EXECUTABLE_FILL") if can_fill else ("MISSED_OR_BLOCKED_REBALANCE" if target is not None else "MARK_ONLY")
        if not rows and rec is not None:
            benchmark_ret=0.
        else:
            benchmark_ret=float(benchmark.iloc[i]/benchmark.iloc[i-1]-1)
        result={"session":date_str(d),"status":status,"current_market_stocks":coverage,
                "same_session_observation":current_session,"delayed_mark":not current_session,
                "held_prior_price_revisions":revised,
                "nav":step["nav"],"cash":step["cash"],"portfolio_return":step["return"],
                "mark_return":step["mark_return"],"benchmark_return":benchmark_ret,
                "buy_notional":step["buy"],"sell_notional":step["sell"],"transaction_cost":step["cost"],
                "unfilled_notional":step["unfilled"],"simulated_fills":count,
                "invested_exposure":float(step["holdings"].sum()/step["nav"]),
                "signal_date":date_str(rec["date"]) if rec is not None else None}
        state=pd.DataFrame({"ticker":tickers,"holdings_inr":step["holdings"],"marked_before_trading_inr":step["marked"],
                            "previous_adjusted_close":previous,"current_adjusted_close":current,
                            "observed_raw_close":mkt["raw"].iloc[i].to_numpy(float),
                            "volume":volume,"prior_median_liquidity":liq,"fillable":step["executable"],
                            "participation_cap":step["cap"],"market_cache_sha256":[mkt["cache_hashes"][t] for t in tickers]})
        fills=pd.DataFrame({"ticker":np.array(tickers)[traded],"signed_notional_inr":delta[traded],
                            "side":np.where(delta[traded]>0,"BUY","SELL"),"cost_inr":np.abs(delta[traded])*COST,
                            "reference_close":mkt["raw"].iloc[i].to_numpy(float)[traded]})
        dest=root/date_str(d)
        commit(dest,{"state.parquet":state,"simulated_fills.parquet":fills},{"session":date_str(d),"result":result,
                "protocol_sha256":policy_hash,"previous_manifest_sha256":prev_hash,
                "target_manifest_sha256":rec["manifest_sha"] if rec else None,
                "execution":"SIMULATION_ONLY_NOT_BROKER_EXECUTION"})
        new_files.extend(dest.iterdir())
        holdings=step["holdings"];cash=step["cash"];prior_observed=current.copy();prev_hash=sha(dest/"manifest.json");rows.append(result)
        print("PAPER |",date_str(d),status,"| simulated fills:",count,flush=True)
    return rows,"PAPER_LEDGER_MONITORING"


def aggregate_ic(rows):
    vals=np.array([r["v1_ic"] for r in rows if r["v1_ic"] is not None],float)
    paired=[r for r in rows if r["incremental_ic"] is not None]
    x=np.array([r["incremental_ic"] for r in paired],float)
    return {"matured_v1_dates":len(vals),"paired_dates":len(paired),
            "v1_mean_ic":float(vals.mean()) if len(vals) else None,
            "v1_icir":float(vals.mean()/vals.std(ddof=1)) if len(vals)>1 and vals.std(ddof=1)>0 else None,
            "paired_v1_mean_ic":float(np.mean([r["paired_v1_ic"] for r in paired])) if paired else None,
            "paired_v2_mean_ic":float(np.mean([r["v2_ic"] for r in paired])) if paired else None,
            "paired_mean_incremental_ic":float(x.mean()) if len(x) else None,
            "inference_status":"DESCRIPTIVE_ONLY_OVERLAPPING_LABELS" if len(vals) else "NO_MATURED_FORECASTS",
            "promotion_authorized":False}


def aggregate_paper(rows):
    fills=sum(r["simulated_fills"] for r in rows)
    paid=sum(r["transaction_cost"] for r in rows)
    if not fills:
        return {"paper_sessions_recorded":len(rows),"simulated_fills":0,"paper_account_started":False,
                "nav_inr":None,"cumulative_return":None,"maximum_drawdown":None,"transaction_cost_inr":0.,
                "performance_status":"NO_SIMULATED_TRADES"}
    nav=np.r_[CAPITAL,[r["nav"] for r in rows]]
    return {"paper_sessions_recorded":len(rows),"simulated_fills":fills,"paper_account_started":True,
            "nav_inr":float(nav[-1]),"cumulative_return":float(nav[-1]/CAPITAL-1),
            "maximum_drawdown":float(np.max(1-nav/np.maximum.accumulate(nav))),
            "transaction_cost_inr":float(paid),"performance_status":"DESCRIPTIVE_SIMULATION_ONLY"}


def run():
    started=time.time()
    print("="*70+"\nPR6 BLOCK 3 | PROSPECTIVE MONITORING AND PAPER LEDGER\n"+"="*70,flush=True)
    for p,h in FIXED.items():
        check(p.is_file() and sha(p)==h,p.name+" verified")
    v1p=read(PR6/"prospective_protocol.json");v2p=read(B2/"shadow_protocol.json")
    check(v1p["source_sha256"]==sha(B1_SOURCE) and v1p["optimizer_source_sha256"]==sha(EXEC),"Frozen V1 refresh and original execution source verified")
    check(v2p["source_sha256"]==sha(B2_SOURCE),"Frozen V2 live adapter verified")
    check(v1p["current_market_coverage_minimum"]==MIN_CURRENT and v1p["inference_minimum"]==MIN_STOCKS and v1p["forecast_horizon_sessions"]==HORIZON and v1p["primary_cost_bps"]==25,"Original market, horizon and cost rules intact")
    previous=read(B2/"PR6_block2_checkpoint_receipt.json")
    check(previous["execution_status"]=="COMPLETE_ADAPTER_VERIFIED" and previous["V1_retained"] and previous["maximum_v2_error"]<1e-6,"PR6 Block 2 exact reproduction accepted")
    verify_zip(Path(previous["backup_path"]),previous["backup_sha256"])
    receipt=read(B2/"reproduction_receipt.json")
    check(sha(B2/"verified_historical_reference.parquet")==receipt["reference_sha256"],"Historical reproduction file verified")
    final5=read(P/"PR5/Block2/PR5_final_summary.json")
    check(final5["V1_retained"] and sha(Path(final5["backup_path"]))==final5["backup_sha256"]=="0ef7cad1a4472dddb68f97ff073129da4b0388a5400ba842982bfeff500eae2f","PR5 original V1 retention verified")
    OUT.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():
        check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Persistent monitor code unchanged")
    else:
        SOURCE.write_bytes(Path(__file__).read_bytes())
    pp=OUT/"monitoring_protocol.json"
    if not pp.exists():
        save(pp,{"freeze_at":now().isoformat(),"source_sha256":sha(SOURCE),"v1_protocol_sha256":sha(PR6/"prospective_protocol.json"),
                 "v2_protocol_sha256":sha(B2/"shadow_protocol.json"),"original_execution_sha256":sha(EXEC),
                 "market_minimum":MIN_CURRENT,"prediction_minimum":MIN_STOCKS,"horizon":20,
                 "labels":"observed adjusted open t+1 to t+21 minus benchmark return; at least 50 matched stocks",
                 "paper_initial_capital_inr":CAPITAL,"cost_bps":25,"participation":MAX_PARTICIPATION,
                 "paper_schedule":"registered V1 rebalance targets only, next benchmark session close; no backdated fills",
                 "paper_marks":"same-cache adjusted close ratios; all held marks required; delayed mark-only permitted; prior mark revisions recorded; prior ledger never rewritten",
                 "inference":"descriptive until separate prospective acceptance protocol; no automatic promotion",
                 "no_real_money":True})
    policy=read(pp);ph=sha(pp)
    check(policy["source_sha256"]==sha(SOURCE) and policy["original_execution_sha256"]==sha(EXEC) and policy["v1_protocol_sha256"]==sha(PR6/"prospective_protocol.json") and policy["v2_protocol_sha256"]==sha(B2/"shadow_protocol.json"),"Prospective monitoring protocol frozen")
    fn=execution_function();synthetic(fn)
    records=registry(v1p,v2p,pp)
    print("REGISTERED V1 SIGNAL DATES:",len(records),flush=True)
    print("REGISTERED MATCHED V2 SIGNAL DATES:",sum(r["v2"] is not None for r in records.values()),flush=True)
    new_files=[];outcomes=[];paper=[];ledger_status="AWAITING_FIRST_REGISTERED_REBALANCE"
    market_session=previous["benchmark_latest"];coverage=int(previous["current_stocks"])
    coverage_basis="Last verified PR6 Block 2 market audit; no new refresh"
    if records or list((OUT/"paper_sessions").glob("*/manifest.json")):
        ns=runpy.run_path(str(B1_SOURCE),run_name="pr6_monitor_only")
        cutoff=pd.Timestamp(now().date())-pd.Timedelta(days=int(now().hour<18))
        mkt=market(ns,cutoff)
        market_session=date_str(mkt["latest"]);coverage=int(mkt["valid"].iloc[-1].sum())
        coverage_basis="Verified existing market cache; no new refresh"
        outcomes=monitor_outcomes(records,mkt,ph,new_files)
        paper,ledger_status=paper_ledger(records,mkt,ph,fn,new_files)
    else:
        print("WAIT | No prospective forecasts; no outcomes or paper trades generated.",flush=True)
    ig=aggregate_ic(outcomes);pg=aggregate_paper(paper)
    status="MARKET_COVERAGE_BLOCKED" if coverage<MIN_CURRENT else ("AWAITING_FIRST_PROSPECTIVE_SIGNAL" if not records else "PROSPECTIVE_MONITORING_ACTIVE")
    summary={"phase":"PR6_FINAL","execution_status":"IMPLEMENTATION_COMPLETE","decision":status,
             "latest_audited_market_session":market_session,"current_stocks":coverage,"required_stocks":MIN_CURRENT,
             "market_coverage_basis":coverage_basis,"market_coverage_gate":coverage>=MIN_CURRENT,
             "historical_reproduction_predictions":previous["reproduced_predictions"],"historical_feature_comparisons":previous["feature_comparisons"],
             "historical_reproduction_max_error":previous["maximum_v2_error"],"V1_retained":True,"V2_shadow_only":True,
             "prospective_v1_signal_dates":len(records),"prospective_v2_signal_dates":sum(r["v2"] is not None for r in records.values()),
             "predictive_monitoring":ig,"paper_ledger_status":ledger_status,"paper_monitoring":pg,
             "independent_predictive_improvement_verified":False,"independent_profitability_verified":False,
             "real_money_orders":0,"real_money_trading_authorized":False,"simulated_paper_only":True,
             "new_market_downloads":False,"models_retrained":False,"finbert_reprocessed":False,
             "survivorship_bias_resolved":False,"benchmark_total_return_verified":False,
             "actual_broker_execution_verified":False,"github_push_performed":False,
             "project_rating":8.2,"rating_change":0.0}
    check(all(sha(p)==h for p,h in FIXED.items()),"Frozen model, engine, database and adapter unchanged")
    save(OUT/"prospective_status.json",{"forecasts":outcomes,"paper_sessions":paper})
    sm=OUT/"PR6_final_summary.json";save(sm,summary)
    doc=OUT/"PR6_GITHUB_MILESTONE.md"
    doc.write_text("# QuantResearch AI — PR6\n\n"
       "V1 retained; V2 remains an experimental shadow. Financial NLP and delivery adapter reproduced "
       f"{previous['reproduced_predictions']} historical predictions (max error {previous['maximum_v2_error']:.8g}).\n\n"
       f"Latest audited session: {market_session}; observed market coverage {coverage}/240 (required 228). Status: {status}.\n\n"
       f"Prospective registrations: V1 {len(records)}, V2 {summary['prospective_v2_signal_dates']}; "
       f"matured V1 dates {ig['matured_v1_dates']}; simulated V1 fills {pg['simulated_fills']}.\n\n"
       "No evidence of independently verified prospective profitability; no real-money execution. "
       "Provider freshness, point-in-time universe bias and benchmark total-return verification remain limitations.\n\n"
       "Daily workflow: after an actual completed exchange session, run PR6 Block 1, then Block 2, then Block 3. "
       "Do not backdate signals or simulated fills. Do not promote V2 based on retrospective comparisons.\n",
       encoding="utf-8")
    members=[SOURCE,pp,sm,OUT/"prospective_status.json",doc]+new_files
    path=P/"checkpoints"/f"QuantResearch_AI_PR6_Final_{now():%Y%m%d_%H%M%S_%f}.zip"
    tmp=path.with_suffix(".tmp.zip")
    hashes={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(hashes,indent=2))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in hashes.items()),"Incremental PR6 checkpoint verified")
    os.replace(tmp,path)
    summary.update(backup_verified=True,backup_path=str(path),backup_sha256=sha(path),
                   backup_files=len(members),backup_size_mb=round(path.stat().st_size/1e6,3),
                   execution_seconds=round(time.time()-started,2),full_project_backup=False)
    save(OUT/"PR6_final_checkpoint_receipt.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR6 IMPLEMENTATION COMPLETE | "+status,flush=True)


if __name__=="__main__":
    run()
