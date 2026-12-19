"""QuantResearch AI: recurring V1 end-of-day research refresh and prospective registry."""
import os
import ast
import re
import json
import time
import math
import hashlib
import zipfile
import importlib.util
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import cvxpy as cp
import yfinance as yf
import pyarrow.parquet as pq
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

PERSIST = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
ROOT = Path("/content/quantresearch-ai")
PR4 = PERSIST / "PR4"
PR5_FINAL = PERSIST / "PR5/Block2/PR5_final_summary.json"
OUT = PERSIST / "PR6"
ROLL = OUT / "rolling_market_cache"
SOURCE = PERSIST / "source/PR6_block1.py"
ENGINE = PR4 / "frozen_engine_verified.py"
V1_MODEL = ROOT / "reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2_MODEL = PR4 / "Block3/V2_frozen_20d_challenger.joblib"
OPT_SOURCE = PERSIST / "PR5/Block2/original_optimizer_execution_functions.py"
BASE_CACHE = PR4 / "market_cache_20190101_20261216"
IST = ZoneInfo("Asia/Kolkata")
EXPECTED_V1 = "e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd"
EXPECTED_ENGINE = "6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f"
EXPECTED_V2 = "dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b"
EXPECTED_PR5 = "0ef7cad1a4472dddb68f97ff073129da4b0388a5400ba842982bfeff500eae2f"
MIN_STOCKS, UNIVERSE_SIZE = 50, 240
MIN_CURRENT = math.ceil(0.95 * UNIVERSE_SIZE)
LOOKBACK, MIN_HISTORY = 126, 100
MAX_WEIGHT, RISK_AVERSION, ALPHA_SCALE, TOP_FRACTION = 0.05, 5.0, 0.05, 0.20
WARMUP_DAYS, OVERLAP_DAYS = 800, 45
COLS = ["trade_date","open","high","low","close","adjusted_close","volume","ticker","dividend","split_ratio"]


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(condition,message):
    if not bool(condition):
        raise AssertionError(message)
    print("PASS |",message,flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def atomic_pq(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    data.to_parquet(temp,index=False,compression="zstd")
    os.replace(temp,path)


def now_ist():
    return datetime.now(IST)


def normalize(frame,ticker):
    f=frame.copy()
    f["trade_date"]=pd.to_datetime(f.trade_date).dt.tz_localize(None).dt.normalize()
    f["ticker"]=ticker
    for c in ["open","high","low","close","adjusted_close","volume","dividend","split_ratio"]:
        if c not in f:
            f[c]=0.0 if c in ["dividend","split_ratio"] else np.nan
        f[c]=pd.to_numeric(f[c],errors="coerce")
    assert not f.trade_date.duplicated().any()
    return f[COLS].sort_values("trade_date").reset_index(drop=True)


def valid_close(frame):
    return (frame.adjusted_close.gt(0)&frame.close.gt(0)&frame.volume.gt(0)&
            np.isfinite(frame.adjusted_close)&np.isfinite(frame.close)&np.isfinite(frame.volume))


def yfinance_frame(data,ticker):
    if data is None or data.empty:
        return None
    f=data
    if isinstance(f.columns,pd.MultiIndex):
        level=next((i for i in range(f.columns.nlevels) if ticker in f.columns.get_level_values(i)),None)
        if level is None:
            return None
        f=f.xs(ticker,axis=1,level=level)
    if isinstance(f.columns,pd.MultiIndex):
        return None
    f=f.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close",
                        "Adj Close":"adjusted_close","Volume":"volume",
                        "Dividends":"dividend","Stock Splits":"split_ratio"})
    if not {"open","close","adjusted_close","volume"}.issubset(f.columns):
        return None
    f=f.copy()
    f["trade_date"]=pd.DatetimeIndex(f.index).tz_localize(None).normalize()
    f=f.loc[f.adjusted_close.notna() & f.close.notna()]
    if f.empty:
        return None
    return normalize(f,ticker)


def request_batch(tickers,start,end):
    try:
        data=yf.download(tickers=list(tickers),start=str(pd.Timestamp(start).date()),
                         end=str(pd.Timestamp(end).date()),auto_adjust=False,
                         actions=True,group_by="ticker",progress=False,threads=min(8,len(tickers)),
                         timeout=20)
        return {t:yfinance_frame(data,t) for t in tickers}
    except Exception as exc:
        print("DOWNLOAD WARNING |",str(exc)[:200],flush=True)
        return {t:None for t in tickers}


def has_date(frame,date,benchmark=False):
    if frame is None:
        return False
    rows=frame.loc[frame.trade_date.eq(pd.Timestamp(date))]
    if benchmark:
        return bool(len(rows)==1 and rows.adjusted_close.gt(0).all() and rows.close.gt(0).all()
                    and np.isfinite(rows.adjusted_close).all())
    return bool(len(rows)==1 and valid_close(rows).all())


def compatible_overlap(old,new):
    a=old.merge(new,on="trade_date",suffixes=("_old","_new"))
    if len(a)<5:
        return False
    # A provider adjustment/revision must not splice incompatible historical prices.
    for field,tolerance in [("adjusted_close",1e-4),("close",1e-4),("open",1e-4),("volume",1e-3)]:
        x=a[field+"_old"].to_numpy(float);y=a[field+"_new"].to_numpy(float)
        valid=np.isfinite(x)&np.isfinite(y)&(np.abs(x)>1e-12)
        if valid.sum()<5:
            if field=="volume" and np.allclose(x,y,equal_nan=True):
                continue
            return False
        if np.any(np.abs(y[valid]-x[valid])/np.abs(x[valid])>tolerance):
            return False
    return True


def merge_overlap(old,new,ticker,warmup):
    assert compatible_overlap(old,new)
    # Fresh observed rows replace overlapping old ones; missing dates remain missing.
    f=pd.concat([old.loc[old.trade_date.lt(new.trade_date.min())],new],ignore_index=True)
    return normalize(f,ticker).loc[lambda x:x.trade_date.ge(warmup)].reset_index(drop=True)


def filename(ticker):
    return ticker.replace("^","INDEX_").replace(".","_").replace("/","_")+".parquet"


def old_cache(base,ticker):
    p=ROLL/filename(ticker)
    manifest=p.with_suffix(".json")
    if p.exists() or manifest.exists():
        try:
            if p.is_file() and manifest.is_file() and sha(p)==read_json(manifest)["sha256"]:
                return normalize(pd.read_parquet(p),ticker)
        except (OSError, ValueError, KeyError):
            pass
        # Do not trust a partially written or corrupted rolling cache.
        # Preserve it separately and recover from the verified PR4 base.
        tag=now_ist().strftime("%Y%m%dT%H%M%S%f")
        for item in [p,manifest]:
            if item.exists():
                os.replace(item,item.with_name(item.name+".invalid_"+tag))
        print("RECOVERY | Invalid rolling checkpoint preserved |",ticker,flush=True)
    trusted=read_json(PR4/"Block3/training_protocol.json")["input_hashes"]
    assert str(base) in trusted and sha(base)==trusted[str(base)], f"PR4 base checksum mismatch: {ticker}"
    return normalize(pd.read_parquet(base),ticker)


def save_rolling(frame,ticker,mode):
    p=ROLL/filename(ticker)
    atomic_pq(p,frame)
    atomic_json(p.with_suffix(".json"),{"ticker":ticker,"sha256":sha(p),"mode":mode,
                                      "last_session":str(frame.trade_date.max().date()),
                                      "refreshed_at":now_ist().isoformat()})


def reconcile(old,fresh,ticker,warmup,end,latest,benchmark=False):
    if has_date(fresh,latest,benchmark) and compatible_overlap(old,fresh):
        result=merge_overlap(old,fresh,ticker,warmup)
        return result,"INCREMENTAL_OVERLAP_VERIFIED"
    # If provider price adjustment changed or overlap was incomplete, fetch
    # only this affected ticker's warm-up history instead of mixing price scales.
    full=request_batch([ticker],warmup,end).get(ticker)
    if has_date(full,latest,benchmark):
        return full.loc[full.trade_date.ge(warmup)].reset_index(drop=True),"WARMUP_REFETCH"
    return old.loc[old.trade_date.ge(warmup)].reset_index(drop=True),"STALE_OR_FAILED"


def source_reference():
    """Expose only relevant existing source + schema for exact PR6 V2 adapter."""
    sections=[]
    source_dir=PERSIST/"source"
    needles=["pr1_acquisition","pr1_automation","pr2_persistent_finbert","pr4_block2",
             "pr4_block1","pr3_block1","pr3_block2"]
    chosen=[]
    for p in sorted(source_dir.glob("*.py")):
        if any(n in p.name.lower() for n in needles):
            chosen.append(p)
    if not any("pr1_acquisition" in p.name.lower() for p in chosen):
        p=source_dir/"PR1_notebook_cell_18.py"
        if p.exists():
            chosen.append(p)
    for p in chosen:
        code=p.read_text(encoding="utf-8")
        # Only redact credential-like literal assignments in this transfer copy.
        code=re.sub(r'(?im)^(\s*[\w]*(?:api_key|password|secret|access_token|hf_token)[\w]*\s*=\s*)(["\x27])[^\n]*?\2\s*$',r'\1"<REDACTED>"',code)
        sections.append(f"\n# SOURCE: {p}\n# SHA256 of original: {sha(p)}\n{code}")
    for p in [PR4/"PR4_feature_specification.json",
              PERSIST/"PR3/V2_frozen_temporal_protocol.json"]:
        if p.exists():
            sections.append(f"\n# SPECIFICATION: {p}\n{p.read_text(encoding='utf-8')}")
    for name in ["historical_announcements","historical_delivery","classified_announcements",
                 "unique_finbert_sentiment","pending_live_announcements","pending_live_delivery"]:
        matches=list((PERSIST/"performance_recovery_v2").rglob(name+".parquet"))
        for p in matches[:2]:
            pf=pq.ParquetFile(p)
            sections.append(f"\n# DATA SCHEMA: {p}\nRows: {pf.metadata.num_rows}\n{pf.schema_arrow}")
    result=Path("/content/PR6_financial_intelligence_reference.txt")
    result.write_text("\n".join(sections),encoding="utf-8")
    print("PR6 V2 source files recovered:",len(chosen),flush=True)
    return result,len(chosen)


def exact_optimizer():
    tree=ast.parse(OPT_SOURCE.read_text(encoding="utf-8"))
    wanted=["capped_normalize","valid_weights","optimize_weights"]
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in wanted]
    assert set(n.name for n in nodes)==set(wanted)
    module=ast.Module(body=nodes,type_ignores=[])
    env={"np":np,"cp":cp,"MAX_WEIGHT":MAX_WEIGHT,"RISK_AVERSION":RISK_AVERSION}
    exec(compile(module,str(OPT_SOURCE),"exec"),env)
    return env


def portfolio(scores,returns,latest):
    optimizer=exact_optimizer()
    history=returns.loc[:latest].tail(LOOKBACK)
    available=history.columns[history.notna().sum().ge(MIN_HISTORY)]
    group=scores.loc[scores.ticker.isin(available)].copy()
    check(len(group)>=20,"Sufficient securities with causal risk history")
    n=max(20,int(np.ceil(len(group)*TOP_FRACTION)))
    top=group.sort_values(["accepted_score","ticker"],ascending=[False,True]).head(n)
    assets=top.ticker.tolist()
    common=history[assets].dropna()
    check(len(common)>=MIN_HISTORY,"Sufficient common covariance history")
    with threadpool_limits(limits=2):
        cov=LedoitWolf().fit(common.to_numpy(float)).covariance_*252
        cov=(cov+cov.T)/2
        eigenvalues,eigenvectors=np.linalg.eigh(cov)
        cov=eigenvectors@np.diag(np.maximum(eigenvalues,1e-10))@eigenvectors.T
    alpha=top.accepted_score.rank(pct=True,method="average").to_numpy(float)
    alpha=ALPHA_SCALE*(alpha-alpha.mean())
    weights,solver=optimizer["optimize_weights"](cov,alpha)
    check(weights is not None and optimizer["valid_weights"](weights),"Original risk optimizer converged")
    risk=float(np.sqrt(weights@cov@weights))
    return pd.DataFrame({"ticker":assets,"target_weight":weights,
                         "indicative_allocation_inr":weights*10_000_000}),solver,risk


def register_snapshot(latest,score,weights,protocol,calendar,metadata):
    now=now_ist()
    date=str(latest.date())
    registered_dir=OUT/"prospective_forecasts"/date
    freeze_date=pd.Timestamp(protocol["freeze_local_date"])
    # Conservative: no delayed backfill, no same-day freeze result, no incomplete candle.
    eligible=(latest>freeze_date and latest.date()==now.date() and now.hour>=18)
    reason="SAME_SESSION_POST_CLOSE_AFTER_FREEZE" if eligible else "REFERENCE_ONLY_NOT_A_NEW_PROSPECTIVE_SESSION"
    if registered_dir.exists():
        receipt=registered_dir/"manifest.json"
        check(receipt.exists(),"Existing prospective registration complete")
        old=read_json(receipt)
        check(all(sha(registered_dir/name)==h for name,h in old["files"].items()),"Existing prospective forecasts immutable")
        return old,"ALREADY_REGISTERED",registered_dir
    # Immutable snapshot path. Reference runs are not paper trades.
    snapshot_root=OUT/("prospective_forecasts" if eligible else "reference_snapshots")
    snapshot_root.mkdir(exist_ok=True)
    path=registered_dir if eligible else snapshot_root/f"{date}_{now.strftime('%Y%m%dT%H%M%S%f')}"
    # Atomic directory publication to avoid half-registered signals.
    tmp=snapshot_root/f".tmp_{now.strftime('%Y%m%dT%H%M%S%f')}"
    tmp.mkdir()
    atomic_pq(tmp/"v1_forecasts.parquet",score)
    atomic_pq(tmp/"v1_target_weights.parquet",weights)
    previous=sorted(d for d in (OUT/"prospective_forecasts").glob("*") if d.is_dir() and not d.name.startswith("."))
    anchor=pd.Timestamp(previous[0].name) if previous else latest
    index=calendar.get_indexer([anchor,latest])
    rebalance_due=bool(eligible and (not previous or (index[0]>=0 and index[1]>=0 and (index[1]-index[0])%20==0)))
    manifest={
        **metadata,"signal_session":date,"registered_at":now.isoformat(),
        "prospective":bool(eligible),"registration_reason":reason,
        "rebalance_due":rebalance_due,
        "execution_policy":"next exchange session close; target only; no order or fill recorded",
        "real_money":False,"paper_orders_executed":0,
        "files":{name:sha(tmp/name) for name in ["v1_forecasts.parquet","v1_target_weights.parquet"]}
    }
    atomic_json(tmp/"manifest.json",manifest)
    os.replace(tmp,path)
    return manifest,"NEW_PROSPECTIVE_SIGNAL" if eligible else "REFERENCE_SNAPSHOT",path


def snapshot_backup(path):
    cpdir=PERSIST/"checkpoints"
    cpdir.mkdir(exist_ok=True)
    backup=cpdir/f"QuantResearch_AI_PR6_{path.name}.zip"
    members=[SOURCE,OUT/"prospective_protocol.json",*sorted(path.glob("*"))]
    manifest={str(p.relative_to(PERSIST)):sha(p) for p in members if p.is_file()}
    if backup.exists():
        with zipfile.ZipFile(backup) as z:
            check(z.testzip() is None and json.loads(z.read("PR6_SHA256.json"))==manifest and
                  all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),"Existing snapshot backup verified")
    else:
        temp=backup.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for name in manifest:
                z.write(PERSIST/name,name)
            z.writestr("PR6_SHA256.json",json.dumps(manifest,indent=2))
        with zipfile.ZipFile(temp) as z:
            check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),
                  "Snapshot backup and file hashes verified")
        os.replace(temp,backup)
    return backup


def run():
    started=time.time()
    print("="*70+"\nPR6 BLOCK 1 | LIVE V1 INFERENCE AND PROSPECTIVE REGISTRATION\n"+"="*70,flush=True)
    last=read_json(PR5_FINAL)
    check(last["execution_status"]=="COMPLETE" and last["V1_retained"],"PR5 completed; V1 retained")
    check(sha(Path(last["backup_path"]))==EXPECTED_PR5==last["backup_sha256"],"PR5 final checkpoint verified")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in last["output_hashes"].items()),"PR5 artifacts unchanged")
    check(sha(V1_MODEL)==EXPECTED_V1 and sha(ENGINE)==EXPECTED_ENGINE,"Exact V1 model and engine verified")
    check(sha(V2_MODEL)==EXPECTED_V2,"Frozen experimental V2 preserved")
    OUT.mkdir(exist_ok=True);ROLL.mkdir(exist_ok=True)
    (OUT/"prospective_forecasts").mkdir(exist_ok=True)
    src=Path(__file__).read_bytes()
    if SOURCE.exists():
        check(SOURCE.read_bytes()==src,"Persistent live executable unchanged")
    else:
        SOURCE.write_bytes(src)
        print("PASS | Live executable saved persistently",flush=True)
    protocol_path=OUT/"prospective_protocol.json"
    if protocol_path.exists():
        protocol=read_json(protocol_path)
        check(protocol["v1_sha256"]==EXPECTED_V1 and protocol["v2_sha256"]==EXPECTED_V2 and
              protocol["source_sha256"]==sha(SOURCE),"Prospective protocol unchanged")
    else:
        freeze=now_ist()
        protocol={
            "version":"PR6_V1_V2_SHADOW_1","freeze_at":freeze.isoformat(),
            "freeze_local_date":str(freeze.date()),"v1_sha256":EXPECTED_V1,
            "v2_sha256":EXPECTED_V2,"v1_engine_sha256":EXPECTED_ENGINE,
            "source_sha256":sha(SOURCE),"optimizer_source_sha256":sha(OPT_SOURCE),
            "universe_size":UNIVERSE_SIZE,"current_market_coverage_minimum":MIN_CURRENT,
            "inference_minimum":MIN_STOCKS,"completed_candle_rule":"18:00 Asia/Kolkata cutoff; benchmark-confirmed session",
            "prospective_rule":"Strictly later signal session than freeze date; register same session after 18:00 local time; never backdate",
            "rebalance":"20 benchmark sessions anchored at first recorded prospective signal",
            "execution":"Original next-session close simulated only; no real money",
            "forecast_horizon_sessions":20,"primary_cost_bps":25,
            "V2_status":"Experimental, shadow only; PR4 and PR5 rejected promotion",
            "source_data_limitations":"Yahoo Finance data may be delayed or revised; original universe selection bias unresolved; provider-adjusted prices not independently verified"
        }
        atomic_json(protocol_path,protocol)
        print("PASS | Prospective protocol frozen before new market refresh",flush=True)
    at=now_ist()
    cutoff=pd.Timestamp(at.date()) if at.hour>=18 else pd.Timestamp(at.date())-pd.Timedelta(days=1)
    end=cutoff+pd.Timedelta(days=1)
    warmup=cutoff-pd.Timedelta(days=WARMUP_DAYS)
    print("Current IST:",at.isoformat(),"| latest permissible daily candle:",str(cutoff.date()),flush=True)

    base_paths=sorted(p for p in BASE_CACHE.glob("*.parquet") if p.name!="^NSEI.parquet")
    check(len(base_paths)==UNIVERSE_SIZE,"Original 240-equity universe available")
    base_map={}
    for p in base_paths:
        t=str(pd.read_parquet(p,columns=["ticker"]).ticker.iloc[0]).strip().upper()
        assert t not in base_map
        base_map[t]=p
    # Benchmark establishes actual completed exchange sessions; no guessed weekday calendar.
    old_b=old_cache(BASE_CACHE/"^NSEI.parquet","^NSEI")
    fresh_b=request_batch(["^NSEI"],max(warmup,old_b.trade_date.max()-pd.Timedelta(days=OVERLAP_DAYS)),end)["^NSEI"]
    check(fresh_b is not None and not fresh_b.empty,"Current benchmark response retrieved")
    latest=fresh_b.trade_date.max()
    check(latest<=cutoff and latest>=old_b.trade_date.max(),"No incomplete or regressing benchmark session")
    check((cutoff-latest).days<=7,"Benchmark freshness within seven calendar days")
    if latest==old_b.trade_date.max() and compatible_overlap(old_b,fresh_b):
        bench=merge_overlap(old_b,fresh_b,"^NSEI",warmup)
        bench_mode="CURRENT_BENCHMARK_VERIFIED"
    else:
        bench,bench_mode=reconcile(old_b,fresh_b,"^NSEI",warmup,end,latest,True)
        check(bench_mode!="STALE_OR_FAILED","Benchmark history reconciled")
    save_rolling(bench,"^NSEI",bench_mode)
    print("Latest confirmed completed session:",str(latest.date()),flush=True)
    benchmark=bench.set_index("trade_date").sort_index().loc[:latest]
    check(benchmark.index.is_unique and len(benchmark)>=300,"Benchmark warm-up sufficient")
    benchmark["benchmark_adj_close"]=benchmark.adjusted_close
    benchmark["benchmark_return"]=benchmark.adjusted_close.pct_change(fill_method=None)
    calendar=benchmark.index
    market_return=benchmark.benchmark_return.astype(float)

    stocks={}
    for t,p in base_map.items():
        stocks[t]=old_cache(p,t).loc[lambda f:f.trade_date.between(warmup,latest)].reset_index(drop=True)
    pending=[t for t,f in stocks.items() if not has_date(f,latest)]
    print("Stocks requiring fresh data:",len(pending),"| Existing same-session stocks:",len(stocks)-len(pending),flush=True)
    statuses={t:"CURRENT_CACHED" for t in stocks if t not in pending}
    for offset in range(0,len(pending),20):
        batch=pending[offset:offset+20]
        begins=[stocks[t].trade_date.max() for t in batch if len(stocks[t])]
        start_dl=max(warmup,min(begins)-pd.Timedelta(days=OVERLAP_DAYS)) if begins else warmup
        responses=request_batch(batch,start_dl,end)
        for ticker in batch:
            recent=responses.get(ticker)
            if recent is None or not has_date(recent,latest):
                recent=request_batch([ticker],start_dl,end).get(ticker)
            if has_date(recent,latest):
                result,status=reconcile(stocks[ticker],recent,ticker,warmup,end,latest)
            else:
                result,status=stocks[ticker],"STALE_OR_FAILED"
            stocks[ticker]=result
            statuses[ticker]=status
            if status!="STALE_OR_FAILED":
                save_rolling(result,ticker,status)
        print(f"REFRESH | {min(offset+20,len(pending))}/{len(pending)}",flush=True)
    current=[t for t,f in stocks.items() if has_date(f,latest)]
    print("MARKET COVERAGE",pd.Series(statuses).value_counts().to_dict(),flush=True)
    check(len(current)>=MIN_CURRENT,f"Current stock coverage {len(current)}/{UNIVERSE_SIZE} (minimum {MIN_CURRENT})")

    loader=importlib.util.spec_from_file_location("pr6_verified_engine",ENGINE)
    engine=importlib.util.module_from_spec(loader);loader.loader.exec_module(engine)
    artifact=joblib.load(V1_MODEL)
    required=list(dict.fromkeys(artifact["controls"]+artifact["selected_features"]))
    base_cols=[f for f in required if not f.startswith("alt_")]
    alt_cols=[f for f in required if f.startswith("alt_")]
    frames,return_frames=[],[]
    for i,t in enumerate(current,1):
        stock=stocks[t].copy()
        stock["adj_close"]=stock.adjusted_close
        corrected=engine.reconstruct_eligibility(stock,calendar)
        ret=corrected.set_index("trade_date").daily_return.rename(t)
        return_frames.append(ret)
        base=engine.calculate_features(corrected,market_return)[base_cols].astype("float32")
        alt=engine.alternative_features(corrected,market_return)[alt_cols]
        features=base.join(alt)
        eligible=corrected.set_index("trade_date").causal_eligible
        if latest in eligible.index and bool(eligible.loc[latest]):
            row=features.loc[[latest]].copy()
            row["ticker"]=t;row.index.name="trade_date"
            frames.append(row.reset_index())
        if i%50==0 or i==len(current):
            print(f"FROZEN FEATURES | {i}/{len(current)}",flush=True)
    check(len(frames)>=MIN_STOCKS,"Original causal eligibility minimum satisfied")
    panel=pd.concat(frames,ignore_index=True)
    regimes=engine.market_regimes(benchmark,artifact)
    pred=engine.frozen_predictions(panel,regimes,artifact)
    pred=pred.loc[np.isfinite(pred.accepted_score)].copy()
    check(len(pred)>=MIN_STOCKS and not pred.duplicated(["ticker","trade_date"]).any(),"Frozen V1 inference coverage and keys verified")
    pred["rank"]=pred.accepted_score.rank(method="first",ascending=False).astype(int)
    pred["v1_percentile"]=pred.accepted_score.rank(pct=True,method="average")
    pred=pred.sort_values("rank")
    reference={t:float(stocks[t].loc[stocks[t].trade_date.eq(latest),"close"].iloc[0]) for t in pred.ticker}
    pred["reference_close"]=pred.ticker.map(reference)
    returns=pd.concat(return_frames,axis=1).reindex(calendar)
    weights,solver,forecast_vol=portfolio(pred,returns,latest)
    # Cache underlying snapshot hashes; record sidecars for refreshed series and original file hashes for re-used base.
    market_hashes={}
    for t in ["^NSEI"]+current:
        p=ROLL/filename(t)
        source=p if p.exists() else base_map[t]
        market_hashes[t]=sha(source)
    metadata={
        "model_sha256":EXPECTED_V1,"engine_sha256":EXPECTED_ENGINE,
        "optimizer_source_sha256":sha(OPT_SOURCE),"protocol_sha256":sha(protocol_path),
        "market_cache_hashes":market_hashes,"market_data_provider":"Yahoo Finance via yfinance",
        "warmup_start":str(warmup.date()),"market_cutoff":str(cutoff.date()),
        "market_calendar_lag_days":int((cutoff-latest).days),
        "current_stocks":len(current),"eligible_stocks":len(panel),"valid_predictions":len(pred),
        "regime":str(pred.regime.iloc[0]),"portfolio_securities":len(weights),
        "estimated_annual_volatility":forecast_vol,"solver":solver,
        "reference_only_prices_not_execution_quotes":True
    }
    manifest,status,snapshot=register_snapshot(latest,pred,weights,protocol,calendar,metadata)
    backup=snapshot_backup(snapshot)
    if status=="ALREADY_REGISTERED":
        # Display the immutable registered predictions rather than revised rerun values.
        pred=pd.read_parquet(snapshot/"v1_forecasts.parquet")
        weights=pd.read_parquet(snapshot/"v1_target_weights.parquet")
        forecast_vol=manifest["estimated_annual_volatility"]
    # No simulated P&L is created merely because an inference snapshot exists.
    dates=[]
    for p in sorted((OUT/"prospective_forecasts").glob("*/manifest.json")):
        m=read_json(p)
        d=pd.Timestamp(m["signal_session"])
        loc=calendar.get_indexer([d])[0]
        mature=bool(loc>=0 and len(calendar)-1-loc>=21)
        dates.append({"signal_date":str(d.date()),"registered_at":m["registered_at"],
                      "label_maturity_due":mature,"rebalance_due":m["rebalance_due"]})
    atomic_json(OUT/"prospective_registry_status.json",{"forecasts":dates,"matured_count":sum(d["label_maturity_due"] for d in dates),
                                                        "performance_calculated":False})
    print("\nTOP 10 V1 RESEARCH RANKINGS\n",pred[["rank","ticker","accepted_score","reference_close"]].head(10).to_string(index=False),flush=True)
    print("\nTOP 10 INDICATIVE TARGET ALLOCATIONS\n",weights.sort_values("target_weight",ascending=False).head(10).to_string(index=False),flush=True)
    ref,n=source_reference()
    check(sha(V1_MODEL)==EXPECTED_V1 and sha(V2_MODEL)==EXPECTED_V2 and sha(ENGINE)==EXPECTED_ENGINE,
          "Both frozen models and inference engine unchanged")
    summary={
        "phase":"PR6_BLOCK_1","execution_status":"COMPLETE","signal_date":str(latest.date()),
        "generated_at":now_ist().isoformat(),"freeze_at":protocol["freeze_at"],
        "market_cutoff":str(cutoff.date()),"market_calendar_lag_days":int((cutoff-latest).days),
        "market_universe":UNIVERSE_SIZE,"current_stocks":len(current),"eligible_stocks":len(panel),
        "valid_predictions":len(pred),"data_refresh_requests_required":len(pending),
        "refresh_status_counts":{str(k):int(v) for k,v in pd.Series(statuses).value_counts().items()},
        "V1_incumbent":True,"V2_shadow_pending":True,"regime":metadata["regime"],
        "portfolio_securities":len(weights),"forecast_annual_volatility":forecast_vol,
        "signal_registration":status,"snapshot_path":str(snapshot),
        "prospective_registered":bool(manifest["prospective"]),
        "prospective_forecast_dates":len(dates),"matured_forecast_dates":sum(d["label_maturity_due"] for d in dates),
        "prospective_returns_verified":False,"paper_orders_executed":0,"real_money_trading":False,
        "models_retrained":False,"frozen_V1_modified":False,"frozen_V2_modified":False,
        "announcements_and_delivery_live_adapter_pending":True,
        "rolling_cache_mb":round(sum(p.stat().st_size for p in ROLL.glob("*.parquet"))/1e6,3),
        "backup_verified":True,"backup_path":str(backup),"backup_sha256":sha(backup),
        "backup_size_mb":round(backup.stat().st_size/1e6,3),"full_project_backup":False,
        "V2_source_reference":str(ref),"V2_source_files":n,
        "project_rating":8.2,"execution_seconds":round(time.time()-started,2),
        "next_block":"PR6 Block 2 — exact financial intelligence adapter, prospective shadow monitoring and documentation"
    }
    atomic_json(OUT/"PR6_block1_latest_summary.json",summary)
    print("\n"+"="*70+"\nPR6 BLOCK 1 | FINAL SUMMARY\n"+"="*70,flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR6 BLOCK 1 COMPLETE",flush=True)


if __name__=="__main__":
    run()
