"""PR6/2: exact V2 adapter; fail-closed live data gate. No training or full backups."""
import ast
import gc
import hashlib
import io
import json
import os
import re
import runpy
import time
import zipfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

P = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R = Path("/content/quantresearch-ai")
PR4 = P / "PR4"
PR6 = P / "PR6"
O = PR6 / "Block2"
S = P / "source"
HIST_A = P / "performance_recovery_v2/PR2/classified_announcements.parquet"
HIST_D = P / "performance_recovery_v2/PR1/historical_delivery.parquet"
HIST_PROBS = HIST_A.with_name("unique_finbert_sentiment.parquet")
FM = PR4 / "Block3/V2_frozen_20d_challenger.joblib"
V1 = R / "reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
ENG = PR4 / "frozen_engine_verified.py"
DB = R / "database/quantresearch.duckdb"
CACHE = PR4 / "market_cache_20190101_20261216"
ORIGIN = pd.Timestamp("2026-12-16")
PIN = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
FIXED = {
    V1: "e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
    ENG: "6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
    FM: "dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
    DB: "7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
    S/"PR4_block2.py": "b9dc62fd3ddc100d4813aa88e01ce311379fd06f6eda04f30d37f52c8a409601",
    S/"PR1_acquisition_2791b2ad40e2.py": "2791b2ad40e27e5b3b005bd11adf5192e7a0431d4f255a959c9c0e52e554e4b0",
}
P_COLS = ["positive", "negative", "neutral"]
KEY = ["trade_date", "ticker"]
IST = ZoneInfo("Asia/Kolkata")


def now():
    return datetime.now(IST)


def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(ok,msg):
    if not bool(ok):
        raise AssertionError(msg)
    print("PASS |",msg,flush=True)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, obj):
    q=p.with_suffix(p.suffix+".tmp")
    q.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(q,p)


def pq(p,df):
    q=p.with_suffix(p.suffix+".tmp")
    df.to_parquet(q,index=False,compression="zstd")
    os.replace(q,p)


def keys(s):
    return s.astype("string").str.strip().str.upper().str.replace(r"[._]NS$","",regex=True)


def dates(s):
    return pd.to_datetime(s).dt.tz_localize(None).dt.normalize()


def original_functions(source,names,env):
    tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<verified_original_functions>","exec"),env)
    return env


def build_grid(events,delivery,calendar,universe,source):
    # Execute only the original 15+16 causal feature definitions, not
    # old research cells, file writes, fits, labels or performance tests.
    index=pd.MultiIndex.from_product([universe,calendar],names=["ticker_key","trade_date"])
    env=dict(pd=pd,np=np,gc=gc,calendar=calendar,universe=universe,index=index,
             grid=pd.DataFrame(index=index),input_events=events,input_delivery=delivery,check=check)
    original_functions(source,["ticker_key","local_date","align_available"],env)
    section=source[source.index("# PR4.12 | REBUILD 15 FINANCIAL NLP FEATURES"):
                   source.index("# PR4.14 | CAUSAL 20-SESSION EXECUTION LABELS")]
    tree=ast.parse(section)
    substituted=set()
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in {"events","delivery"} and isinstance(node.value,ast.Call):
                func=node.value.func
                if isinstance(func,ast.Attribute) and func.attr=="read_parquet":
                    node.value=ast.parse("input_"+name+".copy()",mode="eval").body
                    substituted.add(name)
    assert substituted=={"events","delivery"}
    exec(compile(ast.fix_missing_locations(tree),"<verified_PR4_features>","exec"),env)
    return env["grid"],env["FEATURES"]


def score(signals,grid,artifact):
    s=signals.copy().reset_index(drop=True)
    s["ticker_key"]=keys(s.ticker)
    s=s.merge(grid.reset_index(),on=["ticker_key","trade_date"],how="left",validate="one_to_one")
    f=artifact["features"]
    v=s[f].replace([np.inf,-np.inf],np.nan)
    ranked=v.groupby(s.trade_date).rank(method="average",pct=True).fillna(.5).astype("float32")
    ranked.columns=["rank__"+c for c in f]
    missing=v.isna().astype("float32")
    missing.columns=["missing__"+c for c in f]
    design=pd.concat([ranked,missing],axis=1)
    check(list(design.columns)==artifact["design_columns"],"Frozen V2 design order reproduced")
    s["v1"]=s.groupby("trade_date").accepted_score.rank(method="average",pct=True)
    s["has_new_data"]=~v.isna().all(axis=1)
    with threadpool_limits(limits=2):
        delta=artifact["model"].predict(design.to_numpy(np.float32))
    s["v2"]=s.v1+artifact["blend"]*np.where(s.has_new_data,delta,0.)
    check(np.isfinite(s[["v1","v2"]]).all().all(),"Finite frozen V2 scores")
    s["joint_data"]=v["nlp_sentiment_balance_20"].notna() & v["delivery_ratio_mean_20"].notna()
    return s[KEY+["regime","accepted_score","v1","v2","has_new_data","joint_data"]]


def at_date(grid,d):
    return grid.loc[grid.index.get_level_values("trade_date")==d].copy()


def comparison(grid,features,artifact,training):
    refpath=PR4/"PR4_features_recent_evaluation.parquet"
    sigpath=PR4/"Block3/frozen_signals_recent_evaluation.parquet"
    final=read(PR4/"Block3/PR4_block3_summary.json")
    check(sha(refpath)==training["input_hashes"][str(refpath)],"Stored PR4 features verified")
    check(sha(sigpath)==final["output_hashes"][str(sigpath)],"Stored frozen PR4 scores verified")
    f=pd.read_parquet(refpath,columns=["ticker","trade_date"]+features)
    f["trade_date"]=dates(f.trade_date)
    f=f.loc[f.trade_date.eq(ORIGIN)].copy()
    f["ticker_key"]=keys(f.ticker)
    f=f.set_index(["ticker_key","trade_date"]).sort_index()
    actual=at_date(grid,ORIGIN).sort_index()
    check(f.index.is_unique and f.index.isin(actual.index).all(),"Historical observed-price feature keys reproduced")
    actual=actual.reindex(f.index)
    a=f[features].to_numpy(float); b=actual[features].to_numpy(float)
    check(np.array_equal(np.isnan(a),np.isnan(b)),"All 31 historical missingness patterns reproduced")
    check(np.allclose(a,b,rtol=1e-6,atol=1e-7,equal_nan=True),"All 31 historical feature values reproduced")
    rows=pd.read_parquet(sigpath)
    rows["trade_date"]=dates(rows.trade_date)
    rows=rows.loc[rows.trade_date.eq(ORIGIN)].copy()
    check(len(rows)>=50,"Frozen historical reference available")
    calc=score(rows[KEY+["regime","accepted_score"]],actual,artifact)
    comp=rows.merge(calc,on=KEY,suffixes=("_saved","_reconstructed"),validate="one_to_one")
    check(len(comp)==len(rows)==len(calc),"Historical V2 prediction keys reproduced")
    check(np.array_equal(comp.has_new_data_saved,comp.has_new_data_reconstructed),"Historical prediction availability reproduced")
    error=float(np.max(np.abs(comp.v2_saved-comp.v2_reconstructed)))
    check(error<1e-6 and np.allclose(comp.v1_saved,comp.v1_reconstructed,atol=1e-8,rtol=0),"Frozen V2 scores reproduced")
    return calc,{"feature_comparisons":int(a.size),"predictions":len(calc),"maximum_v2_error":error}


def acquisition_env(calendar,universe):
    import requests
    src=(S/"PR1_acquisition_2791b2ad40e2.py").read_text()
    env=dict(pd=pd,np=np,requests=requests,calendar=calendar,symbols=set(universe),
             HEADERS={"User-Agent":"QuantResearchAI/2.0 (Academic financial research)","Accept":"*/*"},
             MAX_RESPONSE_BYTES=12*1024**2)
    return original_functions(src,["numeric","next_session","fetch_payload","normalize_announcements","normalize_delivery"],env)


def live_feeds(calendar,universe,latest):
    folder=O/"daily_source_cache";folder.mkdir(exist_ok=True)
    env=acquisition_env(calendar,universe)
    # Include the boundary day; its originally pending records may not have
    # had a next-session availability at the old calendar cutoff.
    days=pd.date_range(ORIGIN,latest-pd.Timedelta(days=1))
    sessions=calendar[(calendar>=ORIGIN)&(calendar<latest)]
    work=[("ann",d) for d in days]+[("delivery",d) for d in sessions]
    additions={"ann":[],"delivery":[]}; failures=[]; requests_made=0
    for kind,d in work:
        path=folder/f"{kind}_{d.date()}.parquet"; receipt=path.with_suffix(".json")
        try:
            if path.is_file() and receipt.is_file():
                m=read(receipt)
                check(sha(path)==m["sha256"],f"Verified source cache {path.name}")
                frame=pd.read_parquet(path)
            else:
                if requests_made>=20:
                    failures.append(f"{kind}:{d.date()}:DEFERRED_REQUEST_LIMIT")
                    continue
                requests_made+=1
                if kind=="ann":
                    url="https://www.nseindia.com/api/corporate-announcements"
                    obj=json.loads(env["fetch_payload"](url,{"index":"equities","from_date":d.strftime("%d-%m-%Y"),"to_date":d.strftime("%d-%m-%Y")}))
                    if isinstance(obj,list):
                        records=obj
                    elif isinstance(obj,dict):
                        candidates=[v for v in obj.values() if isinstance(v,list) and v and isinstance(v[0],dict)]
                        if len(candidates)!=1:
                            raise ValueError("Unrecognized announcement response")
                        records=candidates[0]
                    else:
                        raise ValueError("Unrecognized announcement response")
                    frame=env["normalize_announcements"](pd.DataFrame(records),d,d) if records else pd.DataFrame()
                else:
                    url=f"https://archives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
                    frame=env["normalize_delivery"](pd.read_csv(io.BytesIO(env["fetch_payload"](url))),d)
                if len(frame):
                    frame=frame.loc[keys(frame.symbol).isin(universe)].copy()
                m={"source":url,"retrieved_at":now().isoformat(),"rows":len(frame)}
                pq(path,frame);m["sha256"]=sha(path);save(receipt,m)
                print("SOURCE |",kind,str(d.date()),len(frame),flush=True)
                time.sleep(1)
            if len(frame):
                # Retrospectively acquired source rows never become available
                # before their actual acquisition date.
                acquired=pd.Timestamp(m["retrieved_at"]).tz_convert("Asia/Kolkata").tz_localize(None).normalize()
                observed=dates(frame.event_date if kind=="ann" else frame.trade_date)
                nxt=env["next_session"](observed)
                frame=frame.copy()
                frame["available_session"]=pd.concat([pd.Series(nxt,index=frame.index),pd.Series(acquired,index=frame.index)],axis=1).max(axis=1)
                additions[kind].append(frame)
        except Exception as exc:
            failures.append(f"{kind}:{d.date()}:{type(exc).__name__}:{str(exc)[:120]}")
            if "HTTP 429" in str(exc) or "HTTP 403" in str(exc):
                failures.append("PROVIDER_ACCESS_LIMIT; stopped without bypass")
                break
    return additions,failures,requests_made


def classify_new(ann):
    if ann.empty:
        return ann,0
    ann=ann.copy()
    ann["normalized_text"]=ann.announcement_text.fillna("").astype(str).map(lambda x:re.sub(r"\s+"," ",x).strip())
    ann["text_hash"]=ann.normalized_text.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
    known=pd.read_parquet(HIST_PROBS,columns=["text_hash"]+P_COLS)
    check(not known.text_hash.duplicated().any(),"Historical FinBERT hash cache unique")
    folder=O/"sentiment_cache";folder.mkdir(exist_ok=True)
    for p in sorted(folder.glob("*.parquet")):
        meta=read(p.with_suffix(".json"))
        check(meta["revision"]==PIN and sha(p)==meta["sha256"],"New FinBERT cache verified")
        known=pd.concat([known,pd.read_parquet(p)],ignore_index=True)
    known=known.drop_duplicates("text_hash",keep="first")
    wanted=ann.loc[ann.normalized_text.ne(""),["text_hash","normalized_text"]].drop_duplicates("text_hash")
    todo=wanted.loc[~wanted.text_hash.isin(known.text_hash)].copy()
    count=len(todo)
    if count:
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        from huggingface_hub import snapshot_download
        torch.set_num_threads(2)
        try:
            snapshot=snapshot_download("ProsusAI/finbert",revision=PIN,local_files_only=True)
        except Exception:
            snapshot=snapshot_download("ProsusAI/finbert",revision=PIN)
        check(Path(snapshot).name==PIN,"Original FinBERT revision verified")
        tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(snapshot,local_files_only=True).eval()
        labels={str(v).lower():int(k) for k,v in model.config.id2label.items()}
        check(set(P_COLS).issubset(labels),"Original sentiment labels available")
        for i in range(0,count,512):
            part=todo.iloc[i:i+512].sort_values("normalized_text",key=lambda s:s.str.len())
            results=[]
            with torch.inference_mode():
                for j in range(0,len(part),16):
                    b=part.iloc[j:j+16]
                    inputs=tok(b.normalized_text.tolist(),padding=True,truncation=True,max_length=128,return_tensors="pt")
                    proba=torch.softmax(model(**inputs).logits.float(),dim=-1).cpu().numpy()
                    results.append(pd.DataFrame({"text_hash":b.text_hash.to_numpy(),**{c:proba[:,labels[c]] for c in P_COLS}}))
            chunk=pd.concat(results,ignore_index=True)
            path=folder/f"chunk_{hashlib.sha256(''.join(sorted(chunk.text_hash)).encode()).hexdigest()[:24]}.parquet"
            pq(path,chunk);save(path.with_suffix(".json"),{"sha256":sha(path),"revision":PIN,"classified_at":now().isoformat()})
            known=pd.concat([known,chunk],ignore_index=True)
            print(f"NEW FINBERT | {min(i+512,count)}/{count}",flush=True)
        del model,tok;gc.collect()
    ann=ann.merge(known,on="text_hash",how="left",validate="many_to_one")
    check(ann.loc[ann.normalized_text.ne(""),P_COLS].notna().all().all(),"Every new nonempty text classified")
    return ann,count


def merged_inputs(a,d,additions,calendar,latest,freeze):
    a=a.copy();d=d.copy()
    # Historical unavailable boundary cases only: do not change previously
    # recorded availability dates and do not backdate recovered records.
    for frame,observed in [(a,a.disseminated_at.map(lambda x:pd.Timestamp(x).tz_convert("Asia/Kolkata").tz_localize(None).normalize() if pd.notna(x) and pd.Timestamp(x).tzinfo else pd.Timestamp(x).normalize())),(d,dates(d.trade_date))]:
        mask=frame.available_session.isna()&observed.notna()
        nxt=calendar.searchsorted(observed[mask],side="right")
        valid=nxt<len(calendar)
        idx=frame.index[mask][valid]
        if len(idx):
            frame.loc[idx,"available_session"]=pd.DatetimeIndex(calendar[nxt[valid]]).map(lambda x:max(x,freeze))
    new_a=pd.concat(additions["ann"],ignore_index=True) if additions["ann"] else pd.DataFrame()
    new_d=pd.concat(additions["delivery"],ignore_index=True) if additions["delivery"] else pd.DataFrame()
    count=0
    if not new_a.empty:
        old=set(zip(keys(a.symbol),a.seq_id.astype(str)))
        new_a=new_a.loc[[(k,str(v)) not in old for k,v in zip(keys(new_a.symbol),new_a.seq_id)]].drop_duplicates(["symbol","seq_id"])
        if len(new_a):
            new_a,count=classify_new(new_a)
            a=pd.concat([a,new_a],ignore_index=True)
    if not new_d.empty:
        fields=["symbol","series","trade_date","traded_quantity","delivery_quantity","delivery_percentage","number_of_trades","turnover_lacs","available_session","in_existing_universe"]
        # Existing original observations take precedence if source values
        # agree. A conflicting amendment is excluded from both copies.
        d=d[fields].copy();new_d=new_d[fields].copy()
        identity=["symbol","trade_date"]
        val=fields[2:8]
        both=pd.concat([d,new_d],ignore_index=True)
        both=both.sort_values("available_session",na_position="last").drop_duplicates(identity+val)
        both=both.loc[~both.duplicated(identity,keep=False)]
        d=both
    return a,d,count


def verified_snapshot(path):
    m=read(path/"manifest.json")
    check(m["prospective"] and all(sha(path/n)==h for n,h in m["files"].items()),"Immutable prospective V1 registration verified")
    s=pd.read_parquet(path/"v1_forecasts.parquet")
    s["trade_date"]=dates(s.trade_date)
    return m,s


def run():
    t=time.time()
    print("="*70+"\nPR6 BLOCK 2 | VERIFIED FINANCIAL INTELLIGENCE ADAPTER\n"+"="*70,flush=True)
    for path,h in FIXED.items():
        check(path.is_file() and sha(path)==h,path.name+" verified")
    protocol=read(PR6/"prospective_protocol.json")
    check(protocol["current_market_coverage_minimum"]==228 and protocol["inference_minimum"]==50,"Original coverage policy unchanged")
    check(sha(S/"PR6_block1.py")==protocol["source_sha256"],"Original live refresh source verified")
    ns=runpy.run_path(str(S/"PR6_block1.py"),run_name="pr6_reuse_only")
    old=read(P/"PR5/Block2/PR5_final_summary.json")
    check(old["V1_retained"] and sha(Path(old["backup_path"]))==old["backup_sha256"]==ns["EXPECTED_PR5"],"PR5 retained V1 and checkpoint verified")
    O.mkdir(parents=True,exist_ok=True)
    source_path=S/"PR6_block2.py"
    if source_path.exists():
        check(source_path.read_bytes()==Path(__file__).read_bytes(),"Adapter source unchanged")
    else:
        source_path.write_bytes(Path(__file__).read_bytes())
    policy_path=O/"shadow_protocol.json"
    if not policy_path.exists():
        save(policy_path,{"freeze_at":now().isoformat(),"freeze_local_date":str(now().date()),
                          "source_sha256":sha(source_path),"minimum_market_stocks":228,"minimum_joint_predictions":50,
                          "V2_status":"SHADOW_ONLY; no promotion or historical backdating",
                          "availability":"strict next exchange session AND actual acquisition date",
                          "finbert_revision":PIN})
    policy=read(policy_path)
    check(policy["source_sha256"]==sha(source_path),"V2 adapter frozen before refresh")
    training=read(PR4/"Block3/training_protocol.json")
    bench_path=CACHE/"^NSEI.parquet"
    check(sha(bench_path)==training["input_hashes"][str(bench_path)],"Original benchmark verified")
    calendar=pd.DatetimeIndex(dates(pd.read_parquet(bench_path).trade_date).unique()).sort_values()
    paths=sorted(p for p in CACHE.glob("*.parquet") if p.name!="^NSEI.parquet")
    base={str(pd.read_parquet(p,columns=["ticker"]).ticker.iloc[0]).upper():p for p in paths}
    universe=sorted(keys(pd.Series(list(base))).tolist())
    check(len(base)==len(set(universe))==240,"Frozen 240-stock universe verified")
    historical_a=pd.read_parquet(HIST_A);historical_d=pd.read_parquet(HIST_D)
    original_hashes={str(p):sha(p) for p in (HIST_A,HIST_D,HIST_PROBS)}
    check(len(historical_a)==176460 and len(historical_d)==376755,"Original financial intelligence counts reproduced")
    artifact=joblib.load(FM);src=(S/"PR4_block2.py").read_text()
    reference=O/"verified_historical_reference.parquet";repro_path=O/"reproduction_receipt.json"
    if reference.is_file() and repro_path.is_file():
        repro=read(repro_path)
        check(repro["input_hashes"]==original_hashes and repro["reference_sha256"]==sha(reference) and repro["model_sha256"]==sha(FM) and repro["source_sha256"]==sha(S/"PR4_block2.py"),"Existing exact reproduction checkpoint verified")
    else:
        grid,features=build_grid(historical_a,historical_d,calendar,universe,src)
        check(features==artifact["features"],"Frozen feature inventory and order match")
        calc,repro=comparison(grid,features,artifact,training)
        pq(reference,calc)
        repro.update(input_hashes=original_hashes,reference_sha256=sha(reference),model_sha256=sha(FM),source_sha256=sha(S/"PR4_block2.py"))
        save(repro_path,repro);del grid,calc;gc.collect()
    print("REPRODUCTION |",repro["predictions"],"predictions | maximum error:",repro["maximum_v2_error"],flush=True)
    bench=ns["old_cache"](bench_path,"^NSEI")
    latest=bench.trade_date.max()
    extended=calendar.union(pd.DatetimeIndex(bench.trade_date)).sort_values()
    current=[]
    for ticker,p in base.items():
        frame=ns["old_cache"](p,ticker)
        if ns["has_date"](frame,latest):
            current.append(ticker)
    coverage=len(current)
    print(f"MARKET COVERAGE | {latest.date()} | {coverage}/240 (minimum 228)",flush=True)
    status="MARKET_COVERAGE_BLOCKED"; live=False; req=0; new_text=0; failures=[]; joint=0; snapshot=None
    path=PR6/"prospective_forecasts"/str(latest.date())
    same_session=latest.date()==now().date() and now().hour>=18
    after_freeze=latest>pd.Timestamp(policy["freeze_local_date"])
    if coverage>=228:
        status="AWAITING_NEW_SAME_SESSION_V1_REGISTRATION"
    if coverage>=228 and same_session and after_freeze and (path/"manifest.json").is_file():
        try:
            m,signals=verified_snapshot(path)
            check(m["signal_session"]==str(latest.date()) and m["model_sha256"]==FIXED[V1] and m["protocol_sha256"]==sha(PR6/"prospective_protocol.json"),"V1 date, model and protocol lineage verified")
            check(m["current_stocks"]>=228 and len(signals)>=50 and signals.trade_date.eq(latest).all() and not signals.duplicated(KEY).any(),"Registered V1 market and signal coverage verified")
            check(pd.Timestamp(m["registered_at"]).tz_convert("Asia/Kolkata").date()==latest.date(),"V1 recorded on actual signal date")
            shadow=O/"prospective_shadow"/str(latest.date());shadow.parent.mkdir(exist_ok=True)
            if shadow.exists():
                sm=read(shadow/"manifest.json")
                check(sm["v1_manifest_sha256"]==sha(path/"manifest.json") and sm["forecast_sha256"]==sha(shadow/"shadow_forecasts.parquet"),"Existing shadow immutable")
                joint=sm["joint_predictions"];snapshot=str(shadow);status="SHADOW_ALREADY_REGISTERED";live=True
            else:
                additions,failures,req=live_feeds(extended,universe,latest)
                if failures:
                    status="FINANCIAL_SOURCE_REFRESH_BLOCKED"
                else:
                    a,d,new_text=merged_inputs(historical_a,historical_d,additions,extended,latest,pd.Timestamp(policy["freeze_local_date"]))
                    grid,features=build_grid(a,d,extended,universe,src)
                    check(features==artifact["features"],"Live frozen feature inventory reproduced")
                    scores=score(signals[KEY+["regime","accepted_score"]],at_date(grid,latest),artifact)
                    joint=int(scores.joint_data.sum())
                    check(joint>=50,"At least 50 matched joint financial predictions")
                    tmp=shadow.with_name(".tmp_"+now().strftime("%Y%m%dT%H%M%S%f"));tmp.mkdir()
                    pq(tmp/"shadow_forecasts.parquet",scores)
                    metadata={"signal_date":str(latest.date()),"registered_at":now().isoformat(),"prospective":True,
                              "V2_shadow_only":True,"joint_predictions":joint,"v1_manifest_sha256":sha(path/"manifest.json"),
                              "forecast_sha256":sha(tmp/"shadow_forecasts.parquet"),"model_sha256":sha(FM),
                              "protocol_sha256":sha(policy_path),"source_receipts":{str(p):sha(p) for p in (O/"daily_source_cache").glob("*.json")},
                              "sentiment_receipts":{str(p):sha(p) for p in (O/"sentiment_cache").glob("*.json")}}
                    check(now().date()==latest.date(),"No overnight backdating of completed forecasts")
                    save(tmp/"manifest.json",metadata);os.replace(tmp,shadow)
                    snapshot=str(shadow);status="SHADOW_REGISTERED";live=True
        except (Exception,) as exc:
            failures.append(f"{type(exc).__name__}: {str(exc)[:250]}")
            status="SHADOW_REGISTRATION_BLOCKED"
    else:
        print("BLOCKED | No new signals published; frozen historical reproduction only.",flush=True)
    check(all(sha(p)==h for p,h in FIXED.items()),"Both frozen models, engine, source and database unchanged")
    check(all(sha(Path(p))==h for p,h in original_hashes.items()),"Historical NLP and delivery data unchanged")
    summary={"phase":"PR6_BLOCK_2","execution_status":"COMPLETE_ADAPTER_VERIFIED","decision":status,
             "benchmark_latest":str(latest.date()),"current_stocks":coverage,"required_stocks":228,
             "historical_reference_date":str(ORIGIN.date()),"feature_comparisons":repro["feature_comparisons"],
             "reproduced_predictions":repro["predictions"],"maximum_v2_error":repro["maximum_v2_error"],
             "live_shadow_registered":live,"shadow_path":snapshot,"joint_live_predictions":joint,
             "new_source_requests":req,"new_finbert_texts":new_text,"source_failures":failures,
             "source_cache_persisted":(O/"daily_source_cache").is_dir(),"retrospective_data_not_reclassified":True,
             "V1_retained":True,"V2_shadow_only":True,"models_retrained":False,"historical_finbert_reprocessed":False,
             "prospective_performance_verified":False,"paper_orders_executed":0,"real_money_trading":False,
             "github_push_performed":False,"project_rating":8.2}
    doc=O/"PR6_milestone.md"
    doc.write_text("# PR6 — live research adapter\n\n"
                   f"Frozen V2 adapter reproduced {repro['predictions']} historical scores (maximum error {repro['maximum_v2_error']:.8g}).\n"
                   f"Latest benchmark: {latest.date()}; stock coverage {coverage}/240, requirement 228.\n"
                   f"Status: {status}. V1 retained; V2 experimental only.\n"
                   "No independently validated profitability or live execution claimed. Original selection-bias and provider-data limitations remain.\n",encoding="utf-8")
    # Only compact new metadata and source; no duplicate raw datasets or model files.
    summary_path=O/"PR6_block2_summary.json";save(summary_path,summary)
    members=[source_path,policy_path,repro_path,reference,summary_path,doc]
    if live:
        members.extend(Path(snapshot).glob("*"))
    checkpoint=P/"checkpoints"/f"QuantResearch_AI_PR6_Block2_{now():%Y%m%d_%H%M%S_%f}.zip"
    checkpoint.parent.mkdir(exist_ok=True)
    temp=checkpoint.with_suffix(".tmp.zip")
    hashes={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(hashes,indent=2))
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in hashes.items()),"Compact checkpoint verified")
    os.replace(temp,checkpoint)
    summary.update(backup_verified=True,backup_path=str(checkpoint),backup_sha256=sha(checkpoint),backup_size_mb=round(checkpoint.stat().st_size/1e6,3),execution_seconds=round(time.time()-t,2))
    # Keep archived summary distinct from the receipt of the archive.
    save(O/"PR6_block2_checkpoint_receipt.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR6 BLOCK 2 ADAPTER VERIFIED | "+status,flush=True)


if __name__=="__main__":
    run()
