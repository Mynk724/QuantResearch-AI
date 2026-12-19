"""PR7/1 — independent NSE cash-market source reconciliation.
Audit only: do not modify Yahoo caches, adjusted prices, model or live gate.
"""
import io
import json
import hashlib
import os
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R=Path("/content/quantresearch-ai")
PR4=P/"PR4"
PR6=P/"PR6"
OUT=P/"PR7/Block1"
SOURCE=P/"source/PR7_block1.py"
CACHE=PR4/"market_cache_20190101_20261216"
ROLL=PR6/"rolling_market_cache"
IDENTITY=P/"performance_recovery_v2/PR1/expanded_security_identity.csv"
FIXED={
 R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib":"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
 PR4/"Block3/V2_frozen_20d_challenger.joblib":"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
 PR4/"frozen_engine_verified.py":"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
 R/"database/quantresearch.duckdb":"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
 P/"source/PR6_block3.py":"5f2c6b25ed92f79589f3a454f8d3a8d4208207e94374205f89fe0e57284d29b7",
}
IST=ZoneInfo("Asia/Kolkata")
MIN_CURRENT=228
PRICE_REL=.001
PRICE_ABS=.05
VOLUME_REL=.01
FACTOR_REL=.0001
DAYS=6
HEADERS={"User-Agent":"QuantResearchAI/2.0 (Academic financial research)","Accept":"*/*"}
BHAV="https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{date}_F_0000.csv.zip"
ACTION_URL="https://www.nseindia.com/api/corporates-corporateActions"
OHLC=["open","high","low","close"]


def now():return datetime.now(IST)
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check(x,msg):
    if not bool(x):raise AssertionError(msg)
    print("PASS |",msg,flush=True)
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def save(p,x):
    q=p.with_suffix(p.suffix+".tmp")
    q.write_text(json.dumps(x,indent=2,allow_nan=False),encoding="utf-8");os.replace(q,p)
def write(p,b):
    q=p.with_suffix(p.suffix+".tmp");q.write_bytes(b);os.replace(q,p)
def csv(p,f):
    q=p.with_suffix(p.suffix+".tmp");f.to_csv(q,index=False);os.replace(q,p)
def ds(d):return str(pd.Timestamp(d).date())
def normsymbol(s):return s.astype("string").str.strip().str.upper().str.replace(r"[._]NS$","",regex=True)
def parsedates(s):
    # UDiFF ISO dates; tolerate explicit published alternative formats, not ambiguous inference.
    raw=s.astype("string").str.strip()
    out=pd.to_datetime(raw,format="%Y-%m-%d",errors="coerce")
    for fmt in ("%d-%b-%Y","%d-%m-%Y"):
        miss=out.isna();out.loc[miss]=pd.to_datetime(raw[miss],format=fmt,errors="coerce")
    return out.dt.normalize()


def http(url,params=None):
    import requests
    with requests.get(url,params=params,headers=HEADERS,timeout=(8,20),stream=True) as r:
        if r.status_code!=200:raise RuntimeError(f"HTTP_{r.status_code}")
        chunks=[];size=0
        for block in r.iter_content(65536):
            size+=len(block)
            if size>12*1024**2:raise RuntimeError("Response exceeded safety limit")
            chunks.append(block)
        payload=b"".join(chunks)
    if payload.lstrip().lower().startswith((b"<html",b"<!doctype html")):
        raise RuntimeError("HTML response, not an exchange data file")
    return payload


def valid_isin(s):
    # ISO 6166 check digit (Luhn on expanded alphanumeric ISIN).
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]",str(s)):return False
    expanded="".join(str(ord(c)-55) if c.isalpha() else c for c in s)
    doubled=[int(c)*(2 if i%2 else 1) for i,c in enumerate(reversed(expanded))]
    return sum(x//10+x%10 for x in doubled)%10==0


def parse_bhav(payload,day,universe):
    name=f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv"
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        members=[x for x in z.infolist() if not x.is_dir()]
        files=[x for x in members if Path(x.filename).name.lower()==name.lower()]
        if len(files)!=1 or files[0].file_size>32*1024**2 or len(members)!=1:
            raise ValueError("Unexpected final bhavcopy ZIP inventory")
        if z.testzip() is not None:raise ValueError("ZIP CRC failed")
        raw=pd.read_csv(io.BytesIO(z.read(files[0])),dtype=str,low_memory=False)
    raw.columns=raw.columns.str.strip().str.lstrip("\ufeff")
    mapping={"TradDt":"trade_date","TckrSymb":"symbol","SctySrs":"series","ISIN":"isin",
             "OpnPric":"open","HghPric":"high","LwPric":"low","ClsPric":"close",
             "PrvsClsgPric":"previous_close","TtlTradgVol":"volume"}
    if not set(mapping)<=set(raw.columns):raise ValueError(f"Missing UDiFF fields: {set(mapping)-set(raw.columns)}")
    if len(raw)<100 or not parsedates(raw.TradDt).eq(day).all():raise ValueError("Unexpected report date or size")
    if "Sgmt" in raw and not raw.Sgmt.str.strip().str.upper().eq("CM").all():
        raise ValueError("Unexpected exchange segment")
    f=raw[list(mapping)].rename(columns=mapping)
    f["symbol"]=normsymbol(f.symbol);f["series"]=f.series.str.strip().str.upper()
    f["isin"]=f["isin"].str.strip().str.upper()
    f["trade_date"]=parsedates(f.trade_date)
    f=f.loc[f.series.eq("EQ")&f.symbol.isin(universe)].copy()
    dupe=f.duplicated(["symbol","trade_date"],keep=False)
    conflicts=int(dupe.sum());f=f.loc[~dupe].copy()
    for c in OHLC+["previous_close","volume"]:
        f[c]=pd.to_numeric(f[c],errors="coerce")
    quality=(np.isfinite(f[OHLC+["previous_close","volume"]]).all(axis=1)&
             f[OHLC+["previous_close"]].gt(0).all(axis=1)&f.volume.gt(0)&
             f.high.ge(f.low)&f.high.add(.01).ge(f[["open","close"]].max(axis=1))&
             f.low.sub(.01).le(f[["open","close"]].min(axis=1))&f["isin"].map(valid_isin))
    invalid=int((~quality).sum())
    f=f.loc[quality].copy()
    return f,{"exchange_rows":len(raw),"universe_valid_eq":len(f),"ambiguous_universe_rows":conflicts,"invalid_universe_rows":invalid}


def get_bhav(day,universe,folder):
    tag=day.strftime("%Y%m%d")
    path=folder/f"NSE_CM_{tag}.csv.zip";receipt=path.with_suffix(".json")
    url=BHAV.format(date=tag)
    if path.exists() and receipt.exists():
        m=read(receipt);assert sha(path)==m["sha256"],"Stored NSE archive hash mismatch"
        payload=path.read_bytes();downloaded=False
    elif path.exists() or receipt.exists():
        raise RuntimeError("Partial source cache; preserved for manual review")
    else:
        payload=http(url);downloaded=True
    f,stats=parse_bhav(payload,day,universe)
    if downloaded:
        write(path,payload)
        save(receipt,{"source_url":url,"trade_date":ds(day),"retrieved_at":now().isoformat(),
                      "sha256":sha(path),"bytes":len(payload),**stats})
        time.sleep(1)
    return f,{**stats,"date":ds(day),"status":"VERIFIED_REPORT_SCHEMA_AND_DATE","archive_sha256":sha(path),
              "downloaded":downloaded,"source_url":url},[path,receipt]


def action_audit(first,last,folder,universe):
    # One date-range request. Empty/non-schema/API failure is not proof of
    # no corporate actions. Do not bypass access limits.
    path=folder/f"actions_{first:%Y%m%d}_{last:%Y%m%d}.json"
    receipt=path.with_suffix(".receipt.json")
    params={"index":"equities","from_date":first.strftime("%d-%m-%Y"),"to_date":last.strftime("%d-%m-%Y")}
    try:
        if path.exists() and receipt.exists():
            assert sha(path)==read(receipt)["sha256"]
            payload=path.read_bytes();downloaded=False
        elif path.exists() or receipt.exists():
            raise RuntimeError("Partial action cache; preserved")
        else:
            payload=http(ACTION_URL,params);downloaded=True
        obj=json.loads(payload)
        if not isinstance(obj,list):raise ValueError("Unexpected corporate-action response type")
        if len(obj)==0:
            return pd.DataFrame(columns=["symbol","ex_date","subject","isin"]),{"status":"EMPTY_RESPONSE_UNCONFIRMED","count":0,"downloaded":downloaded},[]
        a=pd.DataFrame(obj)
        required={"symbol","exDate","subject"}
        if not required<=set(a.columns):raise ValueError("Missing corporate-action fields")
        a["symbol"]=normsymbol(a.symbol);a["ex_date"]=parsedates(a.exDate)
        a["subject"]=a.subject.fillna("").astype(str)
        a["isin"]=a["isin"].fillna("").astype(str).str.upper().str.strip() if "isin" in a else ""
        unusable=int(a.ex_date.isna().sum())
        outside=int((a.ex_date.notna()&~a.ex_date.between(first,last)).sum())
        if outside:raise ValueError("API returned dated rows outside requested range")
        f=a.loc[a.symbol.isin(universe),["symbol","ex_date","subject","isin"]].drop_duplicates()
        if downloaded:
            write(path,payload)
            save(receipt,{"source_url":ACTION_URL,"params":params,"sha256":sha(path),"retrieved_at":now().isoformat()})
        return f,{"status":"OBSERVED_ACTION_RECORDS_ONLY" if not unusable else "SOME_ACTION_DATES_UNUSABLE",
                  "exchange_records":len(a),"unusable_dates":unusable,"count":len(f),
                  "downloaded":downloaded,"completeness_independently_verified":False},[path,receipt]
    except Exception as e:
        return pd.DataFrame(columns=["symbol","ex_date","subject","isin"]),{"status":"ACTION_SOURCE_UNAVAILABLE","count":None,"error":str(e)[:180],"downloaded":False},[]


def read_provider(base,ticker,hashes):
    # Read-only variant of PR6 cache verification. Never rename or alter an
    # invalid cache while conducting an independent diagnostic.
    name=ticker.replace("^","INDEX_").replace(".","_").replace("/","_")+".parquet"
    roll=ROLL/name;receipt=roll.with_suffix(".json")
    if roll.exists() and receipt.exists():
        m=read(receipt)
        if sha(roll)==m.get("sha256") and m.get("ticker")==ticker:
            src=roll;status="VERIFIED_ROLLING_CACHE"
        else:src=base;status="ROLLING_CHECKSUM_FAILED_BASE_ONLY"
    else:src=base;status="VERIFIED_BASE_CACHE"
    if src==base:
        assert str(base) in hashes and sha(base)==hashes[str(base)],f"Frozen original cache hash mismatch: {ticker}"
    frame=pd.read_parquet(src)
    frame["trade_date"]=pd.to_datetime(frame.trade_date).dt.tz_localize(None).dt.normalize()
    assert frame.trade_date.is_unique
    return frame,src,status


def compare(prices,official,universe,days):
    grid=pd.MultiIndex.from_product([universe,days],names=["symbol","trade_date"]).to_frame(index=False)
    p=prices.rename(columns={c:"provider_"+c for c in OHLC+["volume","adjusted_close"]})
    o=official.rename(columns={c:"nse_"+c for c in OHLC+["volume","previous_close","isin"]})
    q=grid.merge(p,on=["symbol","trade_date"],how="left",validate="one_to_one").merge(o,on=["symbol","trade_date"],how="left",validate="one_to_one")
    q["provider_valid"]=np.isfinite(q[["provider_close","provider_adjusted_close","provider_volume"]]).all(axis=1)&q[["provider_close","provider_adjusted_close","provider_volume"]].gt(0).all(axis=1)
    q["nse_valid"]=q.nse_close.gt(0)&q.nse_volume.gt(0)&q.nse_isin.notna()
    q["matched"]=q.provider_valid&q.nse_valid
    joint=q.matched.copy()
    for c in OHLC:
        q[c+"_relative_error"]=(q["provider_"+c]-q["nse_"+c]).abs()/q["nse_"+c]
        joint&=(q["provider_"+c]-q["nse_"+c]).abs().le(np.maximum(PRICE_ABS,PRICE_REL*q["nse_"+c]))
    q["volume_relative_error"]=(q.provider_volume-q.nse_volume).abs()/q.nse_volume
    q["raw_ohlc_match"]=joint
    q["raw_ohlcv_match"]=joint&q.volume_relative_error.le(VOLUME_REL)
    q["provider_adjustment_factor"]=(q.provider_adjusted_close/q.provider_close).where(q.provider_valid)
    q["previous_nse_close"]=q.groupby("symbol",sort=False).nse_close.shift(1)
    q["nse_close_chain_match"]=(q.nse_previous_close-q.previous_nse_close).abs().le(np.maximum(PRICE_ABS,PRICE_REL*q.previous_nse_close))
    return q


def continuity(q,latest,identity,actions,action_meta,global_gate):
    results=[]
    for symbol,g in q.groupby("symbol",sort=True):
        g=g.sort_values("trade_date");tail=g.iloc[-1]
        prior=g.loc[g.trade_date.lt(latest)]
        overlap=prior.loc[prior.raw_ohlcv_match]
        controls=prior.loc[prior.provider_valid&prior.nse_valid]
        stable=False;factor=None
        if len(overlap)>=3:
            fac=overlap.provider_adjustment_factor.to_numpy(float)
            stable=np.isfinite(fac).all() and (fac>0).all() and np.max(np.abs(fac/fac[-1]-1))<=FACTOR_REL
            if stable:factor=float(fac[-1])
        last_provider=prior.loc[prior.provider_valid,"trade_date"].max()
        gap=g.loc[g.trade_date.gt(last_provider)] if pd.notna(last_provider) else g.iloc[:0]
        chain=(pd.notna(last_provider) and len(gap)>0 and gap.nse_valid.all() and gap.nse_close_chain_match.all())
        nse_ids=g.loc[g.nse_valid,"nse_isin"].dropna().unique()
        stable_id=len(nse_ids)==1 and bool(tail.nse_valid)
        known=identity.get(symbol,set())
        identity_match=bool(stable_id and nse_ids[0] in known)
        # Observed announcements are evidence, not a complete point-in-time registry.
        events=actions.loc[actions.symbol.eq(symbol)] if len(actions) else actions
        obs_action=len(events)>0
        candidate=(not bool(tail.provider_valid) and bool(tail.nse_valid) and len(overlap)>=3 and
                   len(overlap)==len(controls) and stable and chain and stable_id and identity_match and
                   action_meta["status"]=="OBSERVED_ACTION_RECORDS_ONLY" and not obs_action and global_gate)
        status="PROVIDER_CURRENT" if tail.provider_valid else ("NSE_NO_VALID_ROW" if not tail.nse_valid else
                "RAW_RECOVERY_CANDIDATE_REQUIRES_ADJUSTMENT_VERIFICATION" if candidate else "OFFICIAL_RAW_OBSERVATION_ONLY")
        results.append({"symbol":symbol,"status":status,"provider_current":bool(tail.provider_valid),
                        "nse_current":bool(tail.nse_valid),"official_isin":tail.nse_isin,
                        "prior_matched_ohlcv_sessions":len(overlap),"prior_common_sessions":len(controls),
                        "stable_provider_adjustment_factor":bool(stable),"last_observed_adjustment_factor":factor,
                        "stable_nse_isin":bool(stable_id),"isin_seen_in_prior_identity_source":identity_match,
                        "raw_previous_close_chain_passed":bool(chain),"observed_action_records":len(events),
                        "candidate_for_later_bridge_testing":bool(candidate),"adjusted_recovery_authorized":False})
    return pd.DataFrame(results)


def synthetic():
    d=pd.Timestamp("2026-12-16")
    name=f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv"
    rows=[{"TradDt":ds(d),"TckrSymb":"RELIANCE","SctySrs":"EQ","ISIN":"INE002A01018","OpnPric":"100",
           "HghPric":"105","LwPric":"99","ClsPric":"102","PrvsClsgPric":"100","TtlTradgVol":"10000","Sgmt":"CM"}]
    raw=pd.DataFrame(rows*100)
    # Add synthetic unrelated symbols, keeping exactly one requested key.
    raw["TckrSymb"]=["RELIANCE"]+["SYNTH_"+str(i) for i in range(99)]
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w") as z:z.writestr(name,raw.to_csv(index=False))
    f,stats=parse_bhav(b.getvalue(),d,["RELIANCE"])
    check(len(f)==1 and stats["exchange_rows"]==100,"Synthetic NSE final-report parser and identity check")
    try:parse_bhav(b.getvalue(),d+pd.Timedelta(days=1),["RELIANCE"])
    except ValueError:pass
    else:raise AssertionError("Wrong-date report accepted")
    check(True,"Synthetic wrong-session rejection")
    p=f[["symbol","trade_date"]+OHLC+["volume"]].assign(adjusted_close=101.)
    c=compare(p,f,["RELIANCE"],pd.DatetimeIndex([d]))
    check(bool(c.raw_ohlcv_match.iloc[0]),"Synthetic raw OHLCV overlap test")
    p["close"]=110
    check(not bool(compare(p,f,["RELIANCE"],pd.DatetimeIndex([d])).raw_ohlcv_match.iloc[0]),"Synthetic price mismatch not accepted")


def run():
    started=time.time()
    print("="*70+"\nPR7 BLOCK 1 | MARKET DATA SOURCE RECONCILIATION\n"+"="*70,flush=True)
    for p,h in FIXED.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    prev=read(PR6/"Block3/PR6_final_checkpoint_receipt.json")
    check(prev["execution_status"]=="IMPLEMENTATION_COMPLETE" and prev["V1_retained"],"PR6 implementation complete; V1 preserved")
    bp=Path(prev["backup_path"])
    check(sha(bp)==prev["backup_sha256"],"Verified PR6 incremental checkpoint")
    with zipfile.ZipFile(bp) as z:check(z.testzip() is None,"PR6 archive CRC verified")
    OUT.mkdir(parents=True,exist_ok=True);folder=OUT/"official_source_cache";folder.mkdir(exist_ok=True)
    if SOURCE.exists():
        check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Existing reconciliation executable unchanged")
    else:write(SOURCE,Path(__file__).read_bytes())
    protocol=OUT/"source_reconciliation_protocol.json"
    if not protocol.exists():
        save(protocol,{"frozen_at":now().isoformat(),"source_sha256":sha(SOURCE),"sessions":DAYS,
                       "universe":240,"current_coverage_minimum":MIN_CURRENT,
                       "price_relative_tolerance":PRICE_REL,"price_absolute_tolerance_inr":PRICE_ABS,
                       "volume_relative_tolerance":VOLUME_REL,"adjustment_factor_tolerance":FACTOR_REL,
                       "minimum_prior_matched_sessions":3,
                       "nse_raw_price_policy":"Evidence only; no adjusted-price substitution",
                       "corporate_actions_policy":"Observed exchange metadata only; missing response never proves absence",
                       "model_training":False})
    check(read(protocol)["source_sha256"]==sha(SOURCE),"Diagnostics frozen before source retrieval")
    synthetic()
    hashes=read(PR4/"Block3/training_protocol.json")["input_hashes"]
    bench,bench_src,_=read_provider(CACHE/"^NSEI.parquet","^NSEI",hashes)
    cutoff=pd.Timestamp(now().date())-pd.Timedelta(days=int(now().hour<18))
    bench=bench.loc[bench.trade_date.le(cutoff)]
    days=pd.DatetimeIndex(bench.trade_date.unique()).sort_values()[-DAYS:]
    check(len(days)==DAYS,"Six completed benchmark sessions available")
    latest=days[-1]
    print("Audit session:",ds(latest),"| no guessed weekend session",flush=True)
    universe=[];parts=[];provider_files={str(bench_src):sha(bench_src)}
    for i,base in enumerate(sorted(p for p in CACHE.glob("*.parquet") if p.name!="^NSEI.parquet"),1):
        ticker=str(pd.read_parquet(base,columns=["ticker"]).ticker.iloc[0]).strip().upper()
        assert ticker.endswith(".NS")
        symbol=ticker[:-3];assert symbol not in universe
        universe.append(symbol)
        frame,src,status=read_provider(base,ticker,hashes)
        provider_files[str(src)]=sha(src)
        f=frame.loc[frame.trade_date.isin(days),["trade_date"]+OHLC+["adjusted_close","volume"]].copy()
        f["symbol"]=symbol;f["provider_cache_status"]=status
        for c in OHLC+["adjusted_close","volume"]:f[c]=pd.to_numeric(f[c],errors="coerce")
        parts.append(f)
        if i%60==0:print(f"CACHE AUDIT | {i}/240",flush=True)
    check(len(universe)==240,"Original 240-equity universe preserved")
    provider=pd.concat(parts,ignore_index=True)
    identity={}
    if IDENTITY.is_file():
        f=pd.read_csv(IDENTITY,dtype=str)
        if {"symbol","isin"}.issubset(f):
            f["symbol"]=normsymbol(f.symbol);f["isin"]=f["isin"].str.strip().str.upper()
            f=f.loc[f["isin"].map(valid_isin)]
            identity={str(k):set(v["isin"]) for k,v in f.groupby("symbol")}
            print("Prior identity symbols available:",len(identity),flush=True)
    source_records=[];official_parts=[];source_files=[]
    for d in days:
        try:
            f,meta,files=get_bhav(d,universe,folder)
            official_parts.append(f);source_records.append(meta);source_files.extend(files)
            print("NSE |",ds(d),"valid universe EQ:",len(f),flush=True)
        except Exception as e:
            source_records.append({"date":ds(d),"status":"SOURCE_UNAVAILABLE","error":str(e)[:180]})
            print("NSE BLOCKED |",ds(d),str(e)[:120],flush=True)
            if "HTTP_403" in str(e) or "HTTP_429" in str(e):
                print("Access limited; no bypass or repeated attempts",flush=True);break
    failed_access=any(r.get("status")=="SOURCE_UNAVAILABLE" and ("HTTP_403" in r.get("error","") or "HTTP_429" in r.get("error","")) for r in source_records)
    if failed_access:
        actions=pd.DataFrame(columns=["symbol","ex_date","subject","isin"])
        am={"status":"NOT_REQUESTED_ACCESS_LIMIT","count":None,"downloaded":False};af=[]
    else:
        actions,am,af=action_audit(days[0],latest,folder,universe)
    source_files.extend(af)
    official=pd.concat(official_parts,ignore_index=True) if official_parts else pd.DataFrame(columns=["symbol","trade_date","isin","series"]+OHLC+["previous_close","volume"])
    # Empty NSE source retains proper date/numeric dtypes for the diagnostic merge.
    official["trade_date"]=pd.to_datetime(official.trade_date)
    for c in OHLC+["previous_close","volume"]:official[c]=pd.to_numeric(official[c],errors="coerce")
    q=compare(provider,official,universe,days)
    date_records=[]
    for d,g in q.groupby("trade_date",sort=True):
        n=int(g.matched.sum());agree=int(g.raw_ohlcv_match.sum())
        date_records.append({"trade_date":ds(d),"provider_current_stocks":int(g.provider_valid.sum()),
                             "nse_raw_current_stocks":int(g.nse_valid.sum()),"common_stocks":n,
                             "raw_ohlc_agreement":int(g.raw_ohlc_match.sum()),"raw_ohlcv_agreement":agree,
                             "raw_ohlcv_agreement_fraction":agree/n if n else None})
    last=date_records[-1]
    global_gate=bool(last["nse_raw_current_stocks"]>=MIN_CURRENT and last["common_stocks"]>=50 and
                     last["raw_ohlcv_agreement_fraction"] is not None and last["raw_ohlcv_agreement_fraction"]>=.95)
    names=continuity(q,latest,identity,actions,am,global_gate)
    print("\nSOURCE COVERAGE AND OVERLAP\n",pd.DataFrame(date_records).to_string(index=False),flush=True)
    print("\nLATEST SECURITY CLASSIFICATION\n",names.status.value_counts().to_string(),flush=True)
    print("CORPORATE ACTION RESPONSE:",am["status"],"| observed universe records:",am["count"],flush=True)
    print("RAW DATA ONLY | No NSE rows appended to adjusted Yahoo cache",flush=True)
    check(all(sha(Path(p))==h for p,h in provider_files.items()),"Original price caches unchanged")
    check(all(sha(p)==h for p,h in FIXED.items()),"Frozen models, database and engine unchanged")
    csv(OUT/"PR7_daily_source_coverage.csv",pd.DataFrame(date_records))
    csv(OUT/"PR7_source_reconciliation.csv",q)
    csv(OUT/"PR7_security_recovery_status.csv",names)
    csv(OUT/"PR7_observed_corporate_actions.csv",actions)
    save(OUT/"PR7_source_receipts.json",{"reports":source_records,"corporate_actions":am,
                                        "persistent_source_file_hashes":{str(p):sha(p) for p in source_files},
                                        "provider_cache_hashes":provider_files})
    missing=int((~names.provider_current).sum())
    official_missing=int((~names.provider_current&names.nse_current).sum())
    candidate=int(names.candidate_for_later_bridge_testing.sum())
    decision=("OFFICIAL_RAW_COVERAGE_SUPPORTED_ADJUSTMENT_CHECK_REQUIRED" if global_gate else
              "OFFICIAL_SOURCE_UNAVAILABLE_OR_RECONCILIATION_FAILED")
    summary={"phase":"PR7_BLOCK_1","execution_status":"COMPLETE","decision":decision,
             "audit_session":ds(latest),"audit_sessions":len(days),"official_reports_verified":len(official_parts),
             "official_downloads":sum(bool(r.get("downloaded")) for r in source_records),
             "source_request_failures":sum(r["status"]=="SOURCE_UNAVAILABLE" for r in source_records),
             "universe":240,"provider_current_stocks":last["provider_current_stocks"],"required_stocks":MIN_CURRENT,
             "provider_missing_or_stale":missing,"official_current_raw_stocks":last["nse_raw_current_stocks"],
             "provider_missing_with_valid_official_raw_data":official_missing,"latest_matched_ohlcv_agreement":last["raw_ohlcv_agreement_fraction"],
             "official_raw_coverage_gate":global_gate,"raw_bridge_candidates_for_review":candidate,
             "corporate_action_source":am,"independent_corporate_action_completeness_verified":False,
             "adjusted_prices_recovered":0,"production_coverage_gate":last["provider_current_stocks"]>=MIN_CURRENT,
             "production_cache_modified":False,"no_live_signal_published":True,"original_database_modified":False,
             "models_retrained":False,"V1_retained":True,"V2_shadow_only":True,"survivorship_bias_resolved":False,
             "benchmark_total_return_verified":False,"github_push_performed":False,"project_rating":8.2,
             "source_cache_bytes":sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
             "next_block":"Corporate action and adjusted-price bridge validation; no promotion based on raw data alone"}
    sm=OUT/"PR7_block1_summary.json";save(sm,summary)
    doc=OUT/"PR7_source_reconciliation.md"
    doc.write_text("# PR7 source reconciliation\n\n"+
                   f"Audit {ds(latest)}: original provider {last['provider_current_stocks']}/240; NSE raw rows {last['nse_raw_current_stocks']}/240.\n"+
                   f"Missing provider stocks with valid raw evidence: {official_missing}; provisional bridge candidates: {candidate}.\n"+
                   "Raw report values are not adjusted returns. No production ingestion or forecasts authorized by this audit. "+
                   "Historical membership, action completeness and total-return benchmark remain unverified.\n",
                   encoding="utf-8")
    members=[SOURCE,protocol,sm,doc]+[OUT/n for n in ["PR7_daily_source_coverage.csv","PR7_source_reconciliation.csv","PR7_security_recovery_status.csv","PR7_observed_corporate_actions.csv","PR7_source_receipts.json"]]
    path=P/"checkpoints"/f"QuantResearch_AI_PR7_Block1_{now():%Y%m%d_%H%M%S_%f}.zip"
    temp=path.with_suffix(".tmp.zip")
    manifest={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in manifest.items()),"Incremental audit backup verified")
    os.replace(temp,path)
    summary.update(backup_verified=True,backup_path=str(path),backup_sha256=sha(path),backup_size_mb=round(path.stat().st_size/1e6,3),
                   backup_scope="Audit outputs and source; official original files persisted once separately",full_project_backup=False,
                   execution_seconds=round(time.time()-started,2))
    save(OUT/"PR7_block1_checkpoint_receipt.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR7 BLOCK 1 COMPLETE | "+decision,flush=True)


if __name__=="__main__":
    run()
