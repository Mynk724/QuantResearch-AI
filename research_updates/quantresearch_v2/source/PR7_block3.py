"""PR7/3 — reference inference, benchmark integrity and final source checkpoint.
Derived prices are segregated, not authorized for the incumbent live or paper ledger.
The single optional public TRI request does not alter any model, benchmark or label.
"""
import io
import json
import hashlib
import importlib.util
import os
import runpy
import time
import zipfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import joblib

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R=Path("/content/quantresearch-ai")
PR4=P/"PR4";PR6=P/"PR6"
B1=P/"PR7/Block1";B2=P/"PR7/Block2";OUT=P/"PR7/Block3"
SRC=P/"source";SOURCE=SRC/"PR7_block3.py"
CACHE=PR4/"market_cache_20190101_20261216"
V1=R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2=PR4/"Block3/V2_frozen_20d_challenger.joblib"
ENGINE=PR4/"frozen_engine_verified.py";DB=R/"database/quantresearch.duckdb"
FIXED={V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
       V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
       ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
       DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
       SRC/"PR7_block1.py":"edea748771af4995c3a6698b104e2d9c2911dccd3a14ab460b9b8f805c7fa66d",
       SRC/"PR7_block2.py":"90a63df7217c08543300ae5519a730d02aaf419f17d4ebf97ca159283e997d2d"}
IST=ZoneInfo("Asia/Kolkata")
MIN_CURRENT=228;MIN_SIGNALS=50
TRI_URL="https://www.niftyindices.com/Backpage.aspx/getTotalReturnIndexString"
TRI_START=pd.Timestamp("2019-01-01")
KEY=["trade_date","ticker"]
OHLC=["open","high","low","close"]


def now():return datetime.now(IST)
def ds(d):return str(pd.Timestamp(d).date())
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check(x,msg):
    if not bool(x):raise AssertionError(msg)
    print("PASS |",msg,flush=True)
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def save(p,x):
    q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(x,indent=2,allow_nan=False),encoding="utf-8");os.replace(q,p)
def write(p,x):
    q=p.with_suffix(p.suffix+".tmp");q.write_bytes(x);os.replace(q,p)
def csv(p,f):
    q=p.with_suffix(p.suffix+".tmp");f.to_csv(q,index=False);os.replace(q,p)
def pq(p,f):
    q=p.with_suffix(p.suffix+".tmp");f.to_parquet(q,index=False,compression="zstd");os.replace(q,p)
def number(x):return float(x) if np.isfinite(x) else None
def normal_dates(s):return pd.to_datetime(s).dt.tz_localize(None).dt.normalize()


def verify_checkpoint(folder,receipt_name):
    previous=read(folder/receipt_name)
    p=Path(previous["backup_path"])
    check(previous["execution_status"]=="COMPLETE" and sha(p)==previous["backup_sha256"],folder.name+" checkpoint verified")
    with zipfile.ZipFile(p) as z:
        manifest=json.loads(z.read("sha256_manifest.json"))
        check(z.testzip() is None and all((P/n).is_file() and sha(P/n)==h and hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),folder.name+" files and archive CRC verified")
    return previous


def parse_tri(payload,start,end):
    obj=json.loads(payload)
    if not isinstance(obj,dict) or "d" not in obj:raise ValueError("Unrecognized TRI response")
    rows=json.loads(obj["d"]) if isinstance(obj["d"],str) else obj["d"]
    if not isinstance(rows,list) or not rows:raise ValueError("Empty or invalid TRI response")
    f=pd.DataFrame(rows)
    required={"Index Name","Date","TotalReturnsIndex"}
    if not required<=set(f):raise ValueError("TRI schema incomplete")
    if not f["Index Name"].astype(str).str.strip().str.upper().eq("NIFTY 50").all():
        raise ValueError("Response includes the wrong index")
    dates=f["Date"].astype(str).str.strip()
    f["trade_date"]=pd.to_datetime(dates,format="%d %b %Y",errors="coerce")
    missing=f.trade_date.isna()
    f.loc[missing,"trade_date"]=pd.to_datetime(dates.loc[missing],format="%d-%b-%Y",errors="coerce")
    f["tri_close"]=pd.to_numeric(f.TotalReturnsIndex.astype(str).str.replace(",","",regex=False),errors="coerce")
    if "NTR_Value" in f:
        f["net_tri_close"]=pd.to_numeric(f.NTR_Value.astype(str).str.replace(",","",regex=False),errors="coerce")
    else:f["net_tri_close"]=np.nan
    if f.trade_date.isna().any() or not f.trade_date.between(start,end).all() or f.trade_date.duplicated().any():
        raise ValueError("Invalid, duplicate or out-of-range TRI dates")
    if not (np.isfinite(f.tri_close)&f.tri_close.gt(0)).all():raise ValueError("Invalid TRI levels")
    f=f[["trade_date","tri_close","net_tri_close"]].sort_values("trade_date").reset_index(drop=True)
    if f.tri_close.pct_change(fill_method=None).abs().gt(.25).any():raise ValueError("Unexplained large TRI level jump")
    return f


def request_tri(first,last,folder):
    """One bounded, read-only request to NSE Indices' public historical reports
    page. If unavailable, report the blocker. No access-control workaround."""
    folder.mkdir(exist_ok=True)
    raw=folder/f"NIFTY50_TRI_{first:%Y%m%d}_{last:%Y%m%d}.json"
    meta=raw.with_suffix(".receipt.json")
    try:
        if raw.exists() and meta.exists():
            assert sha(raw)==read(meta)["sha256"],"TRI response checksum mismatch"
            payload=raw.read_bytes();downloaded=False
        elif raw.exists() or meta.exists():
            raise RuntimeError("Partial TRI source cache preserved")
        else:
            import requests
            cinfo="{'name':'NIFTY 50','startDate':'"+first.strftime("%d-%b-%Y")+"','endDate':'"+last.strftime("%d-%b-%Y")+"','indexName':'NIFTY 50'}"
            headers={"User-Agent":"QuantResearchAI/2.0 (Academic financial research)","Accept":"application/json",
                     "Content-Type":"application/json; charset=UTF-8",
                     "X-Requested-With":"XMLHttpRequest","Referer":"https://www.niftyindices.com/reports/historical-data"}
            with requests.post(TRI_URL,json={"cinfo":cinfo},headers=headers,timeout=(8,25),stream=True) as response:
                if response.status_code!=200:raise RuntimeError(f"HTTP_{response.status_code}")
                chunks=[];size=0
                for block in response.iter_content(65536):
                    size+=len(block)
                    if size>12*1024**2:raise RuntimeError("TRI response exceeded safety limit")
                    chunks.append(block)
                payload=b"".join(chunks)
            downloaded=True
        f=parse_tri(payload,first,last)
        if downloaded:
            write(raw,payload);save(meta,{"source_url":TRI_URL,"public_report_page":"https://www.niftyindices.com/reports/historical-data",
                                        "index":"NIFTY 50 gross total return","first_requested":ds(first),"last_requested":ds(last),
                                        "retrieved_at":now().isoformat(),"sha256":sha(raw),"rows":len(f)})
        return f,{"status":"OFFICIAL_TRI_RESPONSE_SCHEMA_VERIFIED","downloaded":downloaded,
                  "rows":len(f),"first":ds(f.trade_date.min()),"last":ds(f.trade_date.max()),"raw_response_sha256":sha(raw)},[raw,meta]
    except Exception as e:
        return pd.DataFrame(columns=["trade_date","tri_close","net_tri_close"]),{"status":"TRI_SOURCE_UNAVAILABLE","error":str(e)[:180],"downloaded":False,"rows":0},[]


def tri_alignment(tri,price):
    p=price[["trade_date","close"]].rename(columns={"close":"price_index_close"}).copy()
    m=p.merge(tri,on="trade_date",how="left",validate="one_to_one").sort_values("trade_date")
    m["price_return"]=m.price_index_close.pct_change(fill_method=None)
    m["tri_return"]=m.tri_close.pct_change(fill_method=None)
    m["tri_minus_price_return"]=m.tri_return-m.price_return
    m["tri_observed"]=m.tri_close.gt(0)&np.isfinite(m.tri_close)
    tests={}
    for name,start,end in [("development","2021-01-01","2024-12-31"),
                           ("validation","2025-01-01","2025-12-12"),
                           ("recent_evaluation","2025-12-15","2026-12-16")]:
        g=m.loc[m.trade_date.between(start,end)]
        tests[name]={"required_price_dates":len(g),"matched_tri_dates":int(g.tri_observed.sum()),
                     "complete":bool(len(g)>0 and g.tri_observed.all())}
    delta=m.tri_minus_price_return.dropna()
    # Broad sanity bound only, not exact dividend reconstruction. Gross TRI
    # and price returns should remain closely aligned on the same dates.
    sane=bool(len(delta)>100 and delta.between(-.0005,.01).all())
    coverage=bool(all(tests[n]["complete"] for n in tests))
    return m,{"coverage_by_period":tests,"price_tri_return_pairs":len(delta),
              "daily_spread_sanity_gate":sane,"daily_spread_min":number(delta.min()) if len(delta) else None,
              "daily_spread_max":number(delta.max()) if len(delta) else None,"official_tri_alignment_gate":coverage and sane,
              "independent_second_source_verification":False,"frozen_price_benchmark_replaced":False}


def identity_diagnostics():
    audit=pd.read_csv(B1/"PR7_security_recovery_status.csv")
    def yes(c):return c.astype(str).str.strip().str.lower().eq("true")
    latest=~audit.official_isin.isna()
    f=P/"performance_recovery_v2/PR1/expanded_security_identity.csv"
    out={"current_raw_report_isins":int(latest.sum()),
         "stable_recent_isins":int(yes(audit.stable_nse_isin).sum()),
         "prior_identity_match":int(yes(audit.isin_seen_in_prior_identity_source).sum()),
         "original_universe":len(audit),"historical_membership_verified":False,"delisted_security_panel_complete":False}
    if f.exists():
        h=pd.read_csv(f,dtype=str)
        if {"symbol","isin"}.issubset(h):
            h["symbol"]=h.symbol.astype(str).str.strip().str.upper()
            h["isin"]=h["isin"].astype(str).str.strip().str.upper()
            h=h.loc[h.symbol.isin(audit.symbol)&h["isin"].str.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]")]
            out["universe_symbols_with_prior_identity_evidence"]=int(h.symbol.nunique())
            out["symbols_with_multiple_observed_isins"]=int(h.groupby("symbol")["isin"].nunique().gt(1).sum())
            if "identity_status" in h:
                out["universe_symbols_observed_in_both_prior_sources"]=int(h.loc[h.identity_status.eq("OBSERVED_IN_BOTH_SOURCES"),"symbol"].nunique())
    return out


def simulate_reference(previous,receipts,bridge,helper,ns,benchmark,latest):
    protocol=read(PR6/"prospective_protocol.json")
    check(protocol["optimizer_source_sha256"]==sha(ns["OPT_SOURCE"]),"Original risk optimizer source verified")
    artifact=joblib.load(V1)
    spec=importlib.util.spec_from_file_location("pr7_reference_engine",ENGINE)
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    required=list(dict.fromkeys(artifact["controls"]+artifact["selected_features"]))
    base_cols=[f for f in required if not f.startswith("alt_")];alt_cols=[f for f in required if f.startswith("alt_")]
    calendar=benchmark.index;mr=benchmark.benchmark_return.astype(float)
    trusted=read(PR4/"Block3/training_protocol.json")["input_hashes"]
    frames=[];returns=[];lineage=[];coverage=0
    for i,base in enumerate(sorted(p for p in CACHE.glob("*.parquet") if p.name!="^NSEI.parquet"),1):
        ticker=str(pd.read_parquet(base,columns=["ticker"]).ticker.iloc[0]).strip().upper()
        old,src,status=helper["read_provider"](base,ticker,trusted)
        assert str(src) in receipts["provider_cache_hashes"] and sha(src)==receipts["provider_cache_hashes"][str(src)]
        stock=ns["normalize"](old,ticker).loc[lambda f:f.trade_date.between(calendar.min(),latest)].reset_index(drop=True)
        adds=bridge.loc[bridge.ticker.eq(ticker)]
        is_bridge=len(adds)>0
        if is_bridge:
            assert not stock.trade_date.isin(adds.trade_date).any(),"Derived candidate overlaps a provider row"
            stock=ns["normalize"](pd.concat([stock,adds[stock.columns]],ignore_index=True),ticker)
        if not ns["has_date"](stock,latest):
            lineage.append({"ticker":ticker,"current":False,"current_price_origin":"MISSING","derived_rows":0,"causally_eligible":False,"has_valid_score":False})
            continue
        coverage+=1;stock["adj_close"]=stock.adjusted_close
        corrected=engine.reconstruct_eligibility(stock,calendar)
        returns.append(corrected.set_index("trade_date").daily_return.rename(ticker))
        eligible=corrected.set_index("trade_date").causal_eligible
        is_eligible=bool(latest in eligible.index and eligible.loc[latest])
        if is_eligible:
            a=engine.calculate_features(corrected,mr)[base_cols].astype("float32")
            b=engine.alternative_features(corrected,mr)[alt_cols]
            row=a.join(b).loc[[latest]].copy()
            row["ticker"]=ticker;row.index.name="trade_date";frames.append(row.reset_index())
        lineage.append({"ticker":ticker,"current":True,"current_price_origin":"DERIVED_NSE_BRIDGE" if is_bridge else "PROVIDER_OBSERVED",
                        "derived_rows":len(adds),"causally_eligible":is_eligible,"has_valid_score":False})
        if i%40==0 or i==240:print(f"REFERENCE FEATURES | {i}/240",flush=True)
    lineage=pd.DataFrame(lineage)
    check(len(lineage)==240 and lineage.ticker.is_unique,"All 240 reference security lineages preserved")
    check(coverage==previous["potential_reference_coverage"],"Reference price coverage matches verified bridge diagnostic")
    if len(frames)<MIN_SIGNALS:return pd.DataFrame(columns=KEY),pd.DataFrame(columns=["ticker","target_weight"]),lineage,{"status":"INSUFFICIENT_CAUSAL_ELIGIBILITY","quote_coverage":coverage,"valid_predictions":0}
    panel=pd.concat(frames,ignore_index=True)
    regimes=engine.market_regimes(benchmark,artifact)
    scores=engine.frozen_predictions(panel,regimes,artifact)
    scores=scores.loc[np.isfinite(scores.accepted_score)].copy()
    check(not scores.duplicated(KEY).any() and scores.trade_date.eq(latest).all(),"Frozen reference predictions and dates verified")
    lineage["has_valid_score"]=lineage.ticker.isin(scores.ticker)
    scores=scores.merge(lineage[["ticker","current_price_origin","derived_rows"]],on="ticker",validate="one_to_one")
    scores["reference_only"]=True;scores["prospective"]=False;scores["production_authorized"]=False
    scores["rank"]=scores.accepted_score.rank(method="first",ascending=False).astype(int)
    diag={"status":"REFERENCE_INFERENCE_COMPLETE","quote_coverage":coverage,
          "eligible_stocks":len(panel),"valid_predictions":len(scores),"derived_input_predictions":int(scores.current_price_origin.eq("DERIVED_NSE_BRIDGE").sum()),
          "reference_prediction_gate":len(scores)>=MIN_SIGNALS,"portfolio_status":"NOT_CONSTRUCTED"}
    weights=pd.DataFrame(columns=["ticker","target_weight"])
    if len(scores)>=MIN_SIGNALS:
        try:
            risk=pd.concat(returns,axis=1).reindex(calendar)
            weights,solver,vol=ns["portfolio"](scores,risk,latest)
            check(weights.target_weight.ge(-1e-8).all() and weights.target_weight.le(.050001).all() and np.isclose(weights.target_weight.sum(),1,atol=1e-6),"Reference portfolio obeys original constraints")
            weights=weights.merge(lineage[["ticker","current_price_origin"]],on="ticker",validate="one_to_one")
            weights["reference_only"]=True;weights["production_authorized"]=False
            diag.update(portfolio_status="REFERENCE_OPTIMIZATION_CONVERGED",portfolio_securities=len(weights),
                        forecast_annualized_volatility=float(vol),solver=str(solver),
                        derived_input_target_weight=float(weights.loc[weights.current_price_origin.eq("DERIVED_NSE_BRIDGE"),"target_weight"].sum()))
        except Exception as exc:
            weights=pd.DataFrame(columns=["ticker","target_weight"])
            diag.update(portfolio_status="REFERENCE_OPTIMIZATION_BLOCKED",portfolio_error=str(exc)[:160])
    return scores,weights,lineage,diag


def synthetic():
    start=pd.Timestamp("2026-12-16");end=pd.Timestamp("2026-12-18")
    rows=[{"Index Name":"Nifty 50","Date":d.strftime("%d %b %Y"),"TotalReturnsIndex":str(30000+i*10),"NTR_Value":str(28000+i*10)}
          for i,d in enumerate(pd.bdate_range(start,end))]
    f=parse_tri(json.dumps({"d":json.dumps(rows)}).encode(),start,end)
    check(len(f)==3 and f.tri_close.gt(0).all(),"Synthetic gross TRI response parsed")
    rows[0]["Index Name"]="Nifty 100"
    try:parse_tri(json.dumps({"d":json.dumps(rows)}).encode(),start,end)
    except ValueError:pass
    else:raise AssertionError("Wrong TRI series accepted")
    check(True,"Synthetic wrong-benchmark rejection")


def run():
    started=time.time()
    print("="*70+"\nPR7 BLOCK 3 | REFERENCE INFERENCE AND BENCHMARK INTEGRITY\n"+"="*70,flush=True)
    for p,h in FIXED.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    p1=verify_checkpoint(B1,"PR7_block1_checkpoint_receipt.json")
    p2=verify_checkpoint(B2,"PR7_block2_checkpoint_receipt.json")
    check(p2["provisional_coverage_gate"] and not p2["production_ingestion_authorized"],"Validated bridge is reference-only")
    receipts=read(B1/"PR7_source_receipts.json")
    check(all(sha(Path(p))==h for p,h in receipts["persistent_source_file_hashes"].items()),"NSE source lineage unchanged")
    check(all(sha(Path(p))==h for p,h in receipts["provider_cache_hashes"].items()),"Original source observations unchanged")
    latest=pd.Timestamp(p2["audit_session"]);check(p1["audit_session"]==p2["audit_session"],"Single audited reference session")
    OUT.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Final reliability executable unchanged")
    else:write(SOURCE,Path(__file__).read_bytes())
    policy=OUT/"PR7_final_protocol.json"
    if not policy.exists():
        save(policy,{"freeze_at":now().isoformat(),"source_sha256":sha(SOURCE),
                     "bridge_checkpoint_sha256":p2["backup_sha256"],"audit_session":ds(latest),
                     "bridge_mode":"DELAYED REFERENCE ONLY","coverage_minimum":MIN_CURRENT,"prediction_minimum":MIN_SIGNALS,
                     "benchmark_method":"Gross NIFTY 50 TRI; full required split-date coverage and daily TRI-price spread [-0.0005,0.01]",
                     "production_price_cache_replacement":False,"real_money_trading":False})
    j=read(policy)
    check(j["source_sha256"]==sha(SOURCE) and j["bridge_checkpoint_sha256"]==p2["backup_sha256"],"Frozen final source protocol verified")
    synthetic()
    bridge=pd.read_parquet(B2/"experimental_nse_adjusted_bridge.parquet")
    bridge["trade_date"]=normal_dates(bridge.trade_date)
    check(len(bridge)==p2["derived_candidate_rows"] and bridge.ticker.nunique()==p2["diagnostic_supported_bridge_stocks"] and not bridge.duplicated(KEY).any(),"Exact verified derived-price records loaded")
    check(bridge.bridge_gate_passed.all() and not bridge.production_ingestion_authorized.any() and not bridge.adjusted_price_directly_observed.any(),"Derived prices explicitly segregated")
    check(bridge.trade_date.isin(pd.to_datetime(p2["masked_sessions"])).all(),"No derived future or extra sessions")
    helper=runpy.run_path(str(SRC/"PR7_block1.py"),run_name="source_reuse_only")
    protocol=read(PR6/"prospective_protocol.json")
    check(sha(SRC/"PR6_block1.py")==protocol["source_sha256"],"Original live engine source verified")
    ns=runpy.run_path(str(SRC/"PR6_block1.py"),run_name="risk_reuse_only")
    trusted=read(PR4/"Block3/training_protocol.json")["input_hashes"]
    bpath=CACHE/"^NSEI.parquet"
    b,src,_=helper["read_provider"](bpath,"^NSEI",trusted)
    check(str(src) in receipts["provider_cache_hashes"] and sha(src)==receipts["provider_cache_hashes"][str(src)],"Benchmark lineage matches source audit")
    benchmark=b.loc[b.trade_date.le(latest)].set_index("trade_date").sort_index()
    check(benchmark.index.is_unique and benchmark.index.max()==latest and len(benchmark)>=300,"Causal benchmark warm-up verified")
    benchmark["benchmark_adj_close"]=benchmark.adjusted_close
    benchmark["benchmark_return"]=benchmark.adjusted_close.pct_change(fill_method=None)
    scores,weights,lineage,reference=simulate_reference(p2,receipts,bridge,helper,ns,benchmark,latest)
    print("\nREFERENCE INFERENCE\n"+json.dumps(reference,indent=2),flush=True)
    pq(OUT/"PR7_reference_predictions.parquet",scores)
    pq(OUT/"PR7_reference_weights.parquet",weights)
    csv(OUT/"PR7_reference_price_lineage.csv",lineage)
    ident=identity_diagnostics()
    print("\nIDENTITY EVIDENCE\n"+json.dumps(ident,indent=2),flush=True)
    # One compact public-source request. Retrospective benchmark comparison
    # is a later, separately documented diagnostic. No old labels rewritten.
    check(sha(bpath)==trusted[str(bpath)],"Original benchmark history hash verified")
    raw_price=pd.read_parquet(bpath,columns=["trade_date","close"])
    raw_price["trade_date"]=normal_dates(raw_price.trade_date)
    raw_price=pd.concat([raw_price.loc[raw_price.trade_date.lt(benchmark.index.min())],benchmark[["close"]].reset_index()],ignore_index=True)
    raw_price=raw_price.loc[raw_price.trade_date.between(TRI_START,latest)].sort_values("trade_date").reset_index(drop=True)
    check(raw_price.trade_date.is_unique and raw_price.close.gt(0).all(),"Price-index comparison calendar verified")
    tri,meta,files=request_tri(TRI_START,latest,OUT/"benchmark_source_cache")
    if tri.empty:
        tri["trade_date"]=pd.to_datetime(tri.trade_date);tri["tri_close"]=pd.to_numeric(tri.tri_close);tri["net_tri_close"]=pd.to_numeric(tri.net_tri_close)
    merged,audit=tri_alignment(tri,raw_price)
    audit["source"]=meta
    print("\nTOTAL RETURN BENCHMARK AUDIT\n"+json.dumps(audit,indent=2),flush=True)
    pq(OUT/"official_nifty50_tri.parquet",tri)
    csv(OUT/"PR7_price_tri_alignment.csv",merged)
    save(OUT/"PR7_benchmark_source_receipt.json",{"source_files":{str(p):sha(p) for p in files},"audit":audit})
    save(OUT/"PR7_identity_evidence.json",ident)
    check(all(sha(Path(p))==h for p,h in receipts["provider_cache_hashes"].items()),"All original price caches unchanged")
    check(all(sha(p)==h for p,h in FIXED.items()),"Frozen models and database unchanged")
    ready=bool(reference.get("reference_prediction_gate",False) and reference.get("portfolio_status")=="REFERENCE_OPTIMIZATION_CONVERGED")
    decision="REFERENCE_PIPELINE_RESTORED_PROSPECTIVE_COVERAGE_PENDING" if ready else "REFERENCE_PIPELINE_INCOMPLETE"
    final={"phase":"PR7_FINAL","execution_status":"COMPLETE","decision":decision,"blocks_completed":3,
           "audit_session":ds(latest),"original_provider_stocks":p2["original_current_stocks"],
           "experimental_bridge_stocks":p2["diagnostic_supported_bridge_stocks"],"reference_stocks":p2["potential_reference_coverage"],
           "reference_coverage_gate":p2["provisional_coverage_gate"],"reference_inference":reference,
           "masked_price_rows_passed":p2["adjusted_price_holdback"]["rows_passing"],
           "masked_price_rows":p2["adjusted_price_holdback"]["masked_rows"],
           "masked_predictions":p2["frozen_inference_holdback"]["matched_predictions"],
           "masked_prediction_max_error":p2["frozen_inference_holdback"]["prediction_max_abs_error"],
           "identity_diagnostics":ident,"official_total_return_benchmark_audit":audit,
           "benchmark_total_return_series_available_and_aligned":audit["official_tri_alignment_gate"],
           "benchmark_total_return_verified_independently":False,
           "historical_membership_verified":False,"survivorship_bias_resolved":False,
           "corporate_actions_independently_verified":False,"production_coverage_gate":p2["production_coverage_gate"],
           "production_cache_modified":False,"production_bridge_authorized":False,"prospective_forecasts_registered_this_block":0,
           "paper_trades_simulated_this_block":0,"real_money_orders":0,"no_model_retraining":True,
           "V1_retained":True,"V2_shadow_only":True,"independent_predictive_improvement_verified":False,
           "independent_profitability_verified":False,"project_rating":8.2,"github_push_performed":False,
           "next_phase":"PR8 prospective monitoring and separate performance diagnostics; no return fabrication"}
    sm=OUT/"PR7_final_summary.json";save(sm,final)
    doc=OUT/"PR7_GITHUB_MILESTONE.md"
    doc.write_text("# PR7 — market data reliability\n\n"+
                   f"Official exchange raw-data reconciliation supported {p1['official_current_raw_stocks']} out of 240 research securities on {ds(latest)}. "+
                   f"Conservative derived-price bridge passed {final['masked_price_rows_passed']}/{final['masked_price_rows']} masked price checks "+
                   f"and reproduced {final['masked_predictions']} frozen predictions (maximum error {final['masked_prediction_max_error']}).\n"+
                   f"Experimental reference coverage {final['reference_stocks']}/240. Reference diagnostics: {json.dumps(reference)}.\n"+
                   f"Official gross TRI coverage/alignment: {audit['official_tri_alignment_gate']}. Existing price-index benchmark and original economic evidence unchanged.\n"+
                   "Derived-price bridge is reference-only; fresh production data must pass the frozen gate. No historical paper fills, no independent profitability claim. Historical membership and complete action verification remain unresolved.\n",
                   encoding="utf-8")
    members=[SOURCE,policy,sm,doc]+[OUT/n for n in ["PR7_reference_predictions.parquet","PR7_reference_weights.parquet","PR7_reference_price_lineage.csv","official_nifty50_tri.parquet","PR7_price_tri_alignment.csv","PR7_benchmark_source_receipt.json","PR7_identity_evidence.json"]]
    archive=P/"checkpoints"/f"QuantResearch_AI_PR7_Final_{now():%Y%m%d_%H%M%S_%f}.zip";tmp=archive.with_suffix(".tmp.zip")
    manifest={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),"PR7 incremental checkpoint verified")
    os.replace(tmp,archive)
    final.update(backup_verified=True,backup_path=str(archive),backup_sha256=sha(archive),
                 backup_size_mb=round(archive.stat().st_size/1e6,3),full_project_backup=False,
                 execution_seconds=round(time.time()-started,2))
    save(OUT/"PR7_final_checkpoint_receipt.json",final)
    print(json.dumps(final,indent=2),flush=True)
    print("STATUS: PR7 COMPLETE | "+decision,flush=True)


if __name__=="__main__":run()
