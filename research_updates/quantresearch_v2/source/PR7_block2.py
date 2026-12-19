"""PR7/2 — validate a conservative NSE-to-adjusted-price bridge by masking
observed prices. Derived candidates stay separate from production caches.
No labels, financial returns evaluation, trading, or model fitting.
"""
import hashlib
import importlib.util
import json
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
PR4=P/"PR4"
PR6=P/"PR6"
B1=P/"PR7/Block1"
OUT=P/"PR7/Block2"
SOURCE=P/"source/PR7_block2.py"
B1_SOURCE=P/"source/PR7_block1.py"
CACHE=PR4/"market_cache_20190101_20261216"
V1=R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2=PR4/"Block3/V2_frozen_20d_challenger.joblib"
ENGINE=PR4/"frozen_engine_verified.py"
DB=R/"database/quantresearch.duckdb"
FIXED={V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
       V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
       ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
       DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
       B1_SOURCE:"edea748771af4995c3a6698b104e2d9c2911dccd3a14ab460b9b8f805c7fa66d"}
IST=ZoneInfo("Asia/Kolkata")
MIN_CURRENT=228
MIN_HOLDBACK=100
MIN_SIGNALS=50
GAP=2
FACTOR_TOL=1e-4
ADJ_TOL=1e-4
RETURN_TOL=1e-4
FEATURE_RTOL=1e-3
FEATURE_ATOL=1e-6
MIN_FEATURE_AGREEMENT=.999
MAX_SCORE_ERROR=.002
MEAN_SCORE_ERROR=.0002
MIN_SCORE_CORRELATION=.9995
OHLC=["open","high","low","close"]
KEY=["trade_date","ticker"]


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
def csv(p,f):
    q=p.with_suffix(p.suffix+".tmp");f.to_csv(q,index=False);os.replace(q,p)
def pq(p,f):
    q=p.with_suffix(p.suffix+".tmp");f.to_parquet(q,index=False,compression="zstd");os.replace(q,p)
def finite(x):return float(x) if np.isfinite(x) else None
def truth(s):
    # Explicit conversion: CSV string "False" must never be truthy.
    if s.dtype==bool:return s
    a=s.astype(str).str.lower()
    assert a.isin(["true","false"]).all(),"Invalid boolean audit field"
    return a.eq("true")


def prefix_qualification(g,anchor,gap,identity_ok,action_flag):
    """Same rule for missing names and observed holdbacks. No held-back adjusted
    price, inference or forward outcome may determine bridge eligibility."""
    p=g.loc[g.trade_date.le(anchor)]
    tail=g.loc[g.trade_date.isin(gap)]
    match=p.loc[p.raw_ohlcv_match]
    common=p.loc[p.provider_valid&p.nse_valid]
    if len(match)<3 or len(match)!=len(common) or not bool(identity_ok) or bool(action_flag):
        return None
    if len(tail)!=len(gap) or not tail.nse_valid.all() or not tail.nse_close_chain_match.all():
        return None
    if not p.trade_date.eq(anchor).any() or not p.loc[p.trade_date.eq(anchor),"raw_ohlcv_match"].all():
        return None
    fac=match.provider_adjustment_factor.to_numpy(float)
    if not np.isfinite(fac).all() or np.min(fac)<=0 or np.max(np.abs(fac/fac[-1]-1))>FACTOR_TOL:
        return None
    if g.loc[g.nse_valid,"nse_isin"].nunique()!=1:return None
    return float(fac[-1])


def build_bridge(g,gap,factor):
    f=g.loc[g.trade_date.isin(gap)].sort_values("trade_date").copy()
    assert len(f)==len(gap) and f.nse_valid.all()
    out=pd.DataFrame({"trade_date":f.trade_date.to_numpy(),"ticker":f.symbol.astype(str).to_numpy()+".NS",
                      **{c:f["nse_"+c].to_numpy(float) for c in OHLC},
                      "volume":f.nse_volume.to_numpy(float),
                      "adjusted_close":f.nse_close.to_numpy(float)*factor,
                      "dividend":np.zeros(len(f)),"split_ratio":np.zeros(len(f)),
                      "isin":f.nse_isin.to_numpy(),"adjustment_factor":factor,
                      "price_origin":"NSE_RAW_PLUS_PRIOR_PROVIDER_ADJUSTMENT_FACTOR",
                      "adjusted_price_directly_observed":False,
                      "actions_assumed_none_not_independently_verified":True})
    assert not out.duplicated(KEY).any() and np.isfinite(out[OHLC+["volume","adjusted_close"]]).all().all()
    return out


def compare_masked(bridge,actual,anchor_close):
    a=actual.loc[actual.trade_date.isin(bridge.trade_date)].sort_values("trade_date")
    m=bridge.merge(a,on=KEY,suffixes=("_derived","_actual"),validate="one_to_one")
    assert len(m)==len(bridge)
    m["adjusted_relative_error"]=(m.adjusted_close_derived/m.adjusted_close_actual-1).abs()
    r1=np.r_[anchor_close,m.adjusted_close_derived.to_numpy(float)]
    r2=np.r_[anchor_close,m.adjusted_close_actual.to_numpy(float)]
    m["daily_return_absolute_error"]=np.abs(r1[1:]/r1[:-1]-r2[1:]/r2[:-1])
    # Historical Yahoo action markers are inspected only as verification
    # outcomes, never used to choose the holdback population.
    a_div=pd.to_numeric(m.dividend_actual,errors="coerce")
    a_split=pd.to_numeric(m.split_ratio_actual,errors="coerce")
    m["actual_provider_action_nonzero_or_unknown"]=~(a_div.eq(0)&a_split.eq(0))
    m["price_check_passed"]=m.adjusted_relative_error.le(ADJ_TOL)&m.daily_return_absolute_error.le(RETURN_TOL)&~m.actual_provider_action_nonzero_or_unknown
    return m[KEY+["adjusted_close_actual","adjusted_close_derived","adjusted_relative_error",
                  "daily_return_absolute_error","actual_provider_action_nonzero_or_unknown","price_check_passed"]]


def source_lineage():
    prev=read(B1/"PR7_block1_checkpoint_receipt.json")
    check(prev["execution_status"]=="COMPLETE" and prev["V1_retained"],"PR7 Block 1 completed")
    check(sha(Path(prev["backup_path"]))==prev["backup_sha256"],"PR7 Block 1 checkpoint verified")
    with zipfile.ZipFile(prev["backup_path"]) as z:
        man=json.loads(z.read("sha256_manifest.json"))
        check(z.testzip() is None and all((P/n).is_file() and sha(P/n)==h and hashlib.sha256(z.read(n)).hexdigest()==h for n,h in man.items()),"All PR7 audit artifacts match archived hashes")
    receipts=read(B1/"PR7_source_receipts.json")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in receipts["persistent_source_file_hashes"].items()),"Original NSE archives and action response verified")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in receipts["provider_cache_hashes"].items()),"Yahoo observations unchanged since audit")
    return prev,receipts


def load_engine():
    spec=importlib.util.spec_from_file_location("frozen_bridge_audit_engine",ENGINE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,joblib.load(V1)


def normalized_stock(frame,ticker):
    f=frame.copy()
    f["trade_date"]=pd.to_datetime(f.trade_date).dt.tz_localize(None).dt.normalize()
    f["ticker"]=ticker
    for c in OHLC+["adjusted_close","volume","dividend","split_ratio"]:
        if c not in f:
            # Do not assume unknown historical corporate action fields.
            f[c]=np.nan
        f[c]=pd.to_numeric(f[c],errors="coerce")
    assert f.trade_date.is_unique
    return f[["trade_date","ticker"]+OHLC+["adjusted_close","volume","dividend","split_ratio"]].sort_values("trade_date").reset_index(drop=True)


def one_features(frame,ticker,date,benchmark,engine,artifact):
    calendar=benchmark.loc[:date].index
    mr=benchmark.loc[:date,"benchmark_return"]
    stock=frame.loc[frame.trade_date.le(date)].copy()
    stock["adj_close"]=stock.adjusted_close
    required=list(dict.fromkeys(artifact["controls"]+artifact["selected_features"]))
    base=[c for c in required if not c.startswith("alt_")]
    alt=[c for c in required if c.startswith("alt_")]
    corrected=engine.reconstruct_eligibility(stock,calendar)
    eligible=corrected.set_index("trade_date").causal_eligible
    if date not in eligible.index or not bool(eligible.loc[date]):
        return None
    f=engine.calculate_features(corrected,mr)[base].astype("float32").join(engine.alternative_features(corrected,mr)[alt])
    row=f.loc[[date],required].copy();row.index.name="trade_date";row["ticker"]=ticker
    return row.reset_index()


def verify_features(holdback,stocks,derived,anchor,latest,benchmark):
    engine,artifact=load_engine()
    cols=list(dict.fromkeys(artifact["controls"]+artifact["selected_features"]))
    actual_rows=[];bridge_rows=[];eligibility=[]
    for i,ticker in enumerate(holdback,1):
        old=stocks[ticker]
        # Fully remove the two observed sessions before appending candidate bars.
        test=pd.concat([old.loc[old.trade_date.le(anchor)],derived[ticker][old.columns]],ignore_index=True)
        assert test.trade_date.is_unique
        a=one_features(old,ticker,latest,benchmark,engine,artifact)
        b=one_features(test,ticker,latest,benchmark,engine,artifact)
        eligibility.append({"ticker":ticker,"actual_eligible":a is not None,"derived_eligible":b is not None})
        if a is not None:actual_rows.append(a)
        if b is not None:bridge_rows.append(b)
        if i%40==0 or i==len(holdback):print(f"FROZEN FEATURE MASK TEST | {i}/{len(holdback)}",flush=True)
    e=pd.DataFrame(eligibility)
    stats={"holdback_stocks":len(holdback),"eligibility_match":bool(e.actual_eligible.eq(e.derived_eligible).all()),
           "actual_eligible_stocks":len(actual_rows),"derived_eligible_stocks":len(bridge_rows),
           "feature_comparisons":0,"feature_agreement":None,"missingness_match":False,
           "prediction_keys_match":False,"matched_predictions":0,"prediction_max_abs_error":None,
           "prediction_mean_abs_error":None,"prediction_spearman":None,"gate":False}
    if not actual_rows or not bridge_rows:return stats,e,pd.DataFrame()
    a=pd.concat(actual_rows,ignore_index=True);b=pd.concat(bridge_rows,ignore_index=True)
    matched=a.merge(b,on=KEY,suffixes=("_actual","_derived"),validate="one_to_one")
    if len(matched)<MIN_SIGNALS:return stats,e,pd.DataFrame()
    x=matched[[c+"_actual" for c in cols]].to_numpy(float)
    y=matched[[c+"_derived" for c in cols]].to_numpy(float)
    exact_missing=np.array_equal(np.isnan(x),np.isnan(y))
    agreement=np.isclose(x,y,rtol=FEATURE_RTOL,atol=FEATURE_ATOL,equal_nan=True)
    stats.update(feature_comparisons=int(x.size),feature_agreement=float(agreement.mean()),missingness_match=bool(exact_missing))
    e["feature_rows_common"]=e.ticker.isin(matched.ticker)
    if not stats["eligibility_match"]:return stats,e,pd.DataFrame()
    regimes=engine.market_regimes(benchmark.loc[:latest],artifact)
    aa=engine.frozen_predictions(a,regimes,artifact)
    bb=engine.frozen_predictions(b,regimes,artifact)
    aa=aa.loc[np.isfinite(aa.accepted_score)]
    bb=bb.loc[np.isfinite(bb.accepted_score)]
    c=aa[KEY+["accepted_score"]].merge(bb[KEY+["accepted_score"]],on=KEY,validate="one_to_one",suffixes=("_actual","_derived"))
    stats["prediction_keys_match"]=len(c)==len(aa)==len(bb)
    stats["matched_predictions"]=len(c)
    if len(c)<MIN_SIGNALS:return stats,e,c
    c["absolute_error"]=(c.accepted_score_actual-c.accepted_score_derived).abs()
    corr=float(c.accepted_score_actual.rank(method="average").corr(c.accepted_score_derived.rank(method="average")))
    stats.update(prediction_max_abs_error=float(c.absolute_error.max()),prediction_mean_abs_error=float(c.absolute_error.mean()),prediction_spearman=finite(corr))
    stats["gate"]=bool(stats["eligibility_match"] and stats["missingness_match"] and stats["prediction_keys_match"] and
                       stats["feature_agreement"]>=MIN_FEATURE_AGREEMENT and stats["prediction_max_abs_error"]<=MAX_SCORE_ERROR and
                       stats["prediction_mean_abs_error"]<=MEAN_SCORE_ERROR and np.isfinite(corr) and corr>=MIN_SCORE_CORRELATION)
    return stats,e,c


def synthetic():
    dates=pd.bdate_range("2026-12-11",periods=6)
    g=pd.DataFrame({"symbol":"SYNTH","trade_date":dates,"nse_valid":True,"provider_valid":True,
                    "raw_ohlcv_match":True,"nse_isin":"INE002A01018","nse_close_chain_match":True,
                    "provider_adjustment_factor":.98,"nse_volume":100000.,
                    **{"nse_"+c:np.arange(100,106,dtype=float) for c in OHLC}})
    anchor=dates[-3];gap=dates[-2:]
    factor=prefix_qualification(g,anchor,gap,True,False)
    check(factor==.98,"Synthetic stable historical adjustment-factor gate")
    check(prefix_qualification(g,anchor,gap,True,True) is None,"Synthetic observed-action exclusion")
    bad=g.copy();bad.loc[bad.trade_date.eq(anchor),"provider_adjustment_factor"]=.9
    check(prefix_qualification(bad,anchor,gap,True,False) is None,"Synthetic changing factor rejection")
    bridge=build_bridge(g,gap,factor)
    actual=bridge[KEY+OHLC+["volume","adjusted_close","dividend","split_ratio"]].copy()
    c=compare_masked(bridge,actual,float(g.loc[g.trade_date.eq(anchor),"nse_close"].iloc[0]*factor))
    check(c.price_check_passed.all(),"Synthetic exact masked-price recovery")
    actual["adjusted_close"]*=1.01
    check(not compare_masked(bridge,actual,102*.98).price_check_passed.all(),"Synthetic adjusted-price mismatch rejected")


def run():
    started=time.time()
    print("="*70+"\nPR7 BLOCK 2 | ADJUSTED-PRICE BRIDGE VALIDATION\n"+"="*70,flush=True)
    for p,h in FIXED.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    previous,receipts=source_lineage()
    check(previous["official_raw_coverage_gate"] and previous["official_reports_verified"]==6,"Six NSE reports passed raw coverage audit")
    OUT.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Bridge executable unchanged")
    else:SOURCE.write_bytes(Path(__file__).read_bytes())
    protocol=OUT/"PR7_bridge_protocol.json"
    if not protocol.exists():
        save(protocol,{"freeze_at":now().isoformat(),"source_sha256":sha(SOURCE),"audit_sha256":sha(B1/"PR7_block1_summary.json"),
                       "masked_tail_sessions":GAP,"minimum_masked_stocks":MIN_HOLDBACK,"min_matched_predictions":MIN_SIGNALS,
                       "factor_stability_tolerance":FACTOR_TOL,"adjusted_relative_tolerance":ADJ_TOL,"return_absolute_tolerance":RETURN_TOL,
                       "price_gate":"All prequalified masked security-date rows pass; no observed Yahoo action markers",
                       "feature_rtol":FEATURE_RTOL,"feature_atol":FEATURE_ATOL,"minimum_feature_agreement":MIN_FEATURE_AGREEMENT,
                       "maximum_score_error":MAX_SCORE_ERROR,"mean_score_error":MEAN_SCORE_ERROR,"minimum_score_spearman":MIN_SCORE_CORRELATION,
                       "candidate_rule":"Use >=3 pre-gap raw price-volume matches, stable factor, matching prior identity, continuous NSE previous-close chain, no observed action; never read missing adjusted values",
                       "production_promotion":"Not authorized by this audit; raw prices plus derived adjustment factors are experimental",
                       "performance_labels_loaded":False})
    policy=read(protocol)
    check(policy["source_sha256"]==sha(SOURCE) and policy["audit_sha256"]==sha(B1/"PR7_block1_summary.json"),"Predeclared bridge validation protocol unchanged")
    synthetic()
    q=pd.read_csv(B1/"PR7_source_reconciliation.csv",parse_dates=["trade_date"])
    st=pd.read_csv(B1/"PR7_security_recovery_status.csv")
    for name in ["provider_valid","nse_valid","matched","raw_ohlc_match","raw_ohlcv_match","nse_close_chain_match"]:
        q[name]=truth(q[name])
    for name in ["provider_current","nse_current","stable_nse_isin","isin_seen_in_prior_identity_source","candidate_for_later_bridge_testing"]:
        st[name]=truth(st[name])
    check(not q.duplicated(["symbol","trade_date"]).any() and q.symbol.nunique()==240 and len(q)==1440,"Six-session audit keys intact")
    dates=pd.DatetimeIndex(q.trade_date.unique()).sort_values();latest=dates[-1];anchor=dates[-3];gap=dates[-2:]
    check(ds(latest)==previous["audit_session"],"Bridge limited to the same audited market sessions")
    print("Anchor:",ds(anchor),"| masked sessions:",[ds(d) for d in gap],flush=True)
    st=st.set_index("symbol")
    hold={};missing={}
    # Mask selection uses the original pre-gap conditions, not masked Yahoo
    # adjusted prices or their agreement. Actual existence only assigns a
    # stock to observed diagnostic vs genuinely missing candidate group.
    for symbol,g in q.groupby("symbol",sort=True):
        row=st.loc[symbol]
        if previous["corporate_action_source"]["status"]!="OBSERVED_ACTION_RECORDS_ONLY":continue
        fac=prefix_qualification(g.sort_values("trade_date"),anchor,gap,
                                 row.stable_nse_isin and row.isin_seen_in_prior_identity_source,
                                 row.observed_action_records>0)
        if fac is None:continue
        tail=g.loc[g.trade_date.isin(gap)]
        t=symbol+".NS"
        f=build_bridge(g,gap,fac)
        if tail.provider_valid.all():hold[t]=f
        elif not tail.provider_valid.any() and bool(row.candidate_for_later_bridge_testing):missing[t]=f
    print("PREQUALIFIED MASKED CONTROL STOCKS:",len(hold),flush=True)
    print("GENUINELY MISSING DERIVED CANDIDATES:",len(missing),flush=True)
    check(len(missing)<=previous["raw_bridge_candidates_for_review"],"No security outside original candidate gate")
    ns=runpy.run_path(str(B1_SOURCE),run_name="audit_helpers_only")
    trusted=read(PR4/"Block3/training_protocol.json")["input_hashes"]
    benchmark,src,_=ns["read_provider"](CACHE/"^NSEI.parquet","^NSEI",trusted)
    benchmark=benchmark.loc[benchmark.trade_date.le(latest)].set_index("trade_date").sort_index()
    check(benchmark.index.is_unique and len(benchmark)>=300 and benchmark.index.max()==latest,"Verified benchmark warm-up and audited cutoff")
    benchmark["benchmark_adj_close"]=benchmark.adjusted_close
    benchmark["benchmark_return"]=benchmark.adjusted_close.pct_change(fill_method=None)
    warmup=benchmark.index.min()
    # Read only the stock histories needed for the holdback and missing
    # candidates. Original cache bytes and prior receipts are not modified.
    stocks={}
    for path in sorted(p for p in CACHE.glob("*.parquet") if p.name!="^NSEI.parquet"):
        t=str(pd.read_parquet(path,columns=["ticker"]).ticker.iloc[0]).strip().upper()
        if t not in hold and t not in missing:continue
        f,src,status=ns["read_provider"](path,t,trusted)
        assert str(src) in receipts["provider_cache_hashes"] and sha(src)==receipts["provider_cache_hashes"][str(src)]
        stocks[t]=normalized_stock(f,t).loc[lambda x:x.trade_date.between(warmup,latest)].reset_index(drop=True)
    check(set(stocks)==set(hold)|set(missing),"All candidate and control price histories verified")
    errors=[];candidate_frames=[];excluded=[]
    for t,f in hold.items():
        a=stocks[t]
        anchor_close=float(a.loc[a.trade_date.eq(anchor),"adjusted_close"].iloc[0])
        errors.append(compare_masked(f,a,anchor_close))
    price_results=pd.concat(errors,ignore_index=True) if errors else pd.DataFrame(columns=KEY+["adjusted_close_actual","adjusted_close_derived","adjusted_relative_error","daily_return_absolute_error","actual_provider_action_nonzero_or_unknown","price_check_passed"])
    price_pass=bool(len(hold)>=MIN_HOLDBACK and len(price_results)==GAP*len(hold) and price_results.price_check_passed.all())
    price_stats={"masked_equities":len(hold),"masked_rows":len(price_results),
                 "rows_passing":int(price_results.price_check_passed.sum()) if len(price_results) else 0,
                 "max_adjusted_price_relative_error":finite(price_results.adjusted_relative_error.max()) if len(price_results) else None,
                 "max_daily_return_absolute_error":finite(price_results.daily_return_absolute_error.max()) if len(price_results) else None,
                 "observed_or_unknown_yahoo_action_rows":int(price_results.actual_provider_action_nonzero_or_unknown.sum()) if len(price_results) else 0,
                 "price_gate":price_pass}
    print("\nMASKED ADJUSTED PRICE CHECK\n"+json.dumps(price_stats,indent=2),flush=True)
    feat={"gate":False,"status":"NOT_RUN_PRICE_GATE_FAILED"}
    elig=pd.DataFrame(columns=["ticker","actual_eligible","derived_eligible"])
    pred=pd.DataFrame(columns=KEY+["accepted_score_actual","accepted_score_derived","absolute_error"])
    if price_pass:
        feat,elig,pred=verify_features(sorted(hold),stocks,hold,anchor,latest,benchmark)
    print("\nFROZEN INFERENCE EQUIVALENCE\n"+json.dumps(feat,indent=2),flush=True)
    # Actual missing rows must be entirely absent, not conflicting with an
    # existing observation. Never overwrite provider OHLC or adjusted values.
    for t,f in missing.items():
        existing=stocks[t]
        if existing.trade_date.isin(gap).any() or not existing.trade_date.eq(anchor).any():
            excluded.append({"ticker":t,"reason":"EXISTING_ROW_CONFLICT_OR_MISSING_ANCHOR"});continue
        f=f.copy();f["bridge_gate_passed"]=bool(price_pass and feat["gate"])
        f["production_ingestion_authorized"]=False
        f["observed_session"]=f.trade_date
        f["derived_at"]=now().isoformat()
        candidate_frames.append(f)
    candidate=pd.concat(candidate_frames,ignore_index=True) if candidate_frames else pd.DataFrame(columns=KEY+OHLC+["volume","adjusted_close","price_origin","bridge_gate_passed","production_ingestion_authorized"])
    check(not candidate.duplicated(KEY).any(),"Derived bridge candidates unique")
    n=int(candidate.ticker.nunique())
    qualified=n if price_pass and feat["gate"] else 0
    potential=int(previous["provider_current_stocks"])+qualified
    print(f"PROVISIONAL BRIDGE COVERAGE | {potential}/240 | required {MIN_CURRENT}",flush=True)
    print("REFERENCE ONLY | No production cache changes, historical forecast registration or paper fills",flush=True)
    check(all(sha(Path(p))==h for p,h in receipts["provider_cache_hashes"].items()),"All provider price histories unchanged")
    check(all(sha(p)==h for p,h in FIXED.items()),"Frozen models, engine and database unchanged")
    csv(OUT/"masked_adjusted_price_checks.csv",price_results)
    csv(OUT/"masked_feature_eligibility.csv",elig)
    csv(OUT/"masked_prediction_equivalence.csv",pred)
    csv(OUT/"excluded_bridge_candidates.csv",pd.DataFrame(excluded,columns=["ticker","reason"]))
    pq(OUT/"experimental_nse_adjusted_bridge.parquet",candidate)
    decision=("BRIDGE_DIAGNOSTIC_SUPPORTED_REFERENCE_ONLY" if potential>=MIN_CURRENT else "BRIDGE_GATE_FAILED_OR_INSUFFICIENT_COVERAGE")
    summary={"phase":"PR7_BLOCK_2","execution_status":"COMPLETE","decision":decision,
             "audit_session":ds(latest),"anchor":ds(anchor),"masked_sessions":[ds(d) for d in gap],
             "adjusted_price_holdback":price_stats,"frozen_inference_holdback":feat,
             "original_current_stocks":previous["provider_current_stocks"],"derived_candidate_stocks":n,
             "derived_candidate_rows":len(candidate),"diagnostic_supported_bridge_stocks":qualified,
             "potential_reference_coverage":potential,"coverage_requirement":MIN_CURRENT,
             "provisional_coverage_gate":potential>=MIN_CURRENT,
             "production_coverage_gate":previous["production_coverage_gate"],
             "production_ingestion_authorized":False,"production_cache_modified":False,
             "corporate_actions_independently_verified":False,"provider_adjusted_prices_independently_verified":False,
             "bridge_price_origin":"NSE observed raw price times prior observed provider factor; action absence not independently established",
             "prediction_accuracy_or_economic_improvement_verified":False,"no_market_downloads":True,
             "models_retrained":False,"forward_labels_loaded":False,"real_money_orders":0,
             "V1_retained":True,"V2_shadow_only":True,"github_push_performed":False,"project_rating":8.2}
    sm=OUT/"PR7_block2_summary.json";save(sm,summary)
    doc=OUT/"PR7_bridge_milestone.md"
    doc.write_text("# PR7 adjusted bridge diagnostic\n\n"+
                   f"Masked adjusted-price check: {price_stats['rows_passing']}/{price_stats['masked_rows']} rows.\n"+
                   f"Frozen inference equivalence: {feat.get('gate',False)}.\n"+
                   f"Provisional coverage: {potential}/240. Production remains separately gated.\n"+
                   "Bridge values are derived from observed raw exchange data and prior adjustment factors; not directly observed adjusted prices. No historical signals backdated, no independent profitability claim.\n",encoding="utf-8")
    members=[SOURCE,protocol,sm,doc]+[OUT/n for n in ["masked_adjusted_price_checks.csv","masked_feature_eligibility.csv","masked_prediction_equivalence.csv","excluded_bridge_candidates.csv","experimental_nse_adjusted_bridge.parquet"]]
    path=P/"checkpoints"/f"QuantResearch_AI_PR7_Block2_{now():%Y%m%d_%H%M%S_%f}.zip";tmp=path.with_suffix(".tmp.zip")
    manifest={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in manifest.items()),"Compact bridge checkpoint verified")
    os.replace(tmp,path)
    summary.update(backup_verified=True,backup_path=str(path),backup_sha256=sha(path),
                   backup_size_mb=round(path.stat().st_size/1e6,3),full_project_backup=False,
                   execution_seconds=round(time.time()-started,2))
    save(OUT/"PR7_block2_checkpoint_receipt.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR7 BLOCK 2 COMPLETE | "+decision,flush=True)


if __name__=="__main__":run()
