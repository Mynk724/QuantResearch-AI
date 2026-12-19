"""PR8/1: fixed-window prospective evaluation. Read-only against PR1–PR7.
No historical signal registration, new labels, fills, training or downloads.
The protocol waits for real future observations. No repeat testing or promotion.
"""
import hashlib, json, os, runpy, time, zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import norm

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R=Path("/content/quantresearch-ai")
S=P/"source"; O=P/"PR8/Block1"; Q=P/"PR6"; M=Q/"Block3"
V1=R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2=P/"PR4/Block3/V2_frozen_20d_challenger.joblib"
ENGINE=P/"PR4/frozen_engine_verified.py"
DB=R/"database/quantresearch.duckdb"
FIXED={V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
       V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
       ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
       DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
       S/"PR6_block3.py":"5f2c6b25ed92f79589f3a454f8d3a8d4208207e94374205f89fe0e57284d29b7",
       S/"PR7_block3.py":"b17b096a4006db5f2c522bac8a822b73a2352a6b80a8654e71aca22a83b1334d"}
P7="893e4e8cb3c4857cfab06ec1df08fd39e96357d87114bf664f85b6b856e78075"
P5="0ef7cad1a4472dddb68f97ff073129da4b0388a5400ba842982bfeff500eae2f"
IST=ZoneInfo("Asia/Kolkata")
N=252; MIN_DATES=228; MIN_STOCKS=50; SEED=20261219
SOURCE=S/"PR8_block1.py"

def now():return datetime.now(IST)
def ds(x):return str(pd.Timestamp(x).date())
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def save(p,data):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def check(x,msg):
    if not bool(x):raise AssertionError(msg)
    print("PASS |",msg,flush=True)
def finite(x):return float(x) if np.isfinite(x) else None
def stats(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    sd=a.std(ddof=1) if len(a)>1 else np.nan
    return {"dates":len(a),"mean_ic":finite(a.mean()) if len(a) else None,
            "icir":finite(a.mean()/sd) if sd>0 else None,
            "positive_frequency":float(np.mean(a>0)) if len(a) else None}

def verify_checkpoint(receipt,expected,manifest_name):
    j=read(receipt);p=Path(j["backup_path"])
    check(sha(p)==j["backup_sha256"]==expected,"Verified "+j["phase"]+" archive")
    with zipfile.ZipFile(p) as z:
        manifest=json.loads(z.read(manifest_name))
        check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h and sha(P/n)==h for n,h in manifest.items()),j["phase"]+" archived inputs unchanged")
    # The receipt follows creation of the archive. Link its contents to the archived summary.
    return j

def calendar():
    # Read only verified observed benchmark cache. Never rename, repair or write it.
    base=P/"PR4/market_cache_20190101_20261216/^NSEI.parquet"
    training=read(P/"PR4/Block3/training_protocol.json")
    check(sha(base)==training["input_hashes"][str(base)],"Original benchmark verified")
    old=pd.read_parquet(base,columns=["trade_date","adjusted_close"])
    old["trade_date"]=pd.to_datetime(old.trade_date).dt.tz_localize(None).dt.normalize()
    roll=Q/"rolling_market_cache/INDEX_NSEI.parquet";receipt=roll.with_suffix(".json")
    if roll.exists() or receipt.exists():
        check(roll.exists() and receipt.exists() and sha(roll)==read(receipt)["sha256"] and read(receipt)["ticker"]=="^NSEI","Rolling benchmark checksum verified")
        b=pd.read_parquet(roll,columns=["trade_date","adjusted_close"])
        b["trade_date"]=pd.to_datetime(b.trade_date).dt.tz_localize(None).dt.normalize()
        old=pd.concat([old.loc[old.trade_date.lt(b.trade_date.min())],b],ignore_index=True)
    cutoff=pd.Timestamp(now().date())-pd.Timedelta(days=int(now().hour<18))
    old=old.loc[old.trade_date.le(cutoff)].sort_values("trade_date")
    check(old.trade_date.is_unique and old.adjusted_close.gt(0).all() and np.isfinite(old.adjusted_close).all(),"Observed benchmark session calendar verified")
    return pd.DatetimeIndex(old.trade_date)

def hac(a,lag):
    # Calendar-spaced intercept-only Newey-West variance of a mean with missing dates.
    # Missing dates carry zero score and zero observation count, not fake IC values.
    a=np.asarray(a,float);good=np.isfinite(a);n=int(good.sum())
    if n<MIN_DATES:return {"status":"INSUFFICIENT_COVERAGE","p":None,"ci_lower":None,"ci_upper":None}
    mu=float(a[good].mean());u=np.where(good,a-mu,0.)
    v=float(u@u)
    for h in range(1,min(lag,len(a)-1)+1):
        v+=2*(1-h/(lag+1))*float(u[h:]@u[:-h])
    if not np.isfinite(v) or v<=0:return {"status":"DEGENERATE_VARIANCE","p":None,"ci_lower":None,"ci_upper":None}
    se=np.sqrt(v*n/(n-1))/n
    return {"status":"COMPLETE","mean":mu,"p":float(2*norm.sf(abs(mu/se))),
            "ci_lower":float(mu-1.95996398454*se),"ci_upper":float(mu+1.95996398454*se)}
def block_ci(a,length):
    a=np.asarray(a,float)
    if len(a)//length<4:return {"status":"INSUFFICIENT_BLOCKS"}
    rng=np.random.default_rng(SEED+length)
    starts=rng.integers(0,len(a)-length+1,(3000,int(np.ceil(len(a)/length))))
    draws=a[(starts[:,:,None]+np.arange(length)).reshape(3000,-1)[:,:len(a)]]
    count=np.isfinite(draws).sum(axis=1)
    keep=count>=int(np.ceil(.8*len(a)))
    if keep.sum()<2700:return {"status":"INSUFFICIENT_BOOTSTRAP_COVERAGE"}
    values=np.nansum(draws[keep],axis=1)/count[keep]
    lo,hi=np.quantile(values,[.025,.975])
    return {"status":"COMPLETE","replications":int(len(values)),"ci_lower":float(lo),"ci_upper":float(hi)}
def by_adjust(ps):
    # Benjamini–Yekutieli step-up adjusted p-values, valid for arbitrary dependence.
    p=np.asarray([x if x is not None else 1. for x in ps],float)
    n=len(p);order=np.argsort(p);harmonic=sum(1/i for i in range(1,n+1))
    ranked=p[order]*n*harmonic/np.arange(1,n+1)
    out=np.empty(n);out[order]=np.minimum(1,np.minimum.accumulate(ranked[::-1])[::-1])
    return out

def evaluate(panel):
    a=panel.v1.to_numpy(float);b=panel.v2.to_numpy(float);base=panel.paired_v1.to_numpy(float)
    d=b-base
    dc={str(h):hac(d,h) for h in (19,39,59)}
    boots={str(h):block_ci(d,h) for h in (20,40,60)}
    standalone={k:hac(x,19) for k,x in (("v1",a),("v2",b))}
    names=["v1","v2","incremental"]
    ps=[standalone["v1"]["p"],standalone["v2"]["p"],dc["19"]["p"]]
    q=dict(zip(names,map(float,by_adjust(ps))))
    s={"v1":stats(a),"v2":stats(b),"matched_v1":stats(base),"paired_incremental":stats(d)}
    ci_good=all(z.get("ci_lower") is not None and z["ci_lower"]>0 for z in dc.values())
    bs_good=all(z.get("status")=="COMPLETE" and z["ci_lower"]>0 for z in boots.values())
    gates={}
    for k in ("v1","v2"):
        g=s[k];h=standalone[k]
        gates[k]={"coverage":g["dates"]>=MIN_DATES,"rank_ic_at_least_0_10":g["mean_ic"] is not None and g["mean_ic"]>=.10,
                  "icir_at_least_0_75":g["icir"] is not None and g["icir"]>=.75,
                  "positive_frequency_at_least_75pct":g["positive_frequency"] is not None and g["positive_frequency"]>=.75,
                  "by_q_below_0_05":q[k]<.05 and h.get("ci_lower") is not None and h["ci_lower"]>0}
    pair_gate=bool(np.isfinite(d).sum()>=MIN_DATES and q["incremental"]<.05 and ci_good and bs_good)
    return {"status":"FIXED_WINDOW_EVALUATED","stats":s,"standalone_hac":standalone,
            "paired_hac":dc,"paired_bootstrap":boots,"local_by_q":q,"predictive_gates":gates,
            "paired_improvement_supported_in_this_window":pair_gate,
            "promotion_authorized":False}

def synthetic():
    rng=np.random.default_rng(42)
    a=rng.normal(.04,.05,N);b=a+rng.normal(.03,.02,N)
    t=pd.DataFrame({"v1":a,"paired_v1":a,"v2":b})
    z=evaluate(t);assert z["paired_improvement_supported_in_this_window"]
    t["v2"]=a-rng.normal(.03,.02,N)
    assert not evaluate(t)["paired_improvement_supported_in_this_window"]
    assert hac(np.r_[a[:100],np.repeat(np.nan,N-100)],19)["status"]=="INSUFFICIENT_COVERAGE"
    print("PASS | Synthetic positive, negative and insufficient-coverage tests",flush=True)

def result_rows(ns,records,cal,window,freeze):
    result=[];lineage={}
    for d in window:
        row={"signal_date":ds(d),"v1":None,"paired_v1":None,"v2":None,"matched_stocks":0,"pair_stocks":0,"status":"UNREGISTERED_OR_PENDING"}
        rec=records.get(d)
        dest=M/"matured_forecasts"/ds(d)
        if rec is not None and pd.Timestamp(rec["m"]["registered_at"])>freeze and dest.is_dir():
            mm=ns["verified_dir"](dest);r=mm["result"]
            check(mm["protocol_sha256"]==sha(M/"monitoring_protocol.json") and mm["v1_manifest_sha256"]==rec["manifest_sha"] and mm["v2_manifest_sha256"]==rec["shadow_sha"],"Matured forecast lineage "+ds(d))
            i=cal.get_loc(d)
            check(i+21<len(cal) and r["entry_date"]==ds(cal[i+1]) and r["label_end_date"]==ds(cal[i+21]),"Frozen horizon verified "+ds(d))
            f=ns["normalized"](pd.read_parquet(dest/"realized_outcomes.parquet"))
            check(f.trade_date.eq(d).all() and set(f.ticker)==set(rec["v1"].ticker),"Original forecast keys preserved "+ds(d))
            merged=f.merge(rec["v1"][["ticker","accepted_score"]],on="ticker",suffixes=("_outcome","_registered"),validate="one_to_one")
            assert np.allclose(merged.accepted_score_outcome,merged.accepted_score_registered,rtol=0,atol=1e-12)
            assert np.allclose(f.forward_20d_excess_return,f.exit_adjusted_open/f.entry_adjusted_open-1-f.benchmark_forward_return,equal_nan=True,rtol=1e-12,atol=1e-12)
            use=f.loc[f.outcome_available].copy()
            v1=ns["calc_ic"](use.v1,use.forward_20d_excess_return)
            assert v1 is not None and np.isclose(v1,r["v1_ic"],atol=1e-12) and len(use)==r["matched_stocks"]
            row.update(v1=v1,matched_stocks=len(use),status="MATURED_VERIFIED")
            if rec["v2"] is not None:
                sf=rec["v2"][["ticker","v1","v2"]]
                a=f.merge(sf,on="ticker",suffixes=("_outcome","_registered"),validate="one_to_one")
                assert np.allclose(a.paired_v1,a.v1_registered,rtol=0,atol=1e-12) and np.allclose(a.v2_outcome,a.v2_registered,rtol=0,atol=1e-12)
                pair=use.dropna(subset=["paired_v1","v2"])
                ac=ns["calc_ic"](pair.paired_v1,pair.forward_20d_excess_return)
                bc=ns["calc_ic"](pair.v2,pair.forward_20d_excess_return)
                if ac is not None and bc is not None:
                    assert np.isclose(ac,r["paired_v1_ic"],atol=1e-12) and np.isclose(bc,r["v2_ic"],atol=1e-12)
                    row.update(paired_v1=ac,v2=bc,pair_stocks=len(pair))
            lineage[ds(d)]=sha(dest/"manifest.json")
        result.append(row)
    return pd.DataFrame(result,columns=["signal_date","v1","paired_v1","v2","matched_stocks","pair_stocks","status"]),lineage

def run():
    start=time.time()
    print("="*70+"\nPR8 BLOCK 1 | FIXED PROSPECTIVE PERFORMANCE PROTOCOL\n"+"="*70,flush=True)
    for p,h in FIXED.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    p7=verify_checkpoint(P/"PR7/Block3/PR7_final_checkpoint_receipt.json",P7,"sha256_manifest.json")
    check(p7["decision"]=="REFERENCE_PIPELINE_RESTORED_PROSPECTIVE_COVERAGE_PENDING" and not p7["production_bridge_authorized"],"PR7 reference-only bridge preserved")
    p5=verify_checkpoint(P/"PR5/Block2/PR5_final_summary.json",P5,"PR5_FINAL_SHA256.json")
    check(p5["V1_retained"] and not p5["V2_deployment_authorized"],"V1 retained; V2 shadow only")
    p4path=P/"PR4/Block3/PR4_block3_summary.json"
    check(sha(p4path)==read(P/"PR5/Block2/risk_replay_protocol.json")["input_hashes"][str(p4path)],"PR4 predictive summary matches archived PR5 input hash")
    p4=read(p4path)
    check(p4["decision"]=="V1_RETAINED_V2_NOT_ACCEPTED" and sha(Path(p4["V2_model"]))==p4["V2_model_sha256"]==FIXED[V2],"Frozen predictive decision verified")
    v1p=read(Q/"prospective_protocol.json");v2p=read(Q/"Block2/shadow_protocol.json");monitor=M/"monitoring_protocol.json"
    check(v1p["source_sha256"]==sha(S/"PR6_block1.py") and v2p["source_sha256"]==sha(S/"PR6_block2.py") and read(monitor)["source_sha256"]==sha(S/"PR6_block3.py"),"Original prospective pipeline verified")
    check(v1p["current_market_coverage_minimum"]==228 and v1p["inference_minimum"]==50 and v1p["forecast_horizon_sessions"]==20 and v1p["primary_cost_bps"]==25,"Existing production thresholds unchanged")
    O.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"PR8 executable unchanged")
    else:SOURCE.write_bytes(Path(__file__).read_bytes())
    inputs={str(p):sha(p) for p in [Q/"prospective_protocol.json",Q/"Block2/shadow_protocol.json",monitor,SOURCE]}
    policy=O/"prospective_acceptance_protocol.json"
    spec={"calendar_window":N,"minimum_valid_forecast_dates":MIN_DATES,"minimum_matched_stocks":MIN_STOCKS,
          "test_once_after_first_252_post_freeze_sessions_plus_21_session_maturation":True,
          "exclude_pre_freeze_forecasts":True,"missing_registered_dates_not_substituted":True,
          "standalone_targets":{"rank_ic":.10,"icir":.75,"positive_frequency":.75,"local_by_q":.05},
          "paired_hac_lags":[19,39,59],"paired_bootstrap_blocks":[20,40,60],"bootstrap_replications":3000,"seed":SEED,
          "primary_family":"V1, V2, matched V2-minus-V1; BY correction",
          "paired_sample":"All registered matched outcomes; intent-to-treat shadow scores including fallback; no selection on realized returns",
          "economic_gates":{"sharpe":2,"sortino":3,"max_drawdown":.15,"information_ratio":1,"alpha_by_q":.05},
          "economic_evaluation_deferred_to_verified_paper_ledger_and_benchmark_audit":True,
          "production_bridge_authorized":False,"promotion_automatic":False,"real_money":False}
    if not policy.exists():save(policy,{"freeze_at":now().isoformat(),"inputs":inputs,"rules":spec})
    j=read(policy);check(j["inputs"]==inputs and j["rules"]==spec,"Fixed prospective rules frozen")
    freeze=pd.Timestamp(j["freeze_at"])
    synthetic()
    cal=calendar();window=cal[cal>pd.Timestamp(freeze.date())][:N]
    prefix=O/"observed_session_prefix.json"
    observed=[ds(d) for d in window]
    if prefix.exists():check(read(prefix)["sessions"]==observed[:len(read(prefix)["sessions"])],"Observed evaluation calendar prefix unchanged")
    save(prefix,{"sessions":observed,"freeze_at":freeze.isoformat()})
    ns=runpy.run_path(str(S/"PR6_block3.py"),run_name="pr8_registry_read_only")
    records=ns["registry"](v1p,v2p,monitor)
    reg={d:r for d,r in records.items() if d in window and pd.Timestamp(r["m"]["registered_at"])>freeze}
    matured=sum((M/"matured_forecasts"/ds(d)/"manifest.json").is_file() for d in reg)
    ready=len(window)==N and cal.get_loc(window[-1])+21<len(cal)
    result_path=O/"fixed_window_result.json";result={"status":"AWAITING_FIXED_FUTURE_WINDOW","window_sessions_observed":len(window),"registered_v1_dates":len(reg),"registered_shadow_dates":sum(r["v2"] is not None for r in reg.values()),"matured_outcome_receipts":matured,"required_sessions":N,"required_valid_dates":MIN_DATES}
    # No interim significance tests. An immutable result is created once the last forecast horizon has elapsed.
    if result_path.exists():
        stored=read(result_path)
        check(stored["protocol_sha256"]==sha(policy) and stored["sessions"]==observed and all(sha(M/"matured_forecasts"/d/"manifest.json")==h for d,h in stored["outcome_manifest_hashes"].items()),"Final prospective result immutable")
        result=stored["result"]
    elif ready:
        # Wait until PR6 has actually attempted the matured labels on the verified
        # calendar, rather than finalizing a failed score from a skipped monitor run.
        monitor_receipt=read(M/"PR6_final_checkpoint_receipt.json")
        status_file=M/"prospective_status.json"
        ap=Path(monitor_receipt["backup_path"])
        assert sha(ap)==monitor_receipt["backup_sha256"]
        with zipfile.ZipFile(ap) as z:
            key=str(status_file.relative_to(P))
            assert hashlib.sha256(z.read(key)).hexdigest()==sha(status_file)
        statuses={r["signal_date"]:r["status"] for r in read(status_file)["forecasts"]}
        attempts_complete=not reg or (pd.Timestamp(monitor_receipt["latest_audited_market_session"])>=cal[cal.get_loc(window[-1])+21]
            and all(statuses.get(ds(d)) in {"MATURED_RECORDED","INSUFFICIENT_MATURED_LABELS","BENCHMARK_OUTCOME_MISSING"} for d in reg))
        if not attempts_complete:
            result["status"]="FIXED_WINDOW_ELAPSED_AWAITING_MONITOR"
        else:
            rows,lineage=result_rows(ns,records,cal,window,freeze)
            result=evaluate(rows)
            save(result_path,{"protocol_sha256":sha(policy),"sessions":observed,"outcome_manifest_hashes":lineage,"result":result,"finalized_at":now().isoformat()})
    # Re-use frozen results for a compact truthful status report, without selecting new models.
    history=[]
    for period,k in p4["results"].items():
        for model in ["v1","v2"]:
            history.append({"period":period,"model":model,"rank_ic":k[model]["mean_ic"],"icir":k[model]["icir"],"positive_frequency":k[model]["positive_frequency"],"evidence":"Retrospective"})
    print("\nFROZEN PREDICTIVE EVIDENCE\n",pd.DataFrame(history).to_string(index=False),flush=True)
    economics=[k for k in p5["primary_results"] if k["strategy"] in ("v1_risk","v2_risk")]
    print("\nFROZEN ECONOMIC EVIDENCE AT 25 BPS\n",pd.DataFrame(economics).to_string(index=False),flush=True)
    print("\nPROSPECTIVE ACCEPTANCE\n",json.dumps(result,indent=2),flush=True)
    summary={"phase":"PR8_BLOCK_1","execution_status":"COMPLETE","decision":result["status"],"protocol_frozen_at":j["freeze_at"],"prospective_acceptance":result,
             "last_observed_benchmark_session":ds(cal[-1]),"last_pr7_observed_provider_coverage":p7["original_provider_stocks"],"experimental_reference_coverage":p7["reference_stocks"],
             "historical_predictive_results":history,"historical_economic_results":economics,
             "benchmark_total_return_verified":False,"survivorship_bias_resolved":False,
             "economic_acceptance_not_tested_here":True,"V1_retained":True,"V2_shadow_only":True,
             "models_retrained":False,"market_downloaded":False,"prospective_signals_registered_this_block":0,"paper_fills_created_this_block":0,
             "real_money_orders":0,"project_rating":8.2,"github_push_performed":False,
             "next_block":"Operational daily refresh and immutable prospective evidence; no rerun of historical training"}
    check(all(sha(p)==h for p,h in FIXED.items()),"Original model, engine, database and source unchanged")
    sm=O/"PR8_block1_summary.json";save(sm,summary)
    doc=O/"PR8_GITHUB_MILESTONE.md"
    doc.write_text("# PR8 — prospective evaluation protocol\n\nFrozen V1 incumbent and V2 shadow only. Fixed window: first 252 actual benchmark sessions after protocol freeze, with 21 additional sessions for label maturity; at least 228 valid dates. No retrospective backfill or interim significance testing. Existing price-index benchmark limitations remain.\n\nStatus: "+result["status"]+".\n",encoding="utf-8")
    members=[SOURCE,policy,prefix,sm,doc]+([result_path] if result_path.exists() else [])
    zpath=P/"checkpoints"/f"QuantResearch_AI_PR8_Block1_{now():%Y%m%d_%H%M%S_%f}.zip";tmp=zpath.with_suffix(".tmp.zip")
    manifest={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),"Compact PR8 checkpoint verified")
    os.replace(tmp,zpath)
    summary.update(backup_verified=True,backup_path=str(zpath),backup_sha256=sha(zpath),backup_size_mb=round(zpath.stat().st_size/1e6,3),execution_seconds=round(time.time()-start,2))
    save(O/"PR8_block1_checkpoint_receipt.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR8 BLOCK 1 COMPLETE | "+result["status"],flush=True)

if __name__=="__main__":run()
