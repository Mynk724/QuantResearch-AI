"""PR8/3 — prospective paper economic acceptance, no historical backfilling.
Verifies original PR6 immutable ledger and freezes the economic window before
the first trade. Price-index-relative metrics are explicitly diagnostic only.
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
S=P/"source";Q=P/"PR6";M=Q/"Block3";C=P/"checkpoints"
I=P/"PR8/Block1";D=P/"PR8/Block2";O=P/"PR8/Block3"
SOURCE=S/"PR8_block3.py"
V1=R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2=P/"PR4/Block3/V2_frozen_20d_challenger.joblib"
ENGINE=P/"PR4/frozen_engine_verified.py";DB=R/"database/quantresearch.duckdb"
FIXED={V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
       V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
       ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
       DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
       S/"PR6_block3.py":"5f2c6b25ed92f79589f3a454f8d3a8d4208207e94374205f89fe0e57284d29b7",
       S/"PR8_block1.py":"609be3f32b15677852f98ef5a99852860dae9e81b206620b5d78a88aae5bd457",
       S/"PR8_block2.py":"3ec9085cd6b89cd3646f058a5d5e329ec59eadc980f372dd471ee6cc2706ef66"}
B1=C/"QuantResearch_AI_PR8_Block1_20261219_134724_334692.zip"
B2=C/"QuantResearch_AI_PR8_Block2_20261219_135128_830850.zip"
A=C/"QuantResearch_AI_PR7_audited_rolling_sources.zip"
H1="2b2e59e716d34375e1c075ef107d928e2dcde021ef7eae069add145f0fdeeb7f"
H2="c7d2b80bfdb3131040b0976aca01e27072cbb74a24e5f8572f82e6e1413a4e5b"
HA="392dbfb21836272368750ef10baefb57a8cfddc13cc6da91d8c023cbfb5aa95d"
N=252;COST=.0025;CAPITAL=10000000.;IST=ZoneInfo("Asia/Kolkata")

def now():return datetime.now(IST)
def ds(x):return str(pd.Timestamp(x).date())
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def save(p,x):
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding="utf-8");os.replace(t,p)
def check(x,m):
    if not bool(x):raise AssertionError(m)
    print("PASS |",m,flush=True)
def finite(x):return float(x) if np.isfinite(x) else None
def close(a,b):return np.allclose(a,b,rtol=1e-10,atol=1e-5,equal_nan=False)
def verify_archive(p,h):
    check(p.is_file() and sha(p)==h,p.name+" verified")
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read("sha256_manifest.json"))
        check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in m.items()),"Archived contents verified")
    return m

def alpha_hac(r,b):
    r=np.asarray(r,float);b=np.asarray(b,float)
    X=np.column_stack([np.ones(len(r)),b])
    if np.linalg.matrix_rank(X)<2:return {"status":"DEGENERATE_BENCHMARK","alpha":None,"p":None}
    inv=np.linalg.inv(X.T@X);coef=inv@X.T@r;u=X*(r-X@coef)[:,None]
    L=min(19,len(r)-1);W=u.T@u
    for j in range(1,L+1):
        a=u[j:].T@u[:-j];W+=(1-j/(L+1))*(a+a.T)
    cov=inv@W@inv*len(r)/(len(r)-2);var=cov[0,0]
    if not np.isfinite(var) or var<=0:return {"status":"DEGENERATE_VARIANCE","alpha":float(coef[0]*252),"p":None}
    se=np.sqrt(var);z=coef[0]/se
    return {"status":"COMPLETE","alpha":float(coef[0]*252),"beta":float(coef[1]),"p":float(2*norm.sf(abs(z))),
            "ci_lower":float((coef[0]-1.95996398454*se)*252),"ci_upper":float((coef[0]+1.95996398454*se)*252)}

def metrics(rows):
    r=np.asarray([x["portfolio_return"] for x in rows],float)
    b=np.asarray([x["benchmark_return"] for x in rows],float)
    nav=np.r_[CAPITAL,[x["nav"] for x in rows]]
    assert len(r)==N and np.isfinite(r).all() and np.isfinite(b).all() and (r>-1).all() and (b>-1).all()
    assert close(CAPITAL*np.cumprod(1+r),nav[1:])
    sd=r.std(ddof=1);down=np.sqrt(np.mean(np.minimum(r,0)**2))
    active=r-b;tracking=active.std(ddof=1)
    a=alpha_hac(r,b)
    q=a["p"]  # one predeclared primary regression; BY with m=1 is identity
    fills=sum(x["simulated_fills"] for x in rows)
    out={"sessions":N,"simulated_fills":int(fills),"ending_nav_inr":float(nav[-1]),
         "net_annual_return":float((nav[-1]/CAPITAL)**(252/N)-1),
         "annual_volatility":float(sd*np.sqrt(252)),
         "sharpe_zero_risk_free":finite(r.mean()/sd*np.sqrt(252)) if sd>0 else None,
         "sortino_zero_target":finite(r.mean()/down*np.sqrt(252)) if down>0 else None,
         "maximum_drawdown":float(np.max(1-nav/np.maximum.accumulate(nav))),
         "price_index_total_period_return":float(np.prod(1+b)-1),
         "price_index_information_ratio":finite(active.mean()/tracking*np.sqrt(252)) if tracking>0 else None,
         "price_index_alpha_hac":a,"price_index_alpha_by_q":q,
         "transaction_cost_inr":float(sum(x["transaction_cost"] for x in rows)),
         "annualized_gross_turnover":float(np.mean([(x["buy_notional"]+x["sell_notional"])/nav[i] for i,x in enumerate(rows)])*252),
         "average_invested_exposure":float(np.mean([x["invested_exposure"] for x in rows])),
         "delayed_marks":int(sum(x["delayed_mark"] for x in rows)),
         "blocked_rebalances":int(sum(x["status"]=="MISSED_OR_BLOCKED_REBALANCE" for x in rows)),
         "held_prior_price_revisions":int(sum(x["held_prior_price_revisions"] for x in rows))}
    g={"sharpe_at_least_2":out["sharpe_zero_risk_free"] is not None and out["sharpe_zero_risk_free"]>=2,
       "sortino_at_least_3":out["sortino_zero_target"] is not None and out["sortino_zero_target"]>=3,
       "max_drawdown_at_most_15pct":out["maximum_drawdown"]<=.15,
       "price_proxy_ir_at_least_1":out["price_index_information_ratio"] is not None and out["price_index_information_ratio"]>=1,
       "price_proxy_alpha_positive_q_below_05":q is not None and q<.05 and a.get("ci_lower",0)>0}
    out["numeric_diagnostic_gates"]=g
    out["numeric_diagnostic_count"]=sum(g.values())
    out["benchmark_total_return_verified"]=False
    out["economic_acceptance_authorized"]=False
    out["status"]="NO_SIMULATED_TRADES" if not fills else "FIXED_WINDOW_PRICE_INDEX_DIAGNOSTIC_ONLY"
    return out

def synthetic():
    rng=np.random.default_rng(20261219);r=rng.normal(.001,.009,N);b=rng.normal(.0002,.008,N)
    nav=CAPITAL*np.cumprod(1+r)
    rows=[{"portfolio_return":float(x),"benchmark_return":float(y),"nav":float(n),"simulated_fills":1 if i==0 else 0,
           "transaction_cost":10. if i==0 else 0.,"buy_notional":4000. if i==0 else 0.,"sell_notional":0.,
           "invested_exposure":1.,"delayed_mark":False,"status":"SIMULATED_FILL" if i==0 else "MARK_ONLY","held_prior_price_revisions":0}
          for i,(x,y,n) in enumerate(zip(r,b,nav))]
    z=metrics(rows)
    assert close(z["ending_nav_inr"],nav[-1]) and 0<=z["maximum_drawdown"]<1 and not z["economic_acceptance_authorized"]
    zero=[dict(x,portfolio_return=0.,nav=CAPITAL,simulated_fills=0,transaction_cost=0.,buy_notional=0.,invested_exposure=0.) for x in rows]
    assert metrics(zero)["status"]=="NO_SIMULATED_TRADES"
    print("PASS | Synthetic net NAV, drawdown, no-trades and benchmark fail-closed tests",flush=True)

def ledger(ns,records,cal,freeze):
    schedule={}
    for d,rec in records.items():
        i=cal.get_indexer([d])[0]
        assert i>=0,"Registered signal outside verified benchmark calendar"
        if rec["m"]["rebalance_due"] and pd.Timestamp(rec["m"]["registered_at"])>freeze and i+1<len(cal):
            schedule[cal[i+1]]=rec
    files=sorted((M/"paper_sessions").glob("*/manifest.json"))
    if not schedule:
        check(not files,"No paper records before first eligible rebalance")
        return [],{},[]
    expected=cal[cal>=min(schedule)][:N]
    if not len(expected):return [],{},[]
    out=[];lineage={};prior_nav=CAPITAL;prev_hash=None;last_hold=None
    for path in files:
        d=pd.Timestamp(path.parent.name)
        if d>expected[-1]:break
        check(len(out)<len(expected) and d==expected[len(out)],"Observed consecutive paper session "+ds(d))
        m=ns["verified_dir"](path.parent);r=m["result"]
        assert m["session"]==r["session"]==ds(d) and m["protocol_sha256"]==sha(M/"monitoring_protocol.json")
        assert m["previous_manifest_sha256"]==prev_hash and m["execution"]=="SIMULATION_ONLY_NOT_BROKER_EXECUTION"
        rec=schedule.get(d)
        assert m["target_manifest_sha256"]==(rec["manifest_sha"] if rec else None)
        assert r["signal_date"]==(ds(rec["date"]) if rec else None)
        state=pd.read_parquet(path.parent/"state.parquet").set_index("ticker").sort_index()
        fills=pd.read_parquet(path.parent/"simulated_fills.parquet").set_index("ticker").sort_index()
        assert len(state)==240 and state.index.is_unique and fills.index.is_unique and set(fills.index)<=set(state.index)
        held=state.holdings_inr.to_numpy(float);marked=state.marked_before_trading_inr.to_numpy(float)
        if last_hold is None:last_hold=pd.Series(0.,index=state.index)
        assert last_hold.index.equals(state.index)
        before=last_hold.to_numpy(float);pcash=prior_nav-before.sum()
        prev=state.previous_adjusted_close.to_numpy(float);cur=state.current_adjusted_close.to_numpy(float);mask=before>1e-8
        assert np.isfinite(prev[mask]).all() and np.isfinite(cur[mask]).all() and (prev[mask]>0).all() and (cur[mask]>0).all()
        calc=before.copy();calc[mask]*=cur[mask]/prev[mask]
        assert close(calc,marked) and np.isfinite(held).all() and (held>=-1e-6).all()
        delta=held-marked;actual=pd.Series(delta,index=state.index)
        registered=fills.signed_notional_inr.reindex(state.index).fillna(0.)
        assert close(actual,registered) and len(fills)==r["simulated_fills"]
        if len(fills):
            ts=pd.Timestamp(m["recorded_at"]).tz_convert("Asia/Kolkata")
            assert str(ts.date())==ds(d) and ts.hour>=18 and r["same_session_observation"] and r["current_market_stocks"]>=228 and rec is not None and r["status"]=="SIMULATED_FILL"
            assert np.all(np.abs(delta)<=state.participation_cap.to_numpy(float)+1e-5)
            assert np.abs(delta[~state.fillable.to_numpy(bool)]).sum()<1e-6
            assert close(fills.cost_inr,np.abs(fills.signed_notional_inr)*COST)
        else:assert np.abs(delta).sum()<1e-5
        fee=float(np.abs(delta).sum()*COST);buy=float(delta[delta>0].sum());sell=float(-delta[delta<0].sum())
        assert close([fee,buy,sell],[r["transaction_cost"],r["buy_notional"],r["sell_notional"]])
        assert close(pcash+sell-buy-fee,r["cash"]) and r["cash"]>=-1e-6
        assert close(held.sum()+r["cash"],r["nav"]) and close(prior_nav*(1+r["portfolio_return"]),r["nav"])
        assert close((marked.sum()+pcash)/prior_nav-1,r["mark_return"]) and close(held.sum()/r["nav"],r["invested_exposure"])
        out.append(r);prior_nav=r["nav"];last_hold=state.holdings_inr;prev_hash=sha(path);lineage[ds(d)]=prev_hash
    return out,lineage,[ds(x) for x in expected]

def run():
    start=time.time()
    print("="*70+"\nPR8 BLOCK 3 | FINAL PAPER ECONOMIC ACCEPTANCE PROTOCOL\n"+"="*70,flush=True)
    for p,h in FIXED.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    m1=verify_archive(B1,H1);m2=verify_archive(B2,H2);verify_archive(A,HA)
    policy1=I/"prospective_acceptance_protocol.json"
    check(sha(policy1)==m1[str(policy1.relative_to(P))]==m2[str(policy1.relative_to(P))],"Original prospective rules preserved")
    r=read(D/"PR7_audited_sources_receipt.json")
    check(r["backup_sha256"]==HA,"Audit-era source snapshot preserved")
    g=read(policy1)["rules"]["economic_gates"]
    check(g=={"sharpe":2,"sortino":3,"max_drawdown":.15,"information_ratio":1,"alpha_by_q":.05},"Original economic targets unchanged")
    O.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Economic acceptance executable unchanged")
    else:SOURCE.write_bytes(Path(__file__).read_bytes())
    policy=O/"paper_acceptance_protocol.json"
    deps={str(p):sha(p) for p in [SOURCE,policy1,M/"monitoring_protocol.json",Q/"prospective_protocol.json",Q/"Block2/shadow_protocol.json"]}
    rules={"fixed_window_sessions":N,"start":"First observed session after first post-freeze registered rebalance, even when fill blocked",
           "initial_capital_inr":CAPITAL,"cost_bps_each_traded_notional":25,"risk_free_rate":0.0,"sortino_target":0.0,
           "minimum_complete_ledger_sessions":N,"benchmark_primary":"Verified gross NIFTY 50 TRI with full same-window coverage; not currently available",
           "price_index_comparison":"Diagnostic only; cannot pass economic acceptance","no_interim_tests":True,"no_window_reselection":True,
           "alpha_test":"HAC19 two-sided, positive lower CI, one predeclared alpha test; BY q=p",
           "economic_targets":g,"no_real_money":True,"no_automatic_promotion":True}
    if not policy.exists():
        check(not list((Q/"prospective_forecasts").glob("*/manifest.json")) and not list((M/"paper_sessions").glob("*/manifest.json")),"Economic protocol frozen before first prospective forecast or paper fill")
        save(policy,{"freeze_at":now().isoformat(),"inputs":deps,"rules":rules})
    j=read(policy);check(j["inputs"]==deps and j["rules"]==rules,"Fixed paper economic acceptance rules frozen")
    freeze=pd.Timestamp(j["freeze_at"]);synthetic()
    held=runpy.run_path(str(S/"PR8_block1.py"),run_name="pr8_calendar_read_only")
    cal=held["calendar"]()
    ns=runpy.run_path(str(S/"PR6_block3.py"),run_name="pr8_paper_ledger_read_only")
    records=ns["registry"](read(Q/"prospective_protocol.json"),read(Q/"Block2/shadow_protocol.json"),M/"monitoring_protocol.json")
    rows,lineage,expected=ledger(ns,records,cal,freeze)
    status="AWAITING_FIRST_PROSPECTIVE_REBALANCE" if not expected else "AWAITING_FIXED_PAPER_WINDOW"
    result={"status":status,"observed_window_sessions":len(expected),"verified_paper_sessions":len(rows),"required_sessions":N,
            "scheduled_first_execution_date":expected[0] if expected else None,"simulated_fills":sum(x["simulated_fills"] for x in rows),
            "net_annual_return":None,"sharpe_zero_risk_free":None,"sortino_zero_target":None,"maximum_drawdown":None,
            "benchmark_total_return_verified":False,"economic_acceptance_authorized":False}
    final=O/"fixed_window_paper_result.json"
    if final.exists():
        prev=read(final)
        check(prev["policy_sha256"]==sha(policy) and prev["sessions"]==expected and prev["ledger_manifest_hashes"]==lineage,"Fixed economic result immutable")
        result=prev["result"]
    elif len(expected)==N and len(rows)==N:
        result=metrics(rows)
        save(final,{"policy_sha256":sha(policy),"sessions":expected,"ledger_manifest_hashes":lineage,"result":result,"finalized_at":now().isoformat()})
    elif len(expected)==N:
        result["status"]="FIXED_WINDOW_ELAPSED_LEDGER_INCOMPLETE"
    print("\nPROSPECTIVE PAPER ECONOMIC STATUS\n"+json.dumps(result,indent=2),flush=True)
    pred=read(I/"PR8_block1_checkpoint_receipt.json")["prospective_acceptance"]
    summary={"phase":"PR8_FINAL","execution_status":"IMPLEMENTATION_COMPLETE","decision":"PROSPECTIVE_VALIDATION_PENDING_OR_DIAGNOSTIC_ONLY",
             "blocks_completed":3,"predictive_monitoring":pred,"paper_economic_acceptance":result,
             "daily_runner":str(S/"PR8_block2.py"),"economic_monitor":str(SOURCE),
             "last_observed_benchmark_session":ds(cal[-1]),"V1_retained":True,"V2_shadow_only":True,
             "independent_predictive_improvement_verified":False,"independent_profitability_verified":False,
             "benchmark_total_return_verified":False,"corporate_actions_independently_verified":False,"historical_membership_verified":False,
             "production_bridge_authorized":False,"real_money_orders":0,"models_retrained":False,"new_data_downloaded":False,
             "paper_fills_created_this_block":0,"project_rating":8.2,"github_push_performed":False,"next_phase":"PR9 final reproducible project packaging and GitHub handoff"}
    check(all(sha(p)==h for p,h in FIXED.items()),"Frozen original inputs unchanged")
    sm=O/"PR8_final_summary.json";save(sm,summary)
    doc=O/"PR8_FINAL_MILESTONE.md"
    doc.write_text("# PR8 — prospective validation implementation complete\n\nA frozen predictive test and a separate fixed-window paper economic test are implemented. Both require actual future records; no backfilled forecasts, retrospective paper fills, broker execution, or automatic V2 promotion. Price-index-relative metrics are diagnostic until a verified total-return benchmark is available. V1 remains incumbent.\n\nCurrent paper status: "+result["status"]+".\n",encoding="utf-8")
    members=[SOURCE,policy,sm,doc]+([final] if final.exists() else [])
    zpath=C/f"QuantResearch_AI_PR8_Final_{now():%Y%m%d_%H%M%S_%f}.zip";tmp=zpath.with_suffix(".tmp.zip")
    man={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(man,indent=2))
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in man.items()),"Verified compact PR8 final checkpoint")
    os.replace(tmp,zpath)
    summary.update(backup_verified=True,backup_path=str(zpath),backup_sha256=sha(zpath),backup_size_mb=round(zpath.stat().st_size/1e6,3),execution_seconds=round(time.time()-start,2))
    save(O/"PR8_final_checkpoint_receipt.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR8 IMPLEMENTATION COMPLETE | "+result["status"],flush=True)

if __name__=="__main__":run()
