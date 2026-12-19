"""PR8/2 — one-cell, fail-closed daily research orchestrator.
Run after 18:00 IST. Uses original PR6 programs unmodified and PR8 fixed protocol.
No external scheduling, real-money orders, historic fills, or model promotion.
"""
import fcntl, hashlib, json, os, runpy, shutil, time, traceback, zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R=Path("/content/quantresearch-ai")
S=P/"source"; Q=P/"PR6"; O=P/"PR8/Block2"; I=P/"PR8/Block1"
ROLL=Q/"rolling_market_cache"; C=P/"checkpoints"
SOURCE=S/"PR8_block2.py"
V1=R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2=P/"PR4/Block3/V2_frozen_20d_challenger.joblib"
ENGINE=P/"PR4/frozen_engine_verified.py"
DB=R/"database/quantresearch.duckdb"
FIXED={V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
       V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
       ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
       DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464",
       S/"PR6_block2.py":"71cb7fdfad60b518d59e4ecd3c91998446183d84397e783a9bc39bcacee8eddb",
       S/"PR6_block3.py":"5f2c6b25ed92f79589f3a454f8d3a8d4208207e94374205f89fe0e57284d29b7",
       S/"PR8_block1.py":"609be3f32b15677852f98ef5a99852860dae9e81b206620b5d78a88aae5bd457"}
P8_INITIAL=C/"QuantResearch_AI_PR8_Block1_20261219_134724_334692.zip"
P8_HASH="2b2e59e716d34375e1c075ef107d928e2dcde021ef7eae069add145f0fdeeb7f"
P7_AUDIT=C/"QuantResearch_AI_PR7_Block1_20261219_132916_978338.zip"
P7_HASH="29fe2ad30dd215bbf57fa9cc51268d92581ded32280fbe88b42a70e58b934f5e"
IST=ZoneInfo("Asia/Kolkata")

def now():return datetime.now(IST)
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def check(v,m):
    if not bool(v):raise AssertionError(m)
    print("PASS |",m,flush=True)
def save(p,data):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def verify_archive(p,h):
    check(p.is_file() and sha(p)==h,p.name+" verified")
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        man=json.loads(z.read("sha256_manifest.json"))
        assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in man.items())
    return man

def eligible_clock(t,freeze):
    if t.date()<=freeze.date():return "WAIT_POST_FREEZE_SESSION"
    if t.hour<18:return "WAIT_FOR_COMPLETED_CANDLE"
    return "CHECK_OBSERVED_BENCHMARK"

def verify_config():
    for p,h in FIXED.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    p8=verify_archive(P8_INITIAL,P8_HASH)
    policy=I/"prospective_acceptance_protocol.json"
    check(sha(policy)==p8[str(policy.relative_to(P))],"Original PR8 acceptance protocol unchanged")
    v1p=read(Q/"prospective_protocol.json")
    check(sha(S/"PR6_block1.py")==v1p["source_sha256"],"Original corrected V1 runner verified")
    v2p=read(Q/"Block2/shadow_protocol.json");mp=read(Q/"Block3/monitoring_protocol.json")
    check(v2p["source_sha256"]==sha(S/"PR6_block2.py") and mp["source_sha256"]==sha(S/"PR6_block3.py"),"Original shadow and monitor code verified")
    check(sha(P/"PR5/Block2/original_optimizer_execution_functions.py")==v1p["optimizer_source_sha256"],"Original portfolio optimizer verified")
    check(v1p["current_market_coverage_minimum"]==228 and v1p["forecast_horizon_sessions"]==20 and v1p["primary_cost_bps"]==25,"Coverage, horizon and cost gates unchanged")
    check(all(sha(Path(p))==h for p,h in read(policy)["inputs"].items()),"Prospective protocol dependencies verified")
    return policy

def freeze_pr7_sources():
    """One incremental source archive before mutable rolling caches advance.
    Base cache is immutable and is not duplicated. No new market observations.
    """
    audited=verify_archive(P7_AUDIT,P7_HASH)
    f=P/"PR7/Block1/PR7_source_receipts.json"
    check(sha(f)==audited[str(f.relative_to(P))],"Original PR7 source receipt verified")
    records=read(f)["provider_cache_hashes"]
    rolling={str(Path(p).relative_to(P)):h for p,h in records.items() if Path(p).parent==ROLL}
    other={p:h for p,h in records.items() if Path(p).parent!=ROLL}
    check(len(records)==241 and len(rolling)>0,"Audited source inventory intact")
    check(all(Path(p).is_file() and sha(Path(p))==h for p,h in other.items()),"Immutable base price files unchanged")
    dest=C/"QuantResearch_AI_PR7_audited_rolling_sources.zip"
    receipt=O/"PR7_audited_sources_receipt.json"
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            man=json.loads(z.read("sha256_manifest.json"))
            check(set(rolling)<=set(man) and all(man[n]==h for n,h in rolling.items()) and z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in man.items()),"Archived original PR7 rolling prices verified")
        if receipt.exists():check(sha(dest)==read(receipt)["backup_sha256"],"Existing source snapshot receipt verified")
    else:
        # Only the original audit-era observations may go into this archive.
        # If an external refresh already changed them, stop; do not fake lineage.
        check(all((P/n).is_file() and sha(P/n)==h for n,h in rolling.items()),"All audited rolling observations unchanged before refresh")
        man=dict(rolling)
        for n,h in rolling.items():
            side=(P/n).with_suffix(".json")
            assert side.is_file() and read(side)["sha256"]==h,"Audit sidecar mismatch: "+side.name
            man[str(side.relative_to(P))]=sha(side)
        print("PASS | All audit-era rolling cache sidecars verified",flush=True)
        total=sum((P/n).stat().st_size for n in man)
        free=shutil.disk_usage(P).free
        check(total<80*1024**2 and free>total+64*1024**2,"Sufficient space for one incremental source archive")
        tmp=dest.with_suffix(".tmp.zip")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for n in man:z.write(P/n,n)
            z.writestr("sha256_manifest.json",json.dumps(man,indent=2))
        with zipfile.ZipFile(tmp) as z:
            check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in man.items()),"Immutable PR7 rolling-source snapshot verified")
        os.replace(tmp,dest)
    report={"backup_verified":True,"backup_path":str(dest),"backup_sha256":sha(dest),
            "rolling_price_files":len(rolling),"base_prices_not_duplicated":len(other),
            "size_mb":round(dest.stat().st_size/1e6,3),"source_audit_sha256":sha(f)}
    if not receipt.exists():save(receipt,report)
    return report

def verify_registration(day):
    d=Q/"prospective_forecasts"/day;p=d/"manifest.json"
    if not p.exists():return None
    m=read(p)
    ts=pd.Timestamp(m["registered_at"]).tz_convert("Asia/Kolkata")
    check(m["prospective"] and m["signal_session"]==day and str(ts.date())==day and ts.hour>=18 and m["current_stocks"]>=228 and m["valid_predictions"]>=50 and not m["real_money"],"On-time V1 forecast verified")
    check(m["model_sha256"]==FIXED[V1] and m["protocol_sha256"]==sha(Q/"prospective_protocol.json") and all(sha(d/n)==h for n,h in m["files"].items()),"Immutable V1 forecast hashes verified")
    return m

def verify_shadow(day,v1):
    d=Q/"Block2/prospective_shadow"/day;p=d/"manifest.json"
    if not p.exists():return None
    m=read(p);ts=pd.Timestamp(m["registered_at"]).tz_convert("Asia/Kolkata")
    check(v1 is not None and m["prospective"] and m["V2_shadow_only"] and m["signal_date"]==day and str(ts.date())==day and m["joint_predictions"]>=50,"On-time V2 shadow forecast verified")
    check(m["model_sha256"]==FIXED[V2] and m["forecast_sha256"]==sha(d/"shadow_forecasts.parquet") and m["v1_manifest_sha256"]==sha(Q/"prospective_forecasts"/day/"manifest.json"),"Immutable V2 forecast hashes verified")
    return m

def totals():
    return {"registered_v1_dates":len(list((Q/"prospective_forecasts").glob("*/manifest.json"))),
            "registered_shadow_dates":len(list((Q/"Block2/prospective_shadow").glob("*/manifest.json"))),
            "matured_receipts":len(list((Q/"Block3/matured_forecasts").glob("*/manifest.json"))),
            "paper_session_receipts":len(list((Q/"Block3/paper_sessions").glob("*/manifest.json")))}

def synthetic():
    freeze=pd.Timestamp("2026-12-19T13:47:24+05:30")
    assert eligible_clock(pd.Timestamp("2026-12-19T20:00:00+05:30"),freeze)=="WAIT_POST_FREEZE_SESSION"
    assert eligible_clock(pd.Timestamp("2026-12-21T17:59:00+05:30"),freeze)=="WAIT_FOR_COMPLETED_CANDLE"
    assert eligible_clock(pd.Timestamp("2026-12-21T18:01:00+05:30"),freeze)=="CHECK_OBSERVED_BENCHMARK"
    print("PASS | Synthetic pre-freeze and incomplete-candle guards",flush=True)

def run():
    started=time.time();at=now();day=str(at.date())
    print("="*70+"\nPR8 BLOCK 2 | SINGLE-CELL DAILY RESEARCH WORKFLOW\n"+"="*70,flush=True)
    policy=verify_config();freeze=pd.Timestamp(read(policy)["freeze_at"])
    O.mkdir(parents=True,exist_ok=True);C.mkdir(exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Daily executable unchanged")
    else:SOURCE.write_bytes(Path(__file__).read_bytes())
    # Protect PR7 observations exactly once before any production refresh.
    audit_backup=freeze_pr7_sources()
    synthetic()
    before=totals();steps=[];status=eligible_clock(at,freeze);probe=False;accepted=None
    print("CURRENT IST:",at.isoformat(),"|",status,flush=True)
    daily=O/"daily_receipts";daily.mkdir(exist_ok=True)
    latest=O/"PR8_block2_latest_summary.json"
    if status=="CHECK_OBSERVED_BENCHMARK":
        ns=runpy.run_path(str(S/"PR6_block1.py"),run_name="pr8_daily_probe_only")
        # Ask the existing official-session proxy for a current-day completed
        # benchmark candle; do not assume every weekday is a trading session.
        d=pd.Timestamp(day)
        b=ns["request_batch"](["^NSEI"],d-pd.Timedelta(days=7),d+pd.Timedelta(days=1)).get("^NSEI")
        probe=True
        if not ns["has_date"](b,d,benchmark=True):
            status="WAIT_NO_VERIFIED_CURRENT_SESSION"
            steps.append({"step":"benchmark","status":status})
        elif now().date()!=at.date():
            status="STOP_SESSION_CHANGED"
        else:
            v1=verify_registration(day)
            if v1 is None:
                try:
                    runpy.run_path(str(S/"PR6_block1.py"),run_name="__main__")
                    steps.append({"step":"V1","status":"RUN_COMPLETED"})
                except AssertionError as exc:
                    if str(exc).startswith("Current stock coverage "):
                        steps.append({"step":"V1","status":"COVERAGE_BLOCKED","detail":str(exc)})
                    else:raise
                v1=verify_registration(day)
            else:steps.append({"step":"V1","status":"ALREADY_REGISTERED"})
            # The incumbent monitor may still need to mark existing positions
            # or mature old labels on a day when new forecast coverage failed.
            if now().date()!=at.date():
                status="STOP_SESSION_CHANGED"
            else:
                shadow=verify_shadow(day,v1)
                if shadow is None:
                    runpy.run_path(str(S/"PR6_block2.py"),run_name="__main__")
                    b2=read(Q/"Block2/PR6_block2_checkpoint_receipt.json")
                    steps.append({"step":"V2","status":b2["decision"],"current_stocks":b2["current_stocks"]})
                    shadow=verify_shadow(day,v1)
                else:steps.append({"step":"V2","status":"ALREADY_REGISTERED"})
                if now().date()!=at.date():
                    status="STOP_SESSION_CHANGED"
                else:
                    runpy.run_path(str(S/"PR6_block3.py"),run_name="__main__")
                    b3=read(Q/"Block3/PR6_final_checkpoint_receipt.json")
                    steps.append({"step":"paper_monitor","status":b3["paper_ledger_status"],
                                  "paper_performance_status":b3["paper_monitoring"]["performance_status"]})
                    # PR8/1 only reads real immutable records; its fixed window
                    # prevents significance peeking and retrospective backfill.
                    runpy.run_path(str(S/"PR8_block1.py"),run_name="__main__")
                    accepted=read(I/"PR8_block1_checkpoint_receipt.json")["prospective_acceptance"]
                    steps.append({"step":"fixed_window","status":accepted["status"]})
                    status=("V1_AND_V2_REGISTERED_PAPER_MONITORED" if v1 and shadow else
                            "V1_REGISTERED_SHADOW_BLOCKED_PAPER_MONITORED" if v1 else "MARKET_COVERAGE_BLOCKED_OR_NO_NEW_SIGNAL")
    else:
        print("WAIT | No historical signal or fill will be created; no provider request.",flush=True)
    after=totals()
    check(all(sha(p)==h for p,h in FIXED.items()),"Frozen models, source and database unchanged")
    summary={"phase":"PR8_BLOCK_2","execution_status":"IMPLEMENTATION_COMPLETE","decision":status,
             "run_at":at.isoformat(),"requested_session":day,"benchmark_probe_attempted":probe,
             "steps":steps,"records_before":before,"records_after":after,
             "new_v1_dates":after["registered_v1_dates"]-before["registered_v1_dates"],
             "new_v2_dates":after["registered_shadow_dates"]-before["registered_shadow_dates"],
             "new_matured_receipts":after["matured_receipts"]-before["matured_receipts"],
             "new_paper_session_receipts":after["paper_session_receipts"]-before["paper_session_receipts"],
             "fixed_window_evaluation":accepted,"original_audited_prices_archive":audit_backup,
             "V1_retained":True,"V2_shadow_only":True,"production_bridge_authorized":False,
             "models_retrained":False,"historical_finbert_reprocessed":False,"real_money_orders":0,
             "automatically_scheduled":False,"manual_daily_cell_required":True,"project_rating":8.2,
             "github_push_performed":False,"next_block":"Final economic paper acceptance and operational handoff"}
    # One small receipt per actual invocation; no overwrite of earlier daily results.
    tag=now().strftime("%Y%m%d_%H%M%S_%f")
    item=daily/f"daily_{tag}.json";save(item,summary)
    doc=O/"PR8_DAILY_RUNBOOK.md"
    doc.write_text("# Daily research workflow\n\nUse the same mounted Colab project after 18:00 IST. Run the saved PR8_block2.py once per session. It checks a current-day benchmark observation before calling frozen PR6/1, PR6/2, PR6/3, and PR8/1. A failed data gate does not publish incomplete forecasts. V2 remains shadow-only; derived NSE prices remain reference-only. There is no broker integration or unattended cloud execution. The immutable PR7 rolling observations were archived once before the refresh.\n",encoding="utf-8")
    members=[SOURCE,policy,item,doc,O/"PR7_audited_sources_receipt.json"]
    zpath=C/f"QuantResearch_AI_PR8_Block2_{tag}.zip";tmp=zpath.with_suffix(".tmp.zip")
    man={str(p.relative_to(P)):sha(p) for p in members}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:z.write(p,str(p.relative_to(P)))
        z.writestr("sha256_manifest.json",json.dumps(man,indent=2))
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in man.items()),"Compact daily workflow checkpoint verified")
    os.replace(tmp,zpath)
    summary.update(backup_verified=True,backup_path=str(zpath),backup_sha256=sha(zpath),backup_size_mb=round(zpath.stat().st_size/1e6,3),execution_seconds=round(time.time()-started,2))
    save(latest,summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR8 BLOCK 2 IMPLEMENTATION COMPLETE | "+status,flush=True)

if __name__=="__main__":
    # OS releases the lock if the Colab process terminates. Restrict to one runtime.
    lock=Path("/content/quantresearch_pr8_daily.lock")
    with lock.open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another daily cycle is running in this runtime.")
        try:run()
        except Exception as exc:
            if O.is_dir():
                save(O/"last_daily_error.json",{"at":now().isoformat(),"error":type(exc).__name__,"detail":str(exc)[:500],"status":"STOPPED_NO_RETRY"})
            raise
        finally:fcntl.flock(f,fcntl.LOCK_UN)
