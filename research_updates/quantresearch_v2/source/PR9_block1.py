"""PR9/1 — compact, GitHub-ready research release; no publication or training."""
import hashlib, importlib.metadata, json, os, re, time, zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
R=Path("/content/quantresearch-ai"); S=P/"source"; C=P/"checkpoints"; O=P/"PR9/Block1"
SOURCE=S/"PR9_block1.py"; DAILY=S/"PR9_daily.py"
IST=ZoneInfo("Asia/Kolkata")
V1=R/"reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
V2=P/"PR4/Block3/V2_frozen_20d_challenger.joblib"
ENGINE=P/"PR4/frozen_engine_verified.py";DB=R/"database/quantresearch.duckdb"
H8="935ea332eb7fba8a7ab1de45d00cd3650fdf65c47877e9a164e8f3bd65ccaacd"
HASHES={
"PR4_block2.py":"b9dc62fd3ddc100d4813aa88e01ce311379fd06f6eda04f30d37f52c8a409601",
"PR4_block3_training.py":"497360ae3b968c895d93c636cb2fafb673dbd90d9adfc46c896f2560a2925ac1",
"PR5_block1.py":"afc51377676f4d1602cae85b9b79f353a4026d368dff010ac4828e618140527c",
"PR5_block2.py":"6691fb485c79ae388a5b59120bfe844a31c5962a2148a0f2f78bf2fdca83dd48",
"PR6_block2.py":"71cb7fdfad60b518d59e4ecd3c91998446183d84397e783a9bc39bcacee8eddb",
"PR6_block3.py":"5f2c6b25ed92f79589f3a454f8d3a8d4208207e94374205f89fe0e57284d29b7",
"PR7_block1.py":"edea748771af4995c3a6698b104e2d9c2911dccd3a14ab460b9b8f805c7fa66d",
"PR7_block2.py":"90a63df7217c08543300ae5519a730d02aaf419f17d4ebf97ca159283e997d2d",
"PR7_block3.py":"b17b096a4006db5f2c522bac8a822b73a2352a6b80a8654e71aca22a83b1334d",
"PR8_block1.py":"609be3f32b15677852f98ef5a99852860dae9e81b206620b5d78a88aae5bd457",
"PR8_block2.py":"3ec9085cd6b89cd3646f058a5d5e329ec59eadc980f372dd471ee6cc2706ef66",
"PR8_block3.py":"dbd7b841adc8b205d0edecc0e5d7d2aadb8ab0b68627d8578388e5e76ee6263e",
"PR1_acquisition_2791b2ad40e2.py":"2791b2ad40e27e5b3b005bd11adf5192e7a0431d4f255a959c9c0e52e554e4b0"}
FROZEN={V1:"e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd",
V2:"dc3fc43e27e5c6c58598a4b7af2e82e4712d9beede1a539d19cdc4c29ab4516b",
ENGINE:"6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f",
DB:"7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464"}

def now():return datetime.now(IST)
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def check(x,m):
    if not bool(x):raise AssertionError(m)
    print("PASS |",m,flush=True)
def write(p,b):
    t=p.with_suffix(p.suffix+".tmp");t.write_bytes(b);os.replace(t,p)
def save(p,obj):write(p,json.dumps(obj,indent=2,allow_nan=False).encode())
def verify_archive(path,expected,manifest="sha256_manifest.json"):
    check(path.is_file() and sha(path)==expected,path.name+" verified")
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read(manifest))
        check(z.testzip() is None and all(digest(z.read(n))==h for n,h in m.items()),"Archive file hashes verified")
    return m
def no_secret(data):
    # Lightweight conservative screen, not a guarantee or a security audit.
    patterns=[rb"gh[pousr]_[A-Za-z0-9]{25,}",rb"github_pat_[A-Za-z0-9_]{25,}",rb"hf_[A-Za-z0-9]{25,}",
              rb"sk-(?:proj-)?[A-Za-z0-9_-]{25,}",rb"AKIA[A-Z0-9]{16}",rb"-----BEGIN [A-Z ]*PRIVATE KEY-----",
              rb"(?i)(?:api[_-]?key|password|access[_-]?token|client[_-]?secret)\s*=\s*[\"'][A-Za-z0-9_\-+/=]{16,}[\"']"]
    return not any(re.search(p,data) for p in patterns)

def run():
    t=time.time()
    print("="*70+"\nPR9 BLOCK 1 | COMPACT RESEARCH RELEASE\n"+"="*70,flush=True)
    for p,h in FROZEN.items():check(p.is_file() and sha(p)==h,p.name+" verified")
    p8=read(P/"PR8/Block3/PR8_final_checkpoint_receipt.json")
    check(p8["execution_status"]=="IMPLEMENTATION_COMPLETE" and p8["V1_retained"] and p8["V2_shadow_only"],"PR8 complete; V1 retained")
    m=verify_archive(Path(p8["backup_path"]),H8)
    check(all(sha(P/n)==h for n,h in m.items()),"PR8 final archived artifacts unchanged")
    p5=read(P/"PR5/Block2/PR5_final_summary.json")
    verify_archive(Path(p5["backup_path"]),"0ef7cad1a4472dddb68f97ff073129da4b0388a5400ba842982bfeff500eae2f","PR5_FINAL_SHA256.json")
    p7=read(P/"PR7/Block3/PR7_final_checkpoint_receipt.json")
    verify_archive(Path(p7["backup_path"]),"893e4e8cb3c4857cfab06ec1df08fd39e96357d87114bf664f85b6b856e78075")
    p4=read(P/"PR4/Block3/PR4_block3_summary.json")
    pr4path=P/"PR4/Block3/PR4_block3_summary.json"
    check(sha(pr4path)==read(P/"PR5/Block2/risk_replay_protocol.json")["input_hashes"][str(pr4path)],"Frozen predictive results verified")
    protocol=read(P/"PR6/prospective_protocol.json")
    hs=dict(HASHES);hs["PR6_block1.py"]=protocol["source_sha256"]
    for name,h in hs.items():check((S/name).is_file() and sha(S/name)==h,name+" verified")
    optimizer=P/"PR5/Block2/original_optimizer_execution_functions.py"
    check(sha(optimizer)==protocol["optimizer_source_sha256"],"Exact optimizer source verified")
    O.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Release builder unchanged")
    else:write(SOURCE,Path(__file__).read_bytes())
    daily_code=("# Single entry point for an existing restored Colab project.\n"
                "from pathlib import Path\nimport hashlib\nimport runpy\n"
                "P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')\n"
                "for name,expected in [\n"
                "    ('PR8_block2.py','"+hs["PR8_block2.py"]+"'),\n"
                "    ('PR8_block3.py','"+hs["PR8_block3.py"]+"')]:\n"
                "    path=P/name\n"
                "    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, name+' hash mismatch'\n"
                "    _=runpy.run_path(str(path),run_name='__main__')\n")
    compile(daily_code,"PR9_daily.py","exec")
    if DAILY.exists():check(DAILY.read_text()==daily_code,"Daily entry point unchanged")
    else:write(DAILY,daily_code.encode())
    code={f"source/{name}":(S/name).read_bytes() for name in sorted(hs)}
    code.update({"source/PR9_block1.py":SOURCE.read_bytes(),"source/PR9_daily.py":DAILY.read_bytes(),
                 "support/frozen_engine_verified.py":ENGINE.read_bytes(),"support/original_optimizer_execution_functions.py":optimizer.read_bytes()})
    for name,raw in code.items():
        compile(raw,name,"exec")
        check(no_secret(raw),"Source syntax and credential-pattern screen: "+name)
    # Only selected research evidence, not individual security forecasts, raw vendor data,
    # model binaries, database, notebook outputs, credentials or personal files.
    evidence={"status_as_of":p8["last_observed_benchmark_session"],"project_rating_subjective":8.2,
              "prediction_horizon_sessions":20,"comparison_universe":240,
              "V1_incumbent":True,"V2_shadow_only":True,"historical_predictive_results":p4["results"],
              "historical_25bps_economic_results":p5["primary_results"],
              "economic_test_evidence":p5["paired_risk_comparisons"],
              "raw_provider_coverage":p7["original_provider_stocks"],"experimental_reference_coverage":p7["reference_stocks"],
              "reference_predictions":p7["reference_inference"]["valid_predictions"],
              "exact_masked_predictions":p7["masked_predictions"],"maximum_masked_prediction_error":p7["masked_prediction_max_error"],
              "prospective_predictive":p8["predictive_monitoring"],"paper_economic":p8["paper_economic_acceptance"],
              "independent_profitability_verified":False,"benchmark_total_return_verified":False,
              "survivorship_bias_resolved":False,"live_trading_authorized":False}
    lines=["# QuantResearch AI — V2 research release","",
           "Research platform for Indian equity cross-sectional ranking, portfolio risk optimization, historical backtesting and prospective simulated paper monitoring.",
           "This package extends the existing V1 repository. V1 remains the incumbent; V2 is an experimental shadow, not a replacement.","",
           "## Verified work","",
           "- Financial NLP: 176,460 announcements; 95,238 unique FinBERT texts; 15 NLP features and 16 delivery features.",
           "- Frozen comparison universe: 240 equities; 20-session prediction horizon.",
           "- 60 matched portfolio backtests including original risk-optimized execution replay.",
           "- Source reconciliation: 233/240 experimental reference coverage; 228 usable reference scores; 157 masked predictions reproduced with zero score error.",
           "- Daily runner enforces observed completed session, 228-stock production coverage, frozen model hashes, and no retrospective paper fills.","",
           "## Retrospective predictive evidence","",
           "| Period | V1 Rank IC | V2 Rank IC | V1 ICIR | V2 ICIR |","|---|---:|---:|---:|---:|"]
    for k,v in p4["results"].items():lines.append(f"| {k} | {v['v1']['mean_ic']:.6f} | {v['v2']['mean_ic']:.6f} | {v['v1']['icir']:.6f} | {v['v2']['icir']:.6f} |")
    lines+=["","## Retrospective risk-optimized economic evidence (25 bps)","","| Period | Model | Annual return | Sharpe | Max drawdown |","|---|---|---:|---:|---:|"]
    for v in p5["primary_results"]:
        if v["strategy"] in ("v1_risk","v2_risk"):
            lines.append(f"| {v['period']} | {v['strategy']} | {v['annual_return']:.2%} | {v['sharpe']:.3f} | {v['maximum_drawdown']:.2%} |")
    lines+=["","## Limits and acceptance status","",
            "These are retrospective, already-examined samples, not independent proof of profitability. V2 promotion was not supported.",
            "Production data coverage remains blocked at the last audited session (172/240). NSE-bridged prices are reference-only, not authorized for production or paper fills.",
            "Survivorship bias, complete corporate actions, historical membership, total-return benchmark and calibrated market impact remain unresolved.",
            "Prospective evaluation is frozen but has no registered forecasts or simulated fills at the release snapshot. Fixed windows require 252 sessions; predictive assessment additionally waits 21 sessions for labels to mature.",
            "No real-money execution, no guarantee of return, no claim of production readiness. The 8.2/10 rating is a subjective project checkpoint, not a measured financial score.",
            "","## Operation","",
            "Read [RUNBOOK.md](RUNBOOK.md). The code depends on the already-restored private Colab/Drive project and verified input artifacts. This is a source-and-evidence release, not a standalone dataset or complete environment. No vendor raw data or model binaries are included.",
            "","See [research_evidence.json](research_evidence.json) for the retained metrics."]
    runbook="""# Operating the project

The existing restored Colab runtime is required. Mount Drive and confirm the original DuckDB and frozen V1 model are present; use the existing selective restore if a new runtime lost those files. Do not reinstall or rerun historical research simply to refresh signals.

After 18:00 Asia/Kolkata on an actual completed market session, run:

```python
import runpy
_ = runpy.run_path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source/PR9_daily.py", run_name="__main__")
```

A waiting status on an ineligible session is expected. No incomplete data, stale provider price substitutes, historical signal registration or real-money orders. If coverage is below 228/240, the incumbent abstains from new signals. V2 remains shadow-only. The runner checks hashes, refreshes eligible market data, verifies new financial intelligence records, updates the paper ledger, and checks frozen prospective windows.

The workflow is manual and requires a running Colab session; no autonomous hosted scheduler is included. The fixed prospective economic window starts after the first registered, post-freeze rebalance and includes blocked executions. Price-index-relative metrics are diagnostic until a verified total-return benchmark exists.

The original data, database, models, source cache and checkpoint archives remain private in existing Drive storage. See lineage_manifest.json for the selected input hashes; exact reconstruction requires those matching artifacts. Never paste credentials into notebooks or the public repository. The release deliberately excludes raw financial data, pretrained weights, individual predictions, local caches and personal information.
"""
    packages={}
    for name in ["numpy","pandas","scipy","duckdb","pyarrow","joblib","scikit-learn","statsmodels","cvxpy","clarabel","lightgbm","yfinance","requests","torch","transformers","threadpoolctl"]:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    lineage={"source_hashes":{k:digest(v) for k,v in code.items()},
             "private_artifact_hashes":{p.name:h for p,h in FROZEN.items()},
             "historical_data_distributed":False,"all_runtime_dependencies_included":False,
             "environment_snapshot":packages,"environment_is_not_lockfile":True,
             "verified_checkpoint_hashes":{"PR5":p5["backup_sha256"],"PR7":p7["backup_sha256"],"PR8":p8["backup_sha256"]}}
    members={**code,"README.md":("\n".join(lines)+"\n").encode(),"RUNBOOK.md":runbook.encode(),
             "research_evidence.json":json.dumps(evidence,indent=2,allow_nan=False).encode(),
             "lineage_manifest.json":json.dumps(lineage,indent=2).encode()}
    for n,raw in members.items():check(no_secret(raw),"Release scan "+n)
    # This ZIP IS the incremental release backup. No duplicate full-project archive.
    root="research_updates/quantresearch_v2/"
    release=O/"QuantResearch_AI_V2_source_release.zip"
    manifest={root+n:digest(b) for n,b in members.items()}
    tmp=release.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,b in members.items():z.writestr(root+n,b)
        z.writestr(root+"SHA256_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and all(digest(z.read(n))==h for n,h in manifest.items()),"Source release ZIP integrity verified")
    if release.exists():
        with zipfile.ZipFile(release) as z:
            check(z.testzip() is None and json.loads(z.read(root+"SHA256_manifest.json"))==manifest,"Existing immutable release matches")
        tmp.unlink()
    else:os.replace(tmp,release)
    check(all(sha(p)==h for p,h in FROZEN.items()),"Original frozen project unchanged")
    summary={"phase":"PR9_BLOCK_1","execution_status":"COMPLETE","decision":"SOURCE_RELEASE_READY_FOR_REVIEW",
             "release_path":str(release),"release_sha256":sha(release),"release_files":len(members)+1,
             "release_size_mb":round(release.stat().st_size/1e6,3),"backup_verified":True,
             "daily_runner":str(DAILY),"daily_runner_sha256":sha(DAILY),"source_files":len(code),
             "raw_data_distributed":False,"database_distributed":False,"model_weights_distributed":False,
             "standalone_reproducibility_claimed":False,"credential_pattern_screen_passed":True,
             "manual_publication_review_required":True,"github_push_performed":False,"project_rating":8.2,
             "V1_retained":True,"V2_shadow_only":True,"real_money_authorized":False,
             "prospective_performance_verified":False,"models_retrained":False,"market_data_downloaded":False,
             "execution_seconds":round(time.time()-t,2),"next_block":"Review and publish scoped GitHub release; operational handoff"}
    save(O/"PR9_block1_summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: PR9 BLOCK 1 COMPLETE",flush=True)

if __name__=="__main__":run()
