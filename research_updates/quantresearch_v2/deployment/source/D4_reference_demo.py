"""Add verified historical research output to the public dashboard.
PR7 reference inference is explicitly segregated from production and paper trading.
No model fitting, new market data, retrospective signal registration, or private-data upload.
"""
import copy
import getpass
import hashlib
import html
import io
import json
import math
import os
import re
import runpy
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

P = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
S = P/"source"
O = P/"DEPLOY/D4"
IST = ZoneInfo("Asia/Kolkata")
D3_SHA = "96184ce2a4149e6e1482042fb6012608ce25efeb4f2515fccc65cfbff98ea74f"
D2_DAILY_SHA = "54e3340b36fb24e13d27419da9fe78bdf51d9c21905d093034a7613d1c8e5912"
PR7_SHA = "893e4e8cb3c4857cfab06ec1df08fd39e96357d87114bf664f85b6b856e78075"
PR7_ZIP = "QuantResearch_AI_PR7_Final_20261219_134238_677045.zip"
PR7_ROOT = "PR7/Block3/"
AS_OF = "2026-12-18"
ORIGINS = {"PROVIDER_OBSERVED": "Provider observed", "DERIVED_NSE_BRIDGE": "Experimental bridge"}
PUBLIC_FILES = {"index.html", "styles.css", "dashboard.js", "snapshot.json", ".nojekyll", "README.md"}

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def check(x, m):
    if not bool(x):
        raise AssertionError(m)
    print("PASS |", m, flush=True)

def encode(x):
    return json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False).encode()

def write(p, raw):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name+".tmp")
    q.write_bytes(raw)
    os.replace(q,p)

def preserve(p, raw):
    if p.exists():
        check(p.read_bytes()==raw, p.name+" unchanged")
    else:
        write(p,raw)

def safe_ticker(x):
    x=str(x)
    if not re.fullmatch(r"[A-Z0-9&_.-]{1,32}", x):
        raise ValueError("Unexpected ticker format")
    return x

def load_demo():
    import numpy as np
    import pandas as pd
    archive = P/"checkpoints"/PR7_ZIP
    check(sha(archive)==PR7_SHA, "Original PR7 reference checkpoint SHA256 verified")
    with zipfile.ZipFile(archive) as z:
        man=json.loads(z.read("sha256_manifest.json"))
        check(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(man)|{"sha256_manifest.json"}
              and z.testzip() is None and all(digest(z.read(n))==h for n,h in man.items()), "Archived research evidence verified")
        pr7=json.loads(z.read(PR7_ROOT+"PR7_final_summary.json"))
        scores=pd.read_parquet(io.BytesIO(z.read(PR7_ROOT+"PR7_reference_predictions.parquet")),
            columns=["trade_date","ticker","regime","accepted_score","current_price_origin","rank","reference_only","prospective","production_authorized"])
        weights=pd.read_parquet(io.BytesIO(z.read(PR7_ROOT+"PR7_reference_weights.parquet")),
            columns=["ticker","target_weight","current_price_origin","reference_only","production_authorized"])
    d=pr7["reference_inference"]
    check(pr7["audit_session"]==AS_OF and pr7["decision"]=="REFERENCE_PIPELINE_RESTORED_PROSPECTIVE_COVERAGE_PENDING"
          and pr7["V1_retained"] and pr7["V2_shadow_only"] and not pr7["production_bridge_authorized"]
          and not pr7["production_coverage_gate"] and pr7["prospective_forecasts_registered_this_block"]==0
          and pr7["paper_trades_simulated_this_block"]==0 and pr7["real_money_orders"]==0, "Reference-only authorization verified")
    check(d["status"]=="REFERENCE_INFERENCE_COMPLETE" and d["portfolio_status"]=="REFERENCE_OPTIMIZATION_CONVERGED"
          and d["valid_predictions"]==228 and d["portfolio_securities"]==46 and d["derived_input_predictions"]==61,
          "Verified reference outputs match original accepted counts")
    check(len(scores)==228 and scores.ticker.is_unique and scores.notna().all().all()
          and pd.to_datetime(scores.trade_date).dt.strftime("%Y-%m-%d").eq(AS_OF).all()
          and scores.reference_only.eq(True).all() and scores.prospective.eq(False).all()
          and scores.production_authorized.eq(False).all()
          and np.isfinite(scores.accepted_score).all() and sorted(scores["rank"].tolist())==list(range(1,229))
          and scores.sort_values("rank").accepted_score.is_monotonic_decreasing,
          "All 228 historical research scores verified")
    check(len(weights)==46 and weights.ticker.is_unique and weights.notna().all().all()
          and weights.reference_only.eq(True).all() and weights.production_authorized.eq(False).all()
          and set(weights.ticker).issubset(set(scores.ticker)) and np.isfinite(weights.target_weight).all()
          and weights.target_weight.ge(-1e-8).all() and weights.target_weight.le(.050001).all()
          and np.isclose(weights.target_weight.sum(),1,atol=1e-6,rtol=0),
          "All 46 historical target weights and constraints verified")
    check(set(scores.current_price_origin).issubset(ORIGINS) and set(weights.current_price_origin).issubset(ORIGINS)
          and int(scores.current_price_origin.eq("DERIVED_NSE_BRIDGE").sum())==61
          and np.isclose(weights.loc[weights.current_price_origin.eq("DERIVED_NSE_BRIDGE"),"target_weight"].sum(),
                         d["derived_input_target_weight"],atol=1e-8,rtol=0)
          and weights.set_index("ticker").current_price_origin.eq(scores.set_index("ticker").current_price_origin.reindex(weights.ticker)).all(),
          "Experimental-input lineage and weight exposure verified")
    regimes=scores.regime.unique()
    check(len(regimes)==1 and re.fullmatch(r"[A-Za-z_ -]{1,32}", str(regimes[0])) is not None, "Single historical regime verified")
    risk=float(d["forecast_annualized_volatility"])
    check(math.isfinite(risk) and risk>=0, "Estimated portfolio volatility verified")
    # Public shortlist only. The private feature panel, raw/adjusted prices,
    # covariance matrix, prices and INR target allocations are not exported.
    ranks=[{"rank":int(a.rank),"ticker":safe_ticker(a.ticker),"score":float(a.accepted_score),
            "origin":str(a.current_price_origin)} for a in scores.sort_values("rank").head(10).itertuples(index=False)]
    allocations=[{"ticker":safe_ticker(a.ticker),"weight":float(a.target_weight),"origin":str(a.current_price_origin)}
                 for a in weights.sort_values(["target_weight","ticker"],ascending=[False,True]).head(10).itertuples(index=False)]
    return {"label":"HISTORICAL_REFERENCE_ONLY","as_of":AS_OF,"regime":str(regimes[0]),
            "reference_stock_coverage":pr7["reference_stocks"],"provider_coverage":pr7["original_provider_stocks"],
            "valid_scores":228,"portfolio_securities":46,"derived_score_count":61,
            "derived_target_weight":float(d["derived_input_target_weight"]),"estimated_annualized_volatility":risk,
            "solver":str(d["solver"]),"top_rankings":ranks,"top_allocations":allocations,
            "source_checkpoint_sha256":PR7_SHA,"production_authorized":False,"prospective":False,"paper_fills":0}

def render_demo(d):
    esc=lambda x:html.escape(str(x),quote=True)
    r=d["top_rankings"];w=d["top_allocations"]
    rank_rows="".join(f'<tr><td>{a["rank"]}</td><td>{esc(a["ticker"])}</td><td>{a["score"]:.4f}</td><td class="demo-origin">{esc(ORIGINS[a["origin"]])}</td></tr>' for a in r)
    weight_rows="".join(f'<tr><td>{esc(a["ticker"])}</td><td><div class="demo-weight"><div class="demo-track"><span style="width:{min(100,max(0,a["weight"]*2000)):.4f}%"></span></div><b>{a["weight"]*100:.2f}%</b></div></td><td class="demo-origin">{esc(ORIGINS[a["origin"]])}</td></tr>' for a in w)
    regime=esc(d["regime"].replace("_"," ").title())
    total=sum(a["weight"] for a in w)*100
    return f"""
<section id="reference-demo">
  <div class="section-head"><div><h2>Historical research demonstration</h2><p>Frozen V1 reference output &middot; {esc(d['as_of'])}</p></div><span class="pill neutral">Reference only</span></div>
  <div class="notice demo-notice"><div><strong>Not a live signal or executed portfolio</strong><p>Actual archived research output. {d['derived_score_count']} scores used experimental bridge inputs; the production coverage gate was not satisfied. No paper or real-money orders were generated.</p></div></div>
  <div class="metrics demo-metrics">
    <article class="metric"><div>Usable reference scores</div><strong>{d['valid_scores']}</strong><small>{d['reference_stock_coverage']} reference quotes / 240 equities</small></article>
    <article class="metric"><div>Optimized portfolio</div><strong>{d['portfolio_securities']}</strong><small>Target securities &middot; long-only</small></article>
    <article class="metric"><div>Estimated annualized volatility</div><strong>{d['estimated_annualized_volatility']*100:.2f}%</strong><small>Forecast risk, not realized performance</small></article>
    <article class="metric"><div>Market regime</div><strong class="demo-regime">{regime}</strong><small>Frozen model classification</small></article>
  </div>
  <div class="overview-grid demo-tables">
    <article class="panel">
      <div class="panel-head"><h3>Top 10 research rankings</h3><span class="pill neutral">of {d['valid_scores']}</span></div>
      <div class="table-scroll"><table><thead><tr><th>Rank</th><th>Security</th><th>Score</th><th>Input origin</th></tr></thead><tbody>{rank_rows}</tbody></table></div>
      <p class="footnote">Model ranking scores, not predicted percentage returns. Reference-only, not investment advice.</p>
    </article>
    <article class="panel">
      <div class="panel-head"><h3>Top 10 optimized allocations</h3><span class="pill neutral">of {d['portfolio_securities']}</span></div>
      <div class="table-scroll"><table><thead><tr><th>Security</th><th>Target weight</th><th>Input origin</th></tr></thead><tbody>{weight_rows}</tbody></table></div>
      <p class="footnote">Shown targets total {total:.2f}% of the reference portfolio. Full target weights sum to 100%; experimental-input targets represented {d['derived_target_weight']*100:.2f}%. No positions were opened.</p>
    </article>
  </div>
</section>
"""

def augment(files, original, demo):
    files=dict(files)
    data=copy.deepcopy(original)
    data["historical_reference_demo"]=demo
    # Verify all original values unchanged and retain forecast/coverage gates.
    check(all(data[k]==v for k,v in original.items()), "Original live and historical metrics unchanged")
    doc=files["index.html"].decode()
    check(doc.count('<section id="performance">')==1 and 'id="reference-demo"' not in doc, "Dashboard insertion point verified")
    doc=doc.replace('<section id="performance">',render_demo(demo)+'\n  <section id="performance">',1)
    doc=doc.replace('<a href="#performance">Models</a>', '<a href="#reference-demo">Research demo</a><a href="#performance">Models</a>',1)
    embedded=json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    doc,n=re.subn(r'(<script id="initial-snapshot" type="application/json">).*?(</script>)',
                  lambda m:m.group(1)+embedded+m.group(2),doc,count=1,flags=re.S)
    check(n==1, "Embedded snapshot updated")
    files["index.html"]=doc.encode()
    files["snapshot.json"]=encode(data)
    files["styles.css"]+=b"""
/* D4 historical reference tables */
.demo-notice{margin-bottom:16px}.demo-metrics .demo-regime{font-size:24px;text-transform:none}
.demo-tables{grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:stretch}
.demo-tables .panel{min-width:0}.demo-tables .panel-head{margin-bottom:12px}
.demo-tables th,.demo-tables td{padding:9px 7px}.demo-tables table{min-width:0}
.demo-tables th:nth-child(2),.demo-tables td:nth-child(2){text-align:left}
.demo-origin{font-size:10px;color:#a6bad0;text-align:left!important;white-space:normal}
.demo-weight{display:flex;gap:6px;align-items:center;min-width:90px}
.demo-track{flex:1;background:#263548;height:7px;border-radius:3px;min-width:40px;overflow:hidden}
.demo-track span{display:block;background:#58c8b7;height:100%;border-radius:3px}
.demo-weight b{font-size:12px;color:#deebf7;min-width:44px;text-align:right}
@media(max-width:1050px){.demo-tables{grid-template-columns:1fr}.topbar nav{gap:10px}}
"""
    files["README.md"]+=b"\nHistorical example is a reference-only, verified PR7 research snapshot dated 2026-12-18. Its experimental input lineage is displayed; it is not a prospective forecast, trade, or investment recommendation.\n"
    check(set(files)==PUBLIC_FILES and all(b"/content/" not in x and b"/MyDrive/" not in x for x in files.values()),"Only approved public files exported")
    check(json.loads(re.search(r'<script id="initial-snapshot" type="application/json">(.*?)</script>',doc,re.S).group(1))==json.loads(files["snapshot.json"]), "HTML and JSON snapshots reconcile")
    return files,data

def run():
    start=time.time()
    print("="*70+"\nD4 | VERIFIED HISTORICAL RESEARCH DEMONSTRATION\n"+"="*70,flush=True)
    check(sha(S/"D3_publish.py")==D3_SHA,"Original publisher verified")
    check(sha(S/"D2_daily.py")==D2_DAILY_SHA,"Original daily runner verified")
    ns=runpy.run_path(str(S/"D3_publish.py"),run_name="d4_use_publisher_only")
    files,base,d2hash=ns["load_bundle"]()
    demo=load_demo()
    files,data=augment(files,base,demo)
    for name,b in files.items():write(O/"site"/name,b)
    source=S/"D4_reference_demo.py"
    preserve(source,Path(__file__).read_bytes())
    wrapper=("from pathlib import Path\nimport hashlib, runpy\n"
             "P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')\n"
             f"for name, expected in [('D2_daily.py',{D2_DAILY_SHA!r}), ('D4_reference_demo.py',{sha(source)!r})]:\n"
             "    p=P/name\n    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name+' checksum mismatch'\n"
             "    _=runpy.run_path(str(p),run_name='__main__')\n").encode()
    compile(wrapper,"D4_daily.py","exec")
    preserve(S/"D4_daily.py",wrapper)
    pack=O/"QuantResearch_AI_reference_demo.zip";tmp=pack.with_suffix(".tmp.zip")
    man={n:digest(b) for n,b in files.items()}
    same=False
    if pack.exists():
        with zipfile.ZipFile(pack) as z:
            same=(z.testzip() is None and json.loads(z.read("SHA256_manifest.json"))==man
                  and set(z.namelist())==set(man)|{"SHA256_manifest.json"}
                  and all(digest(z.read(n))==h for n,h in man.items()))
    if not same:
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for n,b in files.items():z.writestr(n,b)
            z.writestr("SHA256_manifest.json",encode(man))
        with zipfile.ZipFile(tmp) as z:
            check(z.testzip() is None and all(digest(z.read(n))==h for n,h in man.items()), "Demo release backup verified")
        os.replace(tmp,pack)
    else:
        print("PASS | Existing identical demo archive verified",flush=True)
    print("\nDEMONSTRATION PREVIEW",flush=True)
    print("Research date:",AS_OF,"| 228 valid rankings | 46 optimized targets | 10 shown in each table",flush=True)
    for a in demo["top_rankings"]:print(f'{a["rank"]:>2}  {a["ticker"]:<18} {a["score"]:.4f}  {ORIGINS[a["origin"]]}',flush=True)
    print("Reference only. No current live signals or simulated fills fabricated.",flush=True)
    path=O/"D4_latest_summary.json"
    old=json.loads(path.read_text()) if path.exists() else {}
    mode=input("Type PUBLISH to update the existing public dashboard, VERIFY to check the site, or Enter to stop: ").strip().upper()
    cid=None;pushed=False;ready=False;verification={}
    if mode=="PUBLISH":
        token=getpass.getpass("GitHub token (hidden; repository Contents write): ").strip()
        if token:
            git=ns["GitHub"](token)
            del token
            try:
                cid,main,pushed=git.push(files)
            finally:git.close()
            write(path,encode({"execution_status":"BRANCH_PUBLISHED","commit":cid,"bundle_sha256":sha(pack)}))
            ready,verification=ns["verify_public"](files,timeout=90)
    elif mode=="VERIFY":
        if old.get("bundle_sha256")==sha(pack):cid=old.get("commit")
        ready,verification=ns["verify_public"](files,timeout=60)
    report={"phase":"D4_REFERENCE_DEMO","execution_status":"COMPLETE" if ready else "LOCAL_READY_OR_PUBLICATION_PENDING",
        "website":ns["PUBLIC"]+"#reference-demo","site_verified":ready,"verification":verification,"commit":cid,
        "github_push_performed":pushed,"reference_date":AS_OF,"reference_rankings":228,"reference_portfolio_securities":46,
        "top_rankings_shown":10,"top_allocations_shown":10,"reference_only":True,"production_authorized":False,
        "live_forecast_gate_unchanged":True,"paper_ledger_unchanged":True,"models_retrained":False,"new_data_downloaded":False,
        "backup_path":str(pack),"bundle_sha256":sha(pack),"backup_verified":True,"source_D2_sha256":d2hash,
        "daily_runner":str(S/"D4_daily.py"),"daily_runner_sha256":sha(S/"D4_daily.py"),
        "unattended_backend_verified":False,"cost_inr":0,"execution_seconds":round(time.time()-start,2)}
    write(path,encode(report))
    write(O/"receipts"/f"D4_{datetime.now(IST):%Y%m%d_%H%M%S_%f}.json",encode(report))
    print(json.dumps(report,indent=2),flush=True)
    print("STATUS: D4 COMPLETE | PUBLIC REFERENCE DEMO VERIFIED" if ready else "STATUS: D4 LOCAL READY OR PUBLICATION PENDING",flush=True)
    if not ready and mode in {"PUBLISH","VERIFY"}:print("After GitHub Pages finishes, rerun and select VERIFY.",flush=True)

if __name__=="__main__":
    run()
