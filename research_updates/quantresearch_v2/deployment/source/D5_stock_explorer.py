"""D5 — verified, interactive stock-level decision support.
Public display only: no order routing, no personal allocation recommendation,
no fabricated current forecasts, and no modification of frozen research inputs.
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

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
S=P/"source"; O=P/"DEPLOY/D5"
IST=ZoneInfo("Asia/Kolkata")
D3_SHA="96184ce2a4149e6e1482042fb6012608ce25efeb4f2515fccc65cfbff98ea74f"
D4_SHA="4e8e1a16beea03d000952b12c79685453100fe9fe7b7497efb158cf0a1288b01"
D4_FIRST_BUNDLE="05ca362db3c6c6f314a1353888c3a0a828da9257a95d14991b0611bb5a55d011"
D2_DAILY_SHA="54e3340b36fb24e13d27419da9fe78bdf51d9c21905d093034a7613d1c8e5912"
PR7_SHA="893e4e8cb3c4857cfab06ec1df08fd39e96357d87114bf664f85b6b856e78075"
PR7_NAME="QuantResearch_AI_PR7_Final_20261219_134238_677045.zip"
PR7_ROOT="PR7/Block3/"
MODEL_SHA="e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd"
ENGINE_SHA="6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f"
FILES={"index.html","styles.css","dashboard.js","snapshot.json",".nojekyll","README.md"}
EPS=1e-6  # Numerically negligible target; 0.0001% of the model portfolio.

def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not bool(x):raise AssertionError(m)
    print("PASS |",m,flush=True)
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def enc(x):return json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False).encode()
def write(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp");tmp.write_bytes(b);os.replace(tmp,p)
def preserve(p,b):
    if p.exists():check(p.read_bytes()==b,p.name+" unchanged")
    else:write(p,b)
def finite(x):
    if x is None:return None
    n=float(x)
    if not math.isfinite(n):raise ValueError("Nonfinite model result")
    return n
def symbol(x):
    v=str(x)
    if not re.fullmatch(r"[A-Z0-9&_.-]{1,32}",v):raise ValueError("Unexpected symbol")
    return v
def archive(p,expected=None,manifest="sha256_manifest.json"):
    if expected is not None:check(sha(p)==expected,p.name+" SHA256 verified")
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read(manifest))
        check(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(m)|{manifest}
              and z.testzip() is None and all(digest(z.read(n))==h for n,h in m.items()),"Archive lineage and members verified")
        return {n:z.read(n) for n in m}

def classify_rows(universe,scores,weights,origins):
    """Join only model-derived rank/score, model targets and categorical lineage."""
    import numpy as np
    check(len(universe)==240 and len(set(universe))==240,"Frozen 240-equity universe")
    check(scores.ticker.is_unique and weights.ticker.is_unique and set(scores.ticker).issubset(universe)
          and set(weights.ticker).issubset(set(scores.ticker)),"Rank and target keys match the universe")
    check(np.isfinite(scores.accepted_score).all() and sorted(scores["rank"].tolist())==list(range(1,len(scores)+1))
          and scores.sort_values("rank").accepted_score.is_monotonic_decreasing,"Full finite ranking order verified")
    if len(weights):
        check(np.isfinite(weights.target_weight).all() and weights.target_weight.ge(-1e-8).all()
              and weights.target_weight.le(.050001).all() and np.isclose(weights.target_weight.sum(),1,atol=1e-6,rtol=0),
              "Long-only portfolio target constraints verified")
    score_map={symbol(a.ticker):(int(a.rank),finite(a.accepted_score)) for a in scores.itertuples(index=False)}
    target={symbol(a.ticker):finite(a.target_weight) for a in weights.itertuples(index=False)}
    rows=[]
    for t in sorted(universe):
        symbol(t)
        rank,score=score_map.get(t,(None,None))
        weight=target.get(t,0.0 if rank is not None and len(target) else None)
        if rank is None:status="UNAVAILABLE"
        elif weight is None:status="RANKED_NO_PORTFOLIO"
        elif t not in target:status="RANKED_NOT_SELECTED"
        elif weight>EPS:status="POSITIVE_TARGET"
        else:status="NEGLIGIBLE_TARGET"
        # Tiny negative values tolerated by original solver are not displayed as shorts.
        weight=max(0.,weight) if weight is not None else None
        rows.append({"ticker":t,"rank":rank,"score":score,"target_weight":weight,"classification":status,
                     "origin":origins.get(t),"in_optimizer_set":t in target})
    rows.sort(key=lambda a:(a["rank"] is None,a["rank"] or 0,a["ticker"]))
    return rows

def reference(demo):
    import pandas as pd
    ar=archive(P/"checkpoints"/PR7_NAME,PR7_SHA)
    j=json.loads(ar[PR7_ROOT+"PR7_final_summary.json"]);dx=j["reference_inference"]
    score=pd.read_parquet(io.BytesIO(ar[PR7_ROOT+"PR7_reference_predictions.parquet"]),
        columns=["trade_date","ticker","rank","accepted_score","regime","reference_only","prospective","production_authorized","current_price_origin"])
    weights=pd.read_parquet(io.BytesIO(ar[PR7_ROOT+"PR7_reference_weights.parquet"]),
        columns=["ticker","target_weight","reference_only","production_authorized","current_price_origin"])
    line=pd.read_csv(io.BytesIO(ar[PR7_ROOT+"PR7_reference_price_lineage.csv"]))
    check(len(line)==240 and line.ticker.is_unique and int(line.current.sum())==233
          and int(line.has_valid_score.sum())==228 and set(line.loc[line.has_valid_score,"ticker"])==set(score.ticker),
          "Complete historical universe including unavailable securities verified")
    check(len(score)==228 and len(weights)==46 and demo["as_of"]==j["audit_session"]=="2026-12-18"
          and score.reference_only.eq(True).all() and score.prospective.eq(False).all()
          and score.production_authorized.eq(False).all() and weights.reference_only.eq(True).all()
          and weights.production_authorized.eq(False).all(),"All reference scores and targets remain research-only")
    origin={str(a.ticker):str(a.current_price_origin) for a in line.itertuples(index=False)}
    check(set(origin.values()).issubset({"PROVIDER_OBSERVED","DERIVED_NSE_BRIDGE","MISSING"}),"Observed/experimental/missing lineage classes verified")
    check(all(origin[a.ticker]==a.current_price_origin for a in score.itertuples(index=False))
          and all(origin[a.ticker]==a.current_price_origin for a in weights.itertuples(index=False)), "Lineages reconcile with ranked and optimized outputs")
    rows=classify_rows(set(line.ticker),score,weights,origin)
    return {"available":True,"kind":"HISTORICAL_REFERENCE_ONLY","as_of":demo["as_of"],"regime":demo["regime"],
        "estimated_portfolio_volatility":finite(dx["forecast_annualized_volatility"]),"quote_coverage":233,
        "provider_coverage":172,"valid_rankings":228,"optimizer_candidates":46,"production_authorized":False,
        "rebalance_due":None,"rows":rows,"source_sha256":PR7_SHA}

def current(base,universe):
    import pandas as pd
    d={"kind":"CURRENT_PROSPECTIVE","available":False,"as_of":base["data_as_of"],"regime":None,
       "estimated_portfolio_volatility":None,"quote_coverage":base["coverage"]["provider"],
       "provider_coverage":base["coverage"]["provider"],"valid_rankings":0,"optimizer_candidates":0,
       "production_authorized":False,"rebalance_due":None,"rows":[
           {"ticker":t,"rank":None,"score":None,"target_weight":None,"classification":"UNAVAILABLE",
            "origin":None,"in_optimizer_set":False} for t in sorted(universe)]}
    latest=base["latest_forecasts"]
    if not base["coverage"]["production_authorized"]:
        check(not latest["rows"],"No current individual scores or allocations published while gate is blocked")
        return d
    session=base["data_as_of"]
    check(latest["status"]=="VERIFIED_PROSPECTIVE_FORECASTS" and latest["signal_date"]==session==base["latest_completed_benchmark_session"]
          and base["coverage"]["provider"]>=228,"Latest D2 current signal verified")
    folder=P/"PR6/prospective_forecasts"/session
    m=read(folder/"manifest.json")
    ar=archive(P/"checkpoints"/f"QuantResearch_AI_PR6_{session}.zip",manifest="PR6_SHA256.json")
    proto=P/"PR6/prospective_protocol.json"
    registered=datetime.fromisoformat(m["registered_at"]).astimezone(IST)
    check(m["prospective"] and not m["real_money"] and m["signal_session"]==session and session>"2026-12-19"
          and registered.date().isoformat()==session and registered.hour>=18 and m["current_stocks"]>=228
          and m["model_sha256"]==MODEL_SHA and m["engine_sha256"]==ENGINE_SHA and m["protocol_sha256"]==sha(proto),
          "Exact prospective V1 registration, same-session timing and frozen dependencies verified")
    check(set(m["files"])=={"v1_forecasts.parquet","v1_target_weights.parquet"} and
          all(sha(folder/n)==h for n,h in m["files"].items()),"Prospective payload hashes verified")
    for p in [folder/"manifest.json",proto,*(folder/n for n in m["files"])]:
        check(digest(ar[str(p.relative_to(P))])==sha(p),"Archived current payload matches "+p.name)
    score=pd.read_parquet(folder/"v1_forecasts.parquet",columns=["ticker","trade_date","rank","accepted_score"])
    weights=pd.read_parquet(folder/"v1_target_weights.parquet",columns=["ticker","target_weight"])
    check(len(score)==m["valid_predictions"] and len(score)>=50 and len(weights)==m["portfolio_securities"]
          and pd.to_datetime(score.trade_date).dt.strftime("%Y-%m-%d").eq(session).all(),"Current forecast and target coverage verified")
    rows=classify_rows(universe,score,weights,{t:"PROVIDER_OBSERVED" for t in score.ticker})
    for a,b in zip(latest["rows"],rows):
        check(a["ticker"]==b["ticker"] and a["rank"]==b["rank"] and a["score"]==b["score"],"D2 published shortlist matches full current ranking")
    d.update(available=True,production_authorized=True,regime=str(m["regime"]),
             estimated_portfolio_volatility=finite(m["estimated_annual_volatility"]),
             valid_rankings=len(score),optimizer_candidates=len(weights),rebalance_due=bool(m["rebalance_due"]),
             rows=rows,source_sha256=sha(folder/"manifest.json"))
    return d

EXPLORER_HTML=r"""
<section id="stock-explorer">
  <div class="section-head"><div><h2>Stock research explorer</h2><p>Inspect the frozen model's rank, portfolio selection, forecast horizon and estimated portfolio risk.</p></div><span class="pill neutral">Research only</span></div>
  <article class="panel explorer-panel">
    <div class="explorer-controls">
      <div class="segmented" role="group" aria-label="Research data mode">
        <button type="button" id="ex-reference" aria-pressed="true">Historical reference</button>
        <button type="button" id="ex-current" aria-pressed="false">Current verified</button>
      </div>
      <span id="ex-asof" class="pill neutral">—</span>
    </div>
    <div class="notice" id="ex-notice" role="status"><div><strong id="ex-notice-title">Historical reference only</strong><p id="ex-notice-text">Select a stock to inspect the research output.</p></div></div>
    <form id="ex-form" class="explorer-search"><label for="ex-search">Search ticker</label><div><input id="ex-search" list="ex-tickers" type="search" placeholder="Enter ticker, e.g. RADICO" autocomplete="off"><datalist id="ex-tickers"></datalist><button type="submit">View research</button></div><small id="ex-search-status" aria-live="polite"></small></form>
    <div class="explorer-detail" aria-live="polite">
      <div class="panel-head"><h3 id="ex-ticker">—</h3><span class="pill neutral" id="ex-class">—</span></div><p id="ex-reason">—</p>
      <div class="explorer-detail-grid">
        <div><span>Research score</span><strong id="ex-score">—</strong><small>Ranking value, not a probability or predicted return</small></div>
        <div><span>Model rank</span><strong id="ex-rank">—</strong><small>Among securities with valid scores</small></div>
        <div><span>Portfolio target weight</span><strong id="ex-weight">—</strong><small>Not a personal capital recommendation</small></div>
        <div><span>Forecast horizon</span><strong id="ex-horizon">20 trading sessions</strong><small>Approximately four trading weeks; not a mandatory holding period</small></div>
        <div><span>Market regime</span><strong id="ex-regime">—</strong><small>Frozen model regime</small></div>
        <div><span>Portfolio estimated volatility</span><strong id="ex-risk">—</strong><small>Portfolio-wide forecast risk, not individual-stock risk</small></div>
      </div>
      <div class="line-detail"><span>Price-input lineage</span><b id="ex-origin">—</b></div>
      <div class="line-detail"><span>Review cadence</span><b id="ex-review">Every 20 completed market sessions</b></div>
      <p class="footnote" id="ex-disclosure">Research classifications describe optimizer outputs, not buy/sell recommendations. No individual feature-level explanation or return magnitude has been independently validated.</p>
    </div>
    <div class="panel-head explorer-table-head"><h3>Equity screener</h3><div class="explorer-table-controls"><label for="ex-filter">Filter</label><select id="ex-filter"><option value="ALL">All equities</option><option value="POSITIVE_TARGET">Positive model target</option><option value="RANKED_NOT_SELECTED">Ranked, not selected</option><option value="NEGLIGIBLE_TARGET">Negligible target</option><option value="UNAVAILABLE">Unavailable</option></select></div></div>
    <div class="table-scroll"><table><thead><tr><th>Security</th><th>Rank</th><th>Score</th><th>Model target</th><th>Research classification</th></tr></thead><tbody id="ex-table"></tbody></table></div>
    <div class="explorer-pagination"><span id="ex-page-label" aria-live="polite">—</span><button id="ex-prev" type="button">Previous</button><button id="ex-next" type="button">Next</button></div>
  </article>
</section>
"""

EXPLORER_CSS=r"""
/* D5 stock explorer */
.explorer-panel{min-width:0}.explorer-controls,.explorer-pagination,.explorer-table-controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between}.explorer-controls{margin-bottom:14px}.explorer-search{margin:0 0 15px;display:grid;gap:6px}.explorer-search label,.explorer-table-controls label{font-size:12px;color:#b7c8db;font-weight:600}.explorer-search>div{display:flex;gap:8px}.explorer-search input,.explorer-table-controls select{background:#0e1825;border:1px solid #34475c;border-radius:6px;color:#edf3fa;padding:10px 12px;min-width:0;font:inherit}.explorer-search input{flex:1}.explorer-search button,.explorer-pagination button{background:#244b48;border:1px solid #39756a;color:#d1f2e9;border-radius:6px;padding:9px 13px;cursor:pointer;font-weight:600}.explorer-pagination button:disabled{opacity:.4;cursor:default}.explorer-search input:focus,.explorer-table-controls select:focus{outline:2px solid #76d9cb;outline-offset:2px}.explorer-detail{border:1px solid #34465a;border-radius:8px;background:#101a27;padding:16px}.explorer-detail .panel-head{margin-bottom:6px}.explorer-detail h3{font-size:21px}.explorer-detail-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;margin:14px 0;background:#29384a;border:1px solid #29384a;border-radius:7px;overflow:hidden}.explorer-detail-grid>div{padding:11px;display:flex;flex-direction:column;gap:4px;min-width:0;background:#162231}.explorer-detail-grid span{font-size:12px;color:#adc0d3}.explorer-detail-grid strong{font-size:20px;line-height:1.35;font-weight:650;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}.explorer-detail-grid small{font-size:10px;color:#98aabe}.explorer-table-head{margin-top:21px;margin-bottom:10px}.explorer-panel table{min-width:545px}.ex-stock-btn{border:0;background:transparent;color:#87d8cc;font:inherit;text-decoration:underline;cursor:pointer;padding:3px 0}.explorer-pagination{margin-top:12px;justify-content:flex-end}.explorer-pagination span{margin-right:auto;color:#9eb0c4;font-size:12px}.ex-unavailable{color:#8697aa}.ex-positive{color:#83daca}.ex-class-text{font-size:11px}.explorer-table-controls select{padding:5px 8px;font-size:12px}
@media(max-width:1050px){.topbar nav{gap:8px}.topbar nav a{font-size:11px}}
@media(max-width:700px){.explorer-detail-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.explorer-detail-grid strong{font-size:16px}.topbar nav{overflow-x:auto}.explorer-search button{font-size:12px}.explorer-controls>.segmented{flex:1}.explorer-detail .line-detail{align-items:flex-start}.explorer-detail .line-detail b{text-align:right}.explorer-table-head{align-items:flex-start}}
"""

EXPLORER_JS=r"""
// Verified stock-level research explorer. UI-only; no model inference or order requests.
(function(){
  const el=id=>document.getElementById(id);
  const put=(id,x)=>{el(id).textContent=x==null?'—':String(x)};
  const fmt=(x,n=4)=>Number.isFinite(x)?x.toFixed(n):'—';
  const percent=(x)=>Number.isFinite(x)?(100*x).toFixed(2)+'%':'—';
  const stateLabels={POSITIVE_TARGET:'Positive model target',NEGLIGIBLE_TARGET:'Negligible model target',RANKED_NOT_SELECTED:'Ranked, not selected',RANKED_NO_PORTFOLIO:'Ranked; no target available',UNAVAILABLE:'Unavailable'};
  const origins={PROVIDER_OBSERVED:'Provider observed',DERIVED_NSE_BRIDGE:'Experimental bridge',MISSING:'Missing reference quote'};
  let dataset=null, mode='reference', selected=null, page=0;
  const PAGE=15;
  function panel(){return dataset[mode]}
  function choose(t){selected=t;el('ex-search').value=t;put('ex-search-status','');renderDetail()}
  function renderDetail(){
    const p=panel(),r=p.rows.find(a=>a.ticker===selected);
    if(!r)return;
    put('ex-ticker',r.ticker);
    put('ex-class',stateLabels[r.classification]||'Unavailable');
    el('ex-class').classList.toggle('good',r.classification==='POSITIVE_TARGET'&&mode==='current'&&p.available);
    put('ex-score',fmt(r.score));put('ex-rank',r.rank==null?'—':r.rank+' / '+p.valid_rankings);
    put('ex-weight',percent(r.target_weight));put('ex-regime',p.regime?p.regime.replaceAll('_',' '):'—');
    put('ex-risk',percent(p.estimated_portfolio_volatility));put('ex-origin',origins[r.origin]||'Unavailable');
    const reasons={
      POSITIVE_TARGET:'The archived or registered optimizer assigned a positive target weight to this ticker.',
      NEGLIGIBLE_TARGET:'The ticker entered the optimization set, but its target weight is numerically negligible.',
      RANKED_NOT_SELECTED:'A valid model score exists, but the ticker was outside the optimized target set.',
      RANKED_NO_PORTFOLIO:'A model ranking exists but no portfolio target is available.',
      UNAVAILABLE:'No verified model score or portfolio target is available for this ticker in this mode.'
    };
    put('ex-reason',reasons[r.classification]||reasons.UNAVAILABLE);
    put('ex-review',mode==='reference'?'Historical example only; no current holding period':p.available?(p.rebalance_due?'Registered rebalance target; next-session paper execution only':'Review at the next scheduled 20-session rebalance'):'Not scheduled; current signal unavailable');
  }
  function renderTable(){
    const p=panel(),q=el('ex-filter').value;
    const subset=p.rows.filter(r=>q==='ALL'||r.classification===q);
    const maxPage=Math.max(0,Math.ceil(subset.length/PAGE)-1);page=Math.max(0,Math.min(page,maxPage));
    const table=el('ex-table');table.replaceChildren();
    for(const r of subset.slice(page*PAGE,(page+1)*PAGE)){
      const tr=document.createElement('tr'),first=document.createElement('td'),b=document.createElement('button');
      b.className='ex-stock-btn';b.type='button';b.textContent=r.ticker;
      b.addEventListener('click',()=>{choose(r.ticker);el('ex-ticker').scrollIntoView({behavior:'smooth',block:'center'})});
      first.append(b);tr.append(first);
      for(const [i,x] of [r.rank==null?'—':r.rank,fmt(r.score),percent(r.target_weight),stateLabels[r.classification]||'Unavailable'].entries()){
        const td=document.createElement('td');td.textContent=x;
        if(i===3)td.className='ex-class-text '+(r.classification==='UNAVAILABLE'?'ex-unavailable':r.classification==='POSITIVE_TARGET'?'ex-positive':'');
        tr.append(td);
      }
      table.append(tr);
    }
    if(!subset.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=5;td.textContent='No stocks match this filter.';tr.append(td);table.append(tr)}
    put('ex-page-label',subset.length?((page*PAGE+1)+'–'+Math.min((page+1)*PAGE,subset.length)+' of '+subset.length+' equities'):'0 equities');
    el('ex-prev').disabled=page===0;el('ex-next').disabled=page>=maxPage;
  }
  function renderMode(){
    const p=panel();
    el('ex-reference').setAttribute('aria-pressed',mode==='reference'?'true':'false');
    el('ex-current').setAttribute('aria-pressed',mode==='current'?'true':'false');
    put('ex-asof','As of '+p.as_of);
    if(mode==='reference'){
      put('ex-notice-title','Historical reference — not a current investment signal');
      put('ex-notice-text','Verified archived rankings and target weights. Experimental bridge inputs are not production-authorized. No trades were generated.');
    }else if(!p.available){
      put('ex-notice-title','Current model output unavailable');
      put('ex-notice-text',p.provider_coverage+' of 240 provider observations at the last audit; 228 required. No eligible current forecast verified. Historic ranks are not substituted.');
    }else{
      put('ex-notice-title','Verified registered research signal');
      put('ex-notice-text','Portfolio targets are research outputs, not instructions to invest. Independent profitability is unproven; simulated monitoring only.');
    }
    const choices=el('ex-tickers');choices.replaceChildren();
    for(const r of p.rows.slice().sort((a,b)=>a.ticker.localeCompare(b.ticker))){
      const o=document.createElement('option');o.value=r.ticker;choices.append(o);
    }
    if(!p.rows.some(r=>r.ticker===selected))selected=(p.rows.find(r=>r.rank===1)||p.rows[0]).ticker;
    el('ex-search').value=selected;renderDetail();renderTable();
  }
  function setMode(m){mode=m;page=0;el('ex-filter').value='ALL';put('ex-search-status','');renderMode()}
  el('ex-reference').addEventListener('click',()=>setMode('reference'));
  el('ex-current').addEventListener('click',()=>setMode('current'));
  el('ex-filter').addEventListener('change',()=>{page=0;renderTable()});
  el('ex-prev').addEventListener('click',()=>{page--;renderTable()});
  el('ex-next').addEventListener('click',()=>{page++;renderTable()});
  el('ex-form').addEventListener('submit',e=>{
    e.preventDefault();const q=el('ex-search').value.trim().toUpperCase();
    if(!q){put('ex-search-status','Enter a ticker.');return}
    const rows=panel().rows;
    const exact=rows.find(r=>r.ticker===q||r.ticker===q+'.NS');
    if(exact){choose(exact.ticker);return}
    const matches=rows.filter(r=>r.ticker.startsWith(q));
    if(matches.length===1){choose(matches[0].ticker);return}
    put('ex-search-status',matches.length?'Multiple matches: select a full ticker from the list.':'Ticker not in the frozen 240-equity universe.');
  });
  // Existing dashboard updates data from snapshot.json; refresh this explorer too.
  window.renderResearchExplorer=function(snapshot){
    const d=snapshot&&snapshot.decision_support;
    if(!d||!d.reference||!d.current||!Array.isArray(d.reference.rows)||!Array.isArray(d.current.rows)
       ||d.reference.rows.length!==240||d.current.rows.length!==240)return;
    dataset=d;renderMode();
  };
  window.renderResearchExplorer(data);
})();
"""

def augment(files,data,ref,cur):
    files=dict(files);out=copy.deepcopy(data)
    out["decision_support"]={"horizon_sessions":20,"classification_policy":"RESEARCH_PORTFOLIO_MEMBERSHIP_ONLY",
                             "negligible_target_threshold":EPS,"reference":ref,"current":cur}
    check(all(out[k]==v for k,v in data.items()),"All existing dashboard evidence preserved")
    doc=files["index.html"].decode()
    check(doc.count('<section id="reference-demo">')==1 and 'id="stock-explorer"' not in doc,"Stock explorer insertion point verified")
    doc=doc.replace('<section id="reference-demo">',EXPLORER_HTML+'\n<section id="reference-demo">',1)
    doc=doc.replace('<a href="#reference-demo">Research demo</a>','<a href="#stock-explorer">Stock explorer</a><a href="#reference-demo">Research demo</a>',1)
    embedded=json.dumps(out,ensure_ascii=False,allow_nan=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    doc,n=re.subn(r'(<script id="initial-snapshot" type="application/json">).*?(</script>)',
                  lambda m:m.group(1)+embedded+m.group(2),doc,count=1,flags=re.S)
    check(n==1,"Embedded full research data updated")
    files["index.html"]=doc.encode();files["snapshot.json"]=enc(out)
    js=files["dashboard.js"].decode()
    needle="  renderPerformance()\n}"
    check(js.count(needle)==1,"Existing dashboard refresh integration located")
    js=js.replace(needle,"  renderPerformance()\n  if(typeof window.renderResearchExplorer==='function')window.renderResearchExplorer(data);\n}",1)
    files["dashboard.js"]=(js+"\n"+EXPLORER_JS).encode()
    files["styles.css"]+=EXPLORER_CSS.encode()
    files["README.md"]+=b"\nStock explorer: verified model-derived ranks and target weights only, separately labeled historical reference/current. A 20-session horizon describes the research target, not a guaranteed return or recommended holding period. No on-demand inference or investment advice.\n"
    check(set(files)==FILES and all(b"/content/" not in x and b"/MyDrive/" not in x for x in files.values())
          and sum(map(len,files.values()))<850_000,"Compact public model-output files only")
    check(json.loads(re.search(r'<script id="initial-snapshot" type="application/json">(.*?)</script>',doc,re.S).group(1))==json.loads(files["snapshot.json"]),"Full public snapshot and embedded data match")
    return files,out

def package(files):
    p=O/"QuantResearch_AI_stock_explorer.zip";tmp=p.with_suffix(".tmp.zip")
    man={n:digest(b) for n,b in files.items()}
    if p.exists():
        with zipfile.ZipFile(p) as z:
            if z.testzip() is None and json.loads(z.read("SHA256_manifest.json"))==man and all(digest(z.read(n))==h for n,h in man.items()):
                print("PASS | Existing identical D5 package verified",flush=True);return p
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
        z.writestr("SHA256_manifest.json",enc(man))
    check(archive(tmp,manifest="SHA256_manifest.json")==files,"D5 deployment backup verified")
    os.replace(tmp,p);return p

def run():
    t=time.time()
    print("="*70+"\nD5 | VERIFIED STOCK RESEARCH EXPLORER\n"+"="*70,flush=True)
    check(sha(S/"D3_publish.py")==D3_SHA and sha(S/"D4_reference_demo.py")==D4_SHA and sha(S/"D2_daily.py")==D2_DAILY_SHA,"Prior deployment sources unchanged")
    if not (O/"D5_latest_summary.json").exists():
        r=read(P/"DEPLOY/D4/D4_latest_summary.json")
        check(r["site_verified"] and r["bundle_sha256"]==D4_FIRST_BUNDLE
              and sha(P/"DEPLOY/D4/QuantResearch_AI_reference_demo.zip")==D4_FIRST_BUNDLE,"Published D4 snapshot verified")
    pub=runpy.run_path(str(S/"D3_publish.py"),run_name="d5_publisher_only")
    d4=runpy.run_path(str(S/"D4_reference_demo.py"),run_name="d5_reference_only")
    files,base,d2hash=pub["load_bundle"]()
    demo=d4["load_demo"]()
    files,base=d4["augment"](files,base,demo)
    ref=reference(demo)
    universe=set(x["ticker"] for x in ref["rows"])
    cur=current(base,universe)
    files,data=augment(files,base,ref,cur)
    # Re-screen all public output; snapshot contains full derived ranks and model
    # target weights only. No raw/adjusted prices, features or model binaries.
    for n,b in files.items():
        check(not re.search(rb"(?i)(github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)",b),"Credential-pattern screen: "+n)
        write(O/"site"/n,b)
    pack=package(files)
    source=S/"D5_stock_explorer.py"
    preserve(source,Path(__file__).read_bytes())
    wrapper=("from pathlib import Path\nimport hashlib, runpy\n"
             "P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')\n"
             f"for name, expected in [('D2_daily.py',{D2_DAILY_SHA!r}),('D5_stock_explorer.py',{sha(source)!r})]:\n"
             "    p=P/name\n    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name+' checksum mismatch'\n"
             "    _=runpy.run_path(str(p),run_name='__main__')\n").encode()
    compile(wrapper,"D5_daily.py","exec");preserve(S/"D5_daily.py",wrapper)
    from collections import Counter
    ref_counts=dict(Counter(a["classification"] for a in ref["rows"]))
    print("\nEXPLORER PREVIEW",flush=True)
    print("Historical reference:",ref["as_of"],"| 240 searchable securities | 228 scores | 46 optimizer candidates",flush=True)
    print("Classifications:",json.dumps(ref_counts),flush=True)
    print("Current signal available:",cur["available"],"| horizon: 20 trading sessions",flush=True)
    print("Target:",pub["PUBLIC"]+"#stock-explorer",flush=True)
    print("Only model-derived research ranking/target results and categorical data lineage are public.",flush=True)
    mode=input("Type PUBLISH to update the website, VERIFY to check it, or Enter to stop: ").strip().upper()
    summary_file=O/"D5_latest_summary.json"
    previous=read(summary_file) if summary_file.exists() else {}
    cid=None;pushed=False;ready=False;verification={}
    if mode=="PUBLISH":
        token=getpass.getpass("GitHub token (hidden; repository Contents write): ").strip()
        if token:
            git=pub["GitHub"](token);del token
            try:cid,main,pushed=git.push(files)
            finally:git.close()
            write(summary_file,enc({"execution_status":"BRANCH_PUBLISHED","commit":cid,"bundle_sha256":sha(pack)}))
            ready,verification=pub["verify_public"](files,timeout=90)
    elif mode=="VERIFY":
        if previous.get("bundle_sha256")==sha(pack):cid=previous.get("commit")
        ready,verification=pub["verify_public"](files,timeout=60)
    report={"phase":"D5_STOCK_EXPLORER","execution_status":"COMPLETE" if ready else "LOCAL_READY_OR_PUBLICATION_PENDING",
        "site_verified":ready,"website":pub["PUBLIC"]+"#stock-explorer","commit":cid,"github_push_performed":pushed,
        "verification":verification,"searchable_securities":240,"reference_valid_scores":228,
        "reference_optimizer_candidates":46,"reference_classifications":ref_counts,"reference_only":True,
        "current_signal_available":cur["available"],"current_valid_scores":cur["valid_rankings"],
        "research_horizon_sessions":20,"personalized_investment_advice":False,"real_money_orders":0,
        "live_gate_unchanged":True,"paper_ledger_unchanged":True,"models_retrained":False,"new_data_downloaded":False,
        "unattended_backend_verified":False,"manual_daily_runner":str(S/"D5_daily.py"),"daily_runner_sha256":sha(S/"D5_daily.py"),
        "backup_path":str(pack),"bundle_sha256":sha(pack),"backup_verified":True,"cost_inr":0,
        "source_D2_sha256":d2hash,"execution_seconds":round(time.time()-t,2)}
    write(summary_file,enc(report))
    write(O/"receipts"/f"D5_{datetime.now(IST):%Y%m%d_%H%M%S_%f}.json",enc(report))
    print(json.dumps(report,indent=2),flush=True)
    print("STATUS: D5 COMPLETE | INTERACTIVE RESEARCH SITE VERIFIED" if ready else "STATUS: D5 LOCAL READY OR PUBLICATION PENDING",flush=True)

if __name__=="__main__":run()
