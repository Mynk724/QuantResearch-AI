"""D1 — zero-cost QuantResearch AI dashboard builder.
Reads the verified public-source release only. No prices, models or data are
downloaded, trained, disclosed or changed. The output can be served statically.
Deployment and the prospective publisher are separate steps.
"""
import hashlib
import json
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

P=Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
S=P/"source"
O=P/"DEPLOY/D1"
SOURCE=S/"D1_dashboard.py"
RELEASE=P/"PR9/Block1/QuantResearch_AI_V2_source_release.zip"
EXPECTED="01e99cc854412af8ea388c97b52d1f50015f10987100dacb1a969813e21fd592"
FINAL=P/"PR9/Block2/PR9_final_checkpoint_receipt.json"
FINAL_SHA="facc322684935307b6bba231cc1920d9febdcaa27a4e894e6ec32834e628f58d"
ROOT="research_updates/quantresearch_v2/"
IST=ZoneInfo("Asia/Kolkata")
REPO="https://github.com/Mynk724/QuantResearch-AI"
RELEASE_URL=REPO+"/tree/b5ffa9b33e499e3baae49033b07765274750bd02/research_updates/quantresearch_v2"

def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not bool(x):raise AssertionError(m)
    print("PASS |",m,flush=True)
def write(p,data):
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_bytes(data);os.replace(tmp,p)
def read(p):return json.loads(p.read_text(encoding="utf-8"))

def snapshot(e):
    rows=[]
    for period in ("validation","recent_evaluation"):
        v=e["historical_predictive_results"][period]
        for model in ("v1","v2"):
            p=v[model];m=next(x for x in e["historical_25bps_economic_results"] if x["period"]==period and x["strategy"]==model+"_risk")
            rows.append({"period":period,"model":model.upper(),"rank_ic":p["mean_ic"],"icir":p["icir"],
                         "positive_frequency":p["positive_frequency"],"annual_return":m["annual_return"],
                         "sharpe":m["sharpe"],"sortino":m["sortino"],"drawdown":m["maximum_drawdown"],
                         "information_ratio":m["information_ratio"],"alpha_q":m["local_primary_alpha_by_q"],
                         "turnover":m["annualized_turnover"]})
    paper=e["paper_economic"];pred=e["prospective_predictive"]
    return {"schema_version":1,"source":"verified_PR9_release","data_as_of":e["status_as_of"],
            "published_at":datetime.now(IST).isoformat(),"repo_url":REPO,"release_url":RELEASE_URL,
            "model":{"incumbent":"V1","challenger":"V2","horizon_sessions":e["prediction_horizon_sessions"],"role":"V2_SHADOW_ONLY"},
            "coverage":{"universe":e["comparison_universe"],"provider":e["raw_provider_coverage"],"minimum":228,
                        "reference":e["experimental_reference_coverage"],"reference_predictions":e["reference_predictions"],
                        "production_authorized":False,"audit_predictions":e["exact_masked_predictions"],"audit_error":e["maximum_masked_prediction_error"]},
            "financial_intelligence":{"announcements":176460,"unique_finbert_texts":95238,"nlp_features":15,"delivery_features":16,"backtests":60},
            "historical":{"label":"Retrospective, previously examined samples; risk-optimized, 25 bps transaction costs","rows":rows},
            "prospective":{"status":pred["status"],"required_sessions":pred["required_sessions"],"required_valid_dates":pred["required_valid_dates"],
                           "sessions_observed":pred["window_sessions_observed"],"v1_dates":pred["registered_v1_dates"],
                           "shadow_dates":pred["registered_shadow_dates"],"matured_dates":pred["matured_outcome_receipts"]},
            "paper":{"status":paper["status"],"verified_sessions":paper["verified_paper_sessions"],"required_sessions":paper["required_sessions"],
                     "fills":paper["simulated_fills"],"nav_inr":None,"net_annual_return":paper["net_annual_return"],
                     "sharpe":paper["sharpe_zero_risk_free"],"sortino":paper["sortino_zero_target"],"max_drawdown":paper["maximum_drawdown"],
                     "benchmark_verified":False,"economic_acceptance_authorized":False},
            "latest_forecasts":{"status":"NO_PROSPECTIVE_FORECASTS","signal_date":None,"rows":[]},
            "limits":{"profitability_verified":False,"total_return_benchmark_verified":False,"survivorship_bias_resolved":False,
                      "corporate_actions_verified":False,"historical_membership_verified":False,"real_money_authorized":False,
                      "automated_backend_verified":False},
            "targets":{"rank_ic":0.10,"icir":0.75,"positive_frequency":0.75,"sharpe":2.0,"sortino":3.0,"max_drawdown":0.15,"information_ratio":1.0,"alpha_q":0.05}}

HTML=r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>QuantResearch AI | Research dashboard</title>
<meta name="description" content="Indian equities quantitative research, frozen models, verified market coverage and prospective paper monitoring.">
<link rel="stylesheet" href="styles.css">
</head>
<body>
<header class="topbar">
  <a class="brand" href="#overview" aria-label="QuantResearch AI home"><span class="logo" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span>QuantResearch<span class="accent"> AI</span><small>Equity research</small></span></a>
  <nav aria-label="Dashboard navigation">
    <a href="#overview">Overview</a><a href="#performance">Models</a><a href="#monitoring">Monitoring</a><a href="#integrity">Data integrity</a>
  </nav>
  <a class="source-link" href="https://github.com/Mynk724/QuantResearch-AI" target="_blank" rel="noopener">Source code ↗</a>
</header>
<main id="overview">
  <section class="page-head">
    <div><div class="eyebrow">INDIAN EQUITIES / 20-SESSION HORIZON</div><h1>Market research dashboard</h1><p>Frozen multifactor intelligence, portfolio diagnostics and prospective monitoring.</p></div>
    <div class="status-block"><span class="status-pill" id="overall-status">Checking evidence</span><small id="observed-as-of">—</small><small id="snapshot-status">Verified release snapshot</small></div>
  </section>
  <div class="notice" id="coverage-notice" role="status"><span class="notice-icon" aria-hidden="true">!</span><div><strong>Market coverage verification</strong><p>Loading verified evidence.</p></div></div>
  <section class="metrics" aria-label="Key research measures">
    <article class="metric"><div>Comparison universe</div><strong id="universe">—</strong><small>Equity securities</small></article>
    <article class="metric"><div>Observed provider coverage</div><strong id="provider">—</strong><small id="provider-sub">Production minimum</small></article>
    <article class="metric"><div>Forecast horizon</div><strong id="horizon">—</strong><small>Market sessions</small></article>
    <article class="metric"><div>Prospective observations</div><strong id="forecast-count">—</strong><small id="forecast-sub">Registered forecast dates</small></article>
  </section>
  <section class="overview-grid">
    <article class="panel"><div class="panel-head"><h2>Market data coverage</h2><span class="pill neutral">Observed vs reference</span></div>
      <div class="coverage-item"><div><span>Provider observations</span><b id="observed-value">—</b></div><div class="track"><div id="provider-bar" class="fill amber"></div><i id="gate-marker-1" class="marker"></i></div><small>Direct provider data used for production eligibility</small></div>
      <div class="coverage-item"><div><span>Experimental reference</span><b id="reference-value">—</b></div><div class="track"><div id="reference-bar" class="fill teal"></div><i id="gate-marker-2" class="marker"></i></div><small>Reference-only diagnostics; not production authorization</small></div>
      <div class="legend-row"><span><i class="key amber"></i>Observed</span><span><i class="key teal"></i>Reference</span><span><i class="gate-key"></i><span id="gate-label">Minimum</span></span></div>
      <div class="line-detail"><span>Reference predictions</span><b id="reference-count">—</b></div><div class="line-detail"><span>Masked prediction reproduction</span><b id="audit-count">—</b></div>
    </article>
    <article class="panel"><div class="panel-head"><h2>Financial intelligence</h2><span class="pill neutral">Research inputs</span></div>
      <div class="intelligence-grid"><div><strong id="announcements">—</strong><span>Corporate announcements</span></div><div><strong id="texts">—</strong><span>Unique FinBERT texts</span></div><div><strong id="features">—</strong><span>NLP and delivery features</span></div><div><strong id="backtests">—</strong><span>Matched backtests</span></div></div>
      <div class="model-line"><span class="model-dot v1"></span><div><b>V1</b><small>Frozen incumbent</small></div><span class="pill good">Retained</span></div>
      <div class="model-line"><span class="model-dot v2"></span><div><b>V2</b><small>Financial intelligence challenger</small></div><span class="pill neutral">Shadow only</span></div>
    </article>
  </section>
  <section id="performance">
    <div class="section-head"><div><h2>Model performance</h2><p>Matched historical evaluation. These results are not prospective returns.</p></div><div class="segmented" role="group" aria-label="Select evaluation period"><button data-period="validation" aria-pressed="false">2025 validation</button><button data-period="recent_evaluation" aria-pressed="true">Recent evaluation</button></div></div>
    <div class="charts">
      <article class="panel chart"><div class="panel-head"><h3>Rank IC</h3><span class="caption">Higher is better</span></div><div id="chart-ic"></div><div class="chart-target">Research target ≥ 0.10</div></article>
      <article class="panel chart"><div class="panel-head"><h3>Net annualized return</h3><span class="caption">25 bps cost</span></div><div id="chart-return"></div><div class="chart-target">Historical backtest only</div></article>
      <article class="panel chart"><div class="panel-head"><h3>Sharpe ratio</h3><span class="caption">Higher is better</span></div><div id="chart-sharpe"></div><div class="chart-target">Research target ≥ 2.00</div></article>
    </div>
    <article class="panel table-panel"><div class="panel-head"><h3>Matched metric comparison</h3><span id="period-label" class="pill neutral">Recent evaluation</span></div>
      <div class="table-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col"><span class="dot v1"></span> V1</th><th scope="col"><span class="dot v2"></span> V2</th><th scope="col">Target</th></tr></thead><tbody id="comparison-body"></tbody></table></div>
      <p class="footnote">V2 remains shadow-only. Higher historical Rank IC does not establish stronger investment returns.</p>
    </article>
  </section>
  <section id="monitoring"><div class="section-head"><div><h2>Prospective monitoring</h2><p>Fixed future windows, registered signals and simulated portfolio execution.</p></div><span class="pill neutral">No real-money orders</span></div>
    <div class="overview-grid">
      <article class="panel"><div class="panel-head"><h3>Forecast validation</h3><span class="pill neutral" id="forecast-state">Waiting</span></div><div class="progress-big"><strong id="pred-progress">—</strong><span>window sessions</span></div><div class="track"><div class="fill blue" id="pred-bar"></div></div>
      <div class="line-detail"><span>V1 registered dates</span><b id="v1-dates">—</b></div><div class="line-detail"><span>V2 shadow dates</span><b id="v2-dates">—</b></div><div class="line-detail"><span>Matured outcome receipts</span><b id="matured-dates">—</b></div><small class="footnote">252-session window; 20-session label horizon; at least 228 valid dates.</small></article>
      <article class="panel"><div class="panel-head"><h3>Paper portfolio</h3><span class="pill neutral" id="paper-state">Waiting</span></div><div class="progress-big"><strong id="paper-progress">—</strong><span>verified paper sessions</span></div><div class="track"><div class="fill teal" id="paper-bar"></div></div>
      <div class="line-detail"><span>Simulated fills</span><b id="paper-fills">—</b></div><div class="line-detail"><span>Annualized return</span><b id="paper-return">—</b></div><div class="line-detail"><span>Sharpe / maximum drawdown</span><b id="paper-risk">—</b></div><small class="footnote">Unavailable performance is never replaced by hypothetical returns.</small></article>
    </div>
    <article class="panel table-panel"><div class="panel-head"><h3>Latest eligible forecasts</h3><span class="pill neutral" id="forecast-date">No signal date</span></div><div class="empty-state" id="forecast-empty"><div class="empty-glyph">—</div><strong>No registered prospective forecasts</strong><p>New rankings will be displayed only after an eligible completed session and coverage verification.</p></div><div class="table-scroll" id="forecast-table" hidden><table><thead><tr><th>Rank</th><th>Security</th><th>Research score</th></tr></thead><tbody id="forecast-body"></tbody></table></div></article>
  </section>
  <section id="integrity"><div class="section-head"><div><h2>Data integrity and research gates</h2><p>Open limitations remain visible alongside completed research.</p></div></div>
    <article class="panel"><div id="limit-list" class="limit-list"></div></article>
  </section>
  <footer><div><b>QuantResearch AI</b><span>Independent M.Sc. Data Science research project · Mayank Gupta</span></div><div><a href="https://github.com/Mynk724/QuantResearch-AI" target="_blank" rel="noopener">Repository ↗</a><a id="evidence-link" href="https://github.com/Mynk724/QuantResearch-AI" target="_blank" rel="noopener">Verified evidence ↗</a></div><p>Research and educational use only. Not investment advice or a broker service. End-of-day data; not an intraday market feed.</p></footer>
</main><script id="initial-snapshot" type="application/json">__SNAPSHOT__</script><script defer src="dashboard.js"></script>
</body></html>"""

CSS=r"""*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:90px}body{margin:0;background:#0b111b;color:#e6edf7;font:14px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}button,a{font:inherit}a{color:#b6c5d8;text-decoration:none}a:hover{color:#fff}a:focus-visible,button:focus-visible{outline:2px solid #7ad8ca;outline-offset:3px}.topbar{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:36px;justify-content:space-between;height:72px;padding:0 max(28px,calc((100vw - 1340px)/2));background:#111a27f5;border-bottom:1px solid #263344;backdrop-filter:blur(10px)}.brand{display:flex;align-items:center;gap:11px;color:#f5f7fa;font-size:18px;font-weight:720;white-space:nowrap;letter-spacing:-.5px}.brand small{display:block;font-size:10px;line-height:1;color:#9eacc0;font-weight:500;letter-spacing:.1px}.accent{color:#50c8b6}.logo{display:flex;align-items:flex-end;gap:3px;width:32px;height:32px;padding:6px;border-radius:8px;background:#1a383a}.logo i{width:4px;background:#76d9cb;border-radius:1px;height:8px}.logo i:nth-child(2){height:13px}.logo i:nth-child(3){height:10px}.logo i:nth-child(4){height:20px}.topbar nav{display:flex;gap:25px;align-items:center}.topbar nav a{font-size:13px;font-weight:550}.source-link{border:1px solid #36465b;border-radius:7px;padding:8px 12px;white-space:nowrap;font-size:12px}main{max-width:1340px;padding:34px 28px 10px;margin:auto}.page-head,.section-head{display:flex;justify-content:space-between;align-items:center;gap:18px;margin-bottom:22px}.eyebrow{font-size:10px;letter-spacing:1.6px;color:#82a9b7;font-weight:750}h1{margin:6px 0 3px;font-size:34px;font-weight:680;letter-spacing:-1.3px;line-height:1.2}h2,h3,p{margin:0}h2{font-size:19px;font-weight:650;letter-spacing:-.3px}h3{font-size:15px;font-weight:650}p,.caption,small{color:#9aabc0}p{font-size:13px}.status-block{text-align:right;display:flex;flex-direction:column;gap:5px;align-items:flex-end}.status-block small{font-size:11px}.status-pill,.pill{display:inline-flex;align-items:center;border-radius:5px;padding:4px 9px;font-size:11px;font-weight:650;white-space:nowrap}.status-pill{border:1px solid #705936;background:#48351e;color:#f8c66f}.status-pill.good,.pill.good{color:#82dfc9;background:#173c38;border-color:#285f54}.pill.neutral{background:#233045;color:#b7c9dd}.notice{display:flex;align-items:center;gap:12px;background:#231e18;border:1px solid #554432;border-left:3px solid #e5ae5a;padding:12px 16px;border-radius:7px;margin-bottom:20px}.notice strong{font-size:13px;color:#f4d39c}.notice p{color:#bcaa8f;font-size:12px;margin-top:1px}.notice-icon{display:grid;place-items:center;color:#efbd71;border:1px solid #a57f48;width:24px;height:24px;border-radius:50%;font-weight:700;flex:none}.notice.ok{background:#132b29;border-color:#285e53;border-left-color:#5ed7bf}.notice.ok strong,.notice.ok p{color:#9ad9c9}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:18px}.metric,.panel{background:#131e2c;border:1px solid #2a394b;border-radius:10px}.metric{padding:17px 18px;display:flex;flex-direction:column;gap:5px}.metric div{font-size:12px;color:#a7b6c8;font-weight:500}.metric strong{font-size:29px;color:#f2f6fd;font-weight:660;letter-spacing:-1px;line-height:1.3;font-variant-numeric:tabular-nums}.metric small{font-size:11px}.overview-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.panel{padding:20px}.panel-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:19px}.coverage-item{margin-bottom:19px}.coverage-item>div:first-child,.line-detail{display:flex;align-items:center;justify-content:space-between;gap:10px}.coverage-item span,.line-detail span{font-size:12px;color:#becbdb}.coverage-item b,.line-detail b{font-size:13px;font-variant-numeric:tabular-nums}.coverage-item small{font-size:11px}.track{height:10px;border-radius:5px;margin:10px 0 6px;background:#28364a;position:relative;overflow:visible}.fill{height:100%;width:0%;border-radius:5px;transition:width .35s ease}.fill.amber,.key.amber{background:#e4aa60}.fill.teal,.key.teal{background:#53c9b7}.fill.blue{background:#7194e8}.marker{position:absolute;height:19px;width:2px;top:-4px;background:#e0e7f3;border-radius:1px}.legend-row{display:flex;gap:15px;align-items:center;flex-wrap:wrap;padding:0 0 14px;color:#a8b6c8;font-size:11px}.legend-row span{display:flex;align-items:center;gap:6px}.key,.gate-key{width:8px;height:8px;border-radius:2px;display:inline-block}.gate-key{width:2px;height:12px;background:#dfe8f5}.line-detail{border-top:1px solid #273548;padding:10px 0}.line-detail:last-child{padding-bottom:0}.intelligence-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:1px;background:#29384c;border:1px solid #29384c;overflow:hidden;border-radius:7px;margin-bottom:16px}.intelligence-grid>div{background:#182434;padding:14px}.intelligence-grid strong{font-size:25px;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.5px;display:block}.intelligence-grid span{font-size:11px;color:#a9b7ca}.model-line{display:flex;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid #28374a}.model-line:last-child{padding-bottom:0;border:0}.model-dot,.dot{display:inline-block;border-radius:50%;width:10px;height:10px;background:#5cd0bc;flex:none}.model-dot.v2,.dot.v2{background:#829eea}.model-line>div{flex:1}.model-line small{display:block;font-size:11px}.model-line b{font-size:14px}.section-head{margin:26px 0 14px}.section-head p{margin-top:3px}.segmented{display:flex;border:1px solid #304057;border-radius:7px;background:#101926;padding:3px;gap:3px;flex:none}.segmented button{border:0;background:transparent;color:#9cacc2;cursor:pointer;padding:7px 10px;border-radius:5px;font-size:12px;font-weight:570}.segmented button[aria-pressed=true]{background:#293b52;color:#f1f5fd}.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:14px}.chart .panel-head{margin-bottom:13px}.chart .caption{font-size:10px}.chart-target{border-top:1px solid #263548;margin-top:17px;padding-top:9px;color:#8f9fb3;font-size:11px}.bar-row{margin:12px 0;display:grid;grid-template-columns:30px 1fr 64px;gap:8px;align-items:center}.bar-label{font-size:12px;font-weight:630}.bar-value{font-size:12px;font-weight:650;text-align:right;font-variant-numeric:tabular-nums}.bar-track{background:#243348;height:13px;border-radius:4px;overflow:hidden;position:relative}.bar-fill{height:100%;position:absolute;left:0;min-width:0;border-radius:3px;transition:width .2s ease}.bar-fill.v1{background:#55c9b8}.bar-fill.v2{background:#829eea}.bar-fill.negative{background:#e59d83}.table-panel{margin-top:14px}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;min-width:420px}th,td{padding:10px 12px;text-align:right;border-bottom:1px solid #29374b;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{font-size:11px;text-transform:uppercase;letter-spacing:.45px;font-weight:650;color:#aebfd2;background:#192638}td{font-size:13px;color:#d4e0ee}td:first-child{color:#b9c8da}tbody tr:last-child td{border:0}.dot{width:7px;height:7px;vertical-align:middle}.good-text{color:#83daca}.warn-text{color:#f1bd76}.footnote{font-size:11px;display:block;color:#8c9eb3;margin-top:12px}.progress-big{display:flex;align-items:baseline;gap:10px;margin:0 0 12px}.progress-big strong{font-size:28px;letter-spacing:-.8px;font-weight:650;font-variant-numeric:tabular-nums}.progress-big span{font-size:11px;color:#9eafc4}.empty-state{text-align:center;padding:24px 15px;background:#101a27;border:1px dashed #33465b;border-radius:8px}.empty-state strong{display:block;font-size:14px;font-weight:650;margin:8px 0 4px}.empty-state p{max-width:480px;margin:auto}.empty-glyph{margin:auto;display:grid;place-items:center;color:#7f95ad;background:#243247;width:34px;height:34px;border-radius:50%;font-size:20px}.limit-list{display:grid;grid-template-columns:1fr 1fr;gap:0 24px}.limit-item{border-bottom:1px solid #28374a;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:11px 0}.limit-item span:first-child{font-size:12px;color:#c1cedd}.limit-item .pill{color:#ecc58a;background:#382c20}footer{border-top:1px solid #293a4c;margin-top:32px;padding:23px 0 14px;display:grid;grid-template-columns:1fr auto;gap:12px;align-items:start}footer span{display:block;color:#8193a9;font-size:11px}footer>div:nth-child(2){display:flex;gap:18px;font-size:12px}footer p{grid-column:1/-1;font-size:11px;color:#8295ab}@media(max-width:1000px){.topbar{gap:18px;padding:0 22px}.topbar nav{gap:12px}.source-link{display:none}main{padding:26px 22px}.charts{gap:10px}.chart .panel-head{flex-wrap:wrap}.panel{padding:15px}.metric{padding:14px}}@media(max-width:700px){.topbar{height:auto;min-height:64px;padding:13px 16px;flex-wrap:wrap;gap:10px}.topbar nav{width:100%;justify-content:space-between;gap:4px}.topbar nav a{font-size:11px}.brand{font-size:16px}main{padding:23px 15px}.page-head,.section-head{align-items:flex-start;flex-direction:column;gap:11px}.status-block{align-items:flex-start;text-align:left}h1{font-size:27px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.metric strong{font-size:24px}.overview-grid,.charts,.limit-list{grid-template-columns:1fr}.chart .panel-head{flex-wrap:nowrap}.notice{padding:10px 12px}.panel-head h2{font-size:16px}.panel-head{flex-wrap:wrap}footer{grid-template-columns:1fr}.status-pill,.pill{font-size:10px}.segmented{width:100%}.segmented button{flex:1}html{scroll-padding-top:125px}}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}"""

JS=r"""'use strict';
const by = id => document.getElementById(id);
const put=(id,value)=>{by(id).textContent=value};
const count=x=>Number.isFinite(x)?new Intl.NumberFormat('en-IN').format(x):'—';
const decimal=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
const pct=(x,d=2)=>Number.isFinite(x)?(100*x).toFixed(d)+'%':'—';
const text=(value)=>String(value??'—');
const finite=x=>Number.isFinite(x);
const bounded=x=>Math.max(0,Math.min(100,Number.isFinite(x)?x:0));
const bar=(id,v)=>{by(id).style.width=bounded(v)+'%'};
let data=JSON.parse(by('initial-snapshot').textContent);
let period='recent_evaluation';
function node(tag,cls,txt){const n=document.createElement(tag);if(cls)n.className=cls;if(txt!==undefined)n.textContent=txt;return n}
function stateLabel(status){return ({AWAITING_FIXED_FUTURE_WINDOW:'Awaiting future window',AWAITING_FIRST_PROSPECTIVE_REBALANCE:'Awaiting first rebalance',NO_PROSPECTIVE_FORECASTS:'No registered forecasts',WAIT_POST_FREEZE_SESSION:'Waiting for eligible session',MARKET_COVERAGE_BLOCKED:'Coverage blocked',FIXED_WINDOW_EVALUATED:'Window evaluated',AWAITING_FIXED_PAPER_WINDOW:'Window in progress'})[status]||text(status).replaceAll('_',' ').toLowerCase()}
function plot(id,rows,key,format,target){
  const parent=by(id);parent.replaceChildren();
  const values=rows.map(r=>finite(r[key])?Math.abs(r[key]):0);
  const max=Math.max(.000001,...values,target||0)*1.06;
  for(const r of rows){
    const item=node('div','bar-row');item.append(node('span','bar-label',r.model));
    const track=node('div','bar-track'),fill=node('div','bar-fill '+r.model.toLowerCase());
    if(finite(r[key])&&r[key]<0)fill.classList.add('negative');
    fill.style.width=bounded(finite(r[key])?100*Math.abs(r[key])/max:0)+'%';
    track.append(fill);item.append(track,node('span','bar-value',format(r[key])));parent.append(item);
  }
}
function renderPerformance(){
  const rows=data.historical.rows.filter(r=>r.period===period).sort((a,b)=>a.model.localeCompare(b.model));
  if(rows.length!==2)return;
  const [v1,v2]=rows,t=data.targets;
  put('period-label',period==='validation'?'2025 validation':'Recent evaluation');
  document.querySelectorAll('[data-period]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.period===period)));
  plot('chart-ic',rows,'rank_ic',x=>decimal(x,4),t.rank_ic);
  plot('chart-return',rows,'annual_return',x=>pct(x,1),0);
  plot('chart-sharpe',rows,'sharpe',x=>decimal(x,2),t.sharpe);
  const definitions=[
    ['Rank IC','rank_ic',x=>decimal(x,4),'≥ 0.10',x=>x>=t.rank_ic],
    ['ICIR','icir',x=>decimal(x),'≥ 0.75',x=>x>=t.icir],
    ['Positive IC frequency','positive_frequency',pct,'≥ 75% ',x=>x>=t.positive_frequency],
    ['Annualized return','annual_return',pct,'—',null],
    ['Sharpe ratio','sharpe',x=>decimal(x),'≥ 2.00',x=>x>=t.sharpe],
    ['Sortino ratio','sortino',x=>decimal(x),'≥ 3.00',x=>x>=t.sortino],
    ['Maximum drawdown','drawdown',pct,'≤ 15%',x=>x<=t.max_drawdown],
    ['Information ratio','information_ratio',x=>decimal(x),'≥ 1.00',x=>x>=t.information_ratio],
    ['Adjusted alpha q-value','alpha_q',x=>decimal(x),'‹ 0.05',x=>x<t.alpha_q],
    ['Annualized turnover','turnover',x=>decimal(x,2)+'×','—',null]
  ];
  const table=by('comparison-body');table.replaceChildren();
  for(const [label,key,format,target,pass] of definitions){
    const row=node('tr');row.append(node('td','',label));
    for(const v of [v1,v2]){const val=v[key];row.append(node('td',pass&&finite(val)?(pass(val)?'good-text':'warn-text'):'',finite(val)?format(val):'—'))}
    row.append(node('td','',target));table.append(row);
  }
}
function render(){
  const c=data.coverage,p=data.prospective,l=data.paper,f=data.financial_intelligence;
  const production=c.production_authorized===true&&c.provider>=c.minimum;
  const alert=by('coverage-notice');
  alert.classList.toggle('ok',production);
  alert.querySelector('strong').textContent=production?'Production coverage gate satisfied':'Production data coverage blocked';
  alert.querySelector('p').textContent=production?'Eligible forecasts may be registered under the frozen protocol.':count(c.provider)+' of '+count(c.universe)+' observed stocks; '+count(c.minimum)+' required. Experimental bridge prices cannot authorize forecasts or paper fills.';
  put('overall-status',production?'Coverage gate satisfied':'Live forecasts gated');by('overall-status').classList.toggle('good',production);
  put('observed-as-of','Observed market session · '+text(data.data_as_of));
  put('universe',count(c.universe));put('provider',count(c.provider)+' / '+count(c.universe));put('provider-sub',pct(c.provider/c.universe,1)+' coverage · '+count(c.minimum)+' required');
  put('horizon',count(data.model.horizon_sessions));put('forecast-count',count(p.v1_dates));put('forecast-sub','Registered V1 forecast dates');
  put('observed-value',count(c.provider)+' / '+count(c.universe)+' · '+pct(c.provider/c.universe,1));
  put('reference-value',count(c.reference)+' / '+count(c.universe)+' · '+pct(c.reference/c.universe,1));
  bar('provider-bar',100*c.provider/c.universe);bar('reference-bar',100*c.reference/c.universe);
  for(const id of ['gate-marker-1','gate-marker-2'])by(id).style.left=bounded(100*c.minimum/c.universe)+'%';
  put('gate-label','Minimum '+pct(c.minimum/c.universe,0));put('reference-count',count(c.reference_predictions));
  put('audit-count',count(c.audit_predictions)+' exact · error '+decimal(c.audit_error,1));
  put('announcements',count(f.announcements));put('texts',count(f.unique_finbert_texts));put('features',count(f.nlp_features+f.delivery_features));put('backtests',count(f.backtests));
  put('forecast-state',stateLabel(p.status));put('pred-progress',count(p.sessions_observed)+' / '+count(p.required_sessions));bar('pred-bar',100*p.sessions_observed/p.required_sessions);
  put('v1-dates',count(p.v1_dates));put('v2-dates',count(p.shadow_dates));put('matured-dates',count(p.matured_dates));
  put('paper-state',stateLabel(l.status));put('paper-progress',count(l.verified_sessions)+' / '+count(l.required_sessions));bar('paper-bar',100*l.verified_sessions/l.required_sessions);
  put('paper-fills',count(l.fills));put('paper-return',pct(l.net_annual_return));put('paper-risk',decimal(l.sharpe,2)+' / '+pct(l.max_drawdown));
  const latest=data.latest_forecasts;
  const canShow=production&&latest.status==='VERIFIED_PROSPECTIVE_FORECASTS'&&latest.signal_date!==null&&latest.signal_date===data.data_as_of&&Array.isArray(latest.rows)&&latest.rows.length>0;
  by('forecast-empty').hidden=canShow;by('forecast-table').hidden=!canShow;
  const forecastBody=by('forecast-body');forecastBody.replaceChildren();
  put('forecast-date',canShow?latest.signal_date:'No current registered signal');
  if(canShow){for(const x of latest.rows){const tr=node('tr');tr.append(node('td','',count(x.rank)),node('td','',text(x.ticker)),node('td','',decimal(x.score,4)));forecastBody.append(tr)}}
  const limits=[['Independent profitability',data.limits.profitability_verified,'Unverified'],['Total-return benchmark',data.limits.total_return_benchmark_verified,'Unverified'],['Survivorship bias resolved',data.limits.survivorship_bias_resolved,'Unresolved'],['Corporate actions verified',data.limits.corporate_actions_verified,'Unverified'],['Historical universe membership',data.limits.historical_membership_verified,'Unverified'],['Automated backend',data.limits.automated_backend_verified,'Not yet verified'],['Real-money execution',data.limits.real_money_authorized,'Not authorized'],['Economic acceptance',l.economic_acceptance_authorized,'Pending']];
  const list=by('limit-list');list.replaceChildren();
  for(const [label,ok,bad] of limits){const row=node('div','limit-item');row.append(node('span','',label),node('span','pill '+(ok?'good':''),ok?'Verified':bad));if(ok)row.lastChild.style.background='#173c38';list.append(row)}
  renderPerformance()
}
function validSnapshot(x){
  return x&&x.schema_version===1&&typeof x.data_as_of==='string'&&/^\d{4}-\d{2}-\d{2}$/.test(x.data_as_of)
    &&x.coverage&&x.coverage.universe===240&&x.coverage.minimum===228&&finite(x.coverage.provider)&&x.coverage.provider>=0&&x.coverage.provider<=240
    &&x.model&&x.model.incumbent==='V1'&&Array.isArray(x.historical?.rows)&&x.historical.rows.length===4&&x.prospective&&x.paper&&x.latest_forecasts&&x.targets&&x.limits&&x.financial_intelligence
}
document.querySelectorAll('[data-period]').forEach(b=>b.addEventListener('click',()=>{period=b.dataset.period;renderPerformance()}));
render();
if(location.protocol==='https:'||location.protocol==='http:'){
  fetch('snapshot.json',{cache:'no-store'}).then(r=>{if(!r.ok)throw Error('Snapshot unavailable');return r.json()})
  .then(x=>{if(!validSnapshot(x))throw Error('Snapshot schema invalid');data=x;render();put('snapshot-status',x.source==='verified_PR9_release'?'Verified release snapshot':'Latest verified published snapshot')})
  .catch(()=>put('snapshot-status','Embedded verified snapshot · refresh unavailable'))
}
"""

def encode(x):return json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False).encode()
def site_files(data):
    embedded=json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    return {"index.html":HTML.replace("__SNAPSHOT__",embedded).encode(),"styles.css":CSS.encode(),
            "dashboard.js":JS.encode(),"snapshot.json":encode(data),".nojekyll":b"",
            "README.md":b"# QuantResearch AI dashboard\n\nStatic research dashboard. Serve this folder as-is on GitHub Pages. snapshot.json is read at load time; an embedded verified release snapshot is available for offline preview. The interface does not run the models or execute trades. Update only with verified public aggregate evidence from the frozen backend. No vendor raw data, model weights, private paths or tokens are exported.\n"}

def run():
    started=time.time()
    print("="*70+"\nD1 | QUANTRESEARCH AI PUBLIC DASHBOARD BUILD\n"+"="*70,flush=True)
    check(RELEASE.is_file() and sha(RELEASE)==EXPECTED,"Frozen source-and-evidence release verified")
    final=read(FINAL);bp=Path(final["backup_path"])
    check(final["publication_status"]=="PUSH_CONFIRMED" and final["github_release_verified"] and sha(bp)==FINAL_SHA==final["backup_sha256"],"Final published project receipt verified")
    with zipfile.ZipFile(bp) as z:
        man=json.loads(z.read("sha256_manifest.json"))
        check(z.testzip() is None and all(digest(z.read(n))==h for n,h in man.items()),"Final handoff archive verified")
    with zipfile.ZipFile(RELEASE) as z:
        man=json.loads(z.read(ROOT+"SHA256_manifest.json"))
        check(z.testzip() is None and all(digest(z.read(n))==h for n,h in man.items()),"Release contents and metric lineage verified")
        evidence=json.loads(z.read(ROOT+"research_evidence.json"))
    check(evidence["V1_incumbent"] and evidence["V2_shadow_only"] and evidence["comparison_universe"]==240 and not evidence["independent_profitability_verified"],"Frozen model roles and honest evidence verified")
    data=snapshot(evidence)
    check(len(data["historical"]["rows"])==4 and data["coverage"]["provider"]==172 and data["coverage"]["minimum"]==228,"Verified historical and coverage values mapped")
    check(data["paper"]["fills"]==0 and data["paper"]["net_annual_return"] is None and not data["coverage"]["production_authorized"],"No fabricated signals, fills or paper return")
    O.mkdir(parents=True,exist_ok=True);site=O/"site";site.mkdir(exist_ok=True)
    if SOURCE.exists():check(SOURCE.read_bytes()==Path(__file__).read_bytes(),"Dashboard builder source unchanged")
    else:write(SOURCE,Path(__file__).read_bytes())
    files=site_files(data)
    for name,raw in files.items():write(site/name,raw)
    # No external JS/CDN required; assets and snapshot are small, public-safe.
    check("__SNAPSHOT__" not in (site/"index.html").read_text() and json.loads((site/"snapshot.json").read_text())==data,"Static dashboard and embedded snapshot verified")
    check(all(b"/content/" not in b and b"/MyDrive/" not in b and b"Authorization: Bearer" not in b for b in files.values()),"No private paths or credentials in public dashboard")
    archive=O/"QuantResearch_AI_dashboard.zip";tmp=archive.with_suffix(".tmp.zip")
    manifest={n:digest(b) for n,b in files.items()}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
        z.writestr("SHA256_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None and all(digest(z.read(n))==h for n,h in manifest.items()),"Deployable dashboard ZIP verified")
    os.replace(tmp,archive)
    summary={"phase":"D1_DASHBOARD","execution_status":"COMPLETE","decision":"DASHBOARD_BUILT_NOT_YET_HOSTED","dashboard_path":str(site),"dashboard_zip":str(archive),
             "dashboard_zip_sha256":sha(archive),"dashboard_size_mb":round(archive.stat().st_size/1e6,4),
             "verified_evidence":True,"public_snapshot":True,"reference_as_of":data["data_as_of"],"production_coverage_gate":False,
             "prospective_forecasts":data["prospective"]["v1_dates"],"simulated_fills":data["paper"]["fills"],"model_weights_copied":False,
             "raw_data_copied":False,"models_retrained":False,"new_market_downloads":False,"github_push_performed":False,"site_hosted":False,
             "cost_inr":0,"execution_seconds":round(time.time()-started,2),"next":"D2 verified result exporter and secure integration"}
    write(O/"D1_summary.json",encode(summary))
    print(json.dumps(summary,indent=2),flush=True)
    print("STATUS: D1 COMPLETE | DASHBOARD_READY_FOR_D2",flush=True)

if __name__=="__main__":run()
