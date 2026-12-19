'use strict';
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
  alert.querySelector('strong').textContent=production?'Production coverage gate satisfied':(c.provider<c.minimum?'Production data coverage blocked':'No eligible forecast verified');
  alert.querySelector('p').textContent=production?'Registered research forecasts verified for the audited session; not an execution recommendation.':count(c.provider)+' of '+count(c.universe)+' observed stocks; '+count(c.minimum)+' required. Experimental bridge prices cannot authorize forecasts or paper fills.';
  if(!production&&c.provider>=c.minimum) alert.querySelector('p').textContent='Quote coverage is sufficient, but there is no verified eligible forecast for the latest completed benchmark session.';
  put('overall-status',production?'Coverage gate satisfied':'Live forecasts gated');by('overall-status').classList.toggle('good',production);
  put('observed-as-of','Coverage audit · '+text(data.data_as_of));
  put('export-date','Snapshot exported · '+text(data.published_at).slice(0,16).replace('T',' ')+' IST');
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
