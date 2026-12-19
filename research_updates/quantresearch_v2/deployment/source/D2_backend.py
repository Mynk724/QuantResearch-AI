"""D2: verified public snapshot export, using the existing private Colab runner.
No network, model fitting, orders, Git credentials, or raw data export in this step.
"""
import copy
import hashlib
import json
import math
import os
import re
import runpy
import time
import zipfile
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

P = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
IST = ZoneInfo("Asia/Kolkata")
D1_SHA = "1113d0fc18260023c45626b9dda41f309f6f3e321451c9d030881add3b2bd364"
BUILDER_SHA = "a82f26edd1cae48a414adc7256df2c905a4915dda44d9e4bb1186586665da788"
DAILY_SHA = "5958080219c8464837076471aa5589a1455cdf088bac57c9418f1282d01f653b"
V1_SHA = "e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd"
ENGINE_SHA = "6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f"
FREEZE_DAY = "2026-12-19"
PUBLIC_FILES = {"index.html", "styles.css", "dashboard.js", "snapshot.json", ".nojekyll", "README.md"}

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def encode(x):
    return json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False).encode()

def check(ok, msg):
    if not ok:
        raise AssertionError(msg)
    print("PASS |", msg, flush=True)

def write(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(b)
    os.replace(tmp, p)

def preserve(p, b):
    if p.exists():
        check(p.read_bytes() == b, p.name + " unchanged")
    else:
        write(p, b)

def archive(path, expected, manifest_name="sha256_manifest.json"):
    if expected is not None:
        check(path.is_file() and sha(path) == expected, path.name + " SHA256 verified")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        man = json.loads(z.read(manifest_name))
        check(len(names) == len(set(names)) and set(names) == set(man) | {manifest_name},
              "Archive manifest complete")
        check(z.testzip() is None and all(digest(z.read(n)) == h for n, h in man.items()),
              "Archive CRC and member hashes verified")
        return {n: z.read(n) for n in man}

def receipt(relpath, member=None, prefix=None):
    r = read(P / relpath)
    ap = Path(r["backup_path"])
    check(ap.resolve().is_relative_to((P / "checkpoints").resolve()) and r["backup_verified"],
          "Checkpoint path and receipt verified: " + Path(relpath).name)
    members = archive(ap, r["backup_sha256"])
    if prefix:
        candidates = [n for n in members if n.startswith(prefix) and n.endswith(".json")]
        check(len(candidates) == 1, "Unique archived daily receipt")
        member = candidates[0]
    check(member in members, "Archived summary available: " + str(member))
    a = json.loads(members[member])
    check(all(k in r and r[k] == v for k, v in a.items()), "Receipt equals archived summary")
    return a, members, r["backup_sha256"]

def integer(x, lo=0, hi=None):
    if type(x) is not int or x < lo or (hi is not None and x > hi):
        raise ValueError("Invalid verified count")
    return x

def number(x):
    if x is None:
        return None
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Nonfinite metric")
    return x

def day(x):
    if date.fromisoformat(x).isoformat() != x or x > datetime.now(IST).date().isoformat():
        raise ValueError("Invalid audit session")
    return x

def registered_forecast(session, provider):
    # A current quote alone never authorizes a forecast. The original immutable
    # same-session registration and its archival copy must both agree.
    folder = P / "PR6/prospective_forecasts" / session
    if not (folder / "manifest.json").is_file():
        return {"status": "NO_PROSPECTIVE_FORECASTS", "signal_date": None, "rows": []}
    check(session > FREEZE_DAY and provider >= 228, "Post-freeze registration and coverage")
    m = read(folder / "manifest.json")
    registered = datetime.fromisoformat(m["registered_at"]).astimezone(IST)
    protocol = P / "PR6/prospective_protocol.json"
    check(m["prospective"] is True and m["real_money"] is False and m["signal_session"] == session
          and registered.date().isoformat() == session and registered.hour >= 18
          and m["current_stocks"] >= 228 and m["valid_predictions"] >= 50
          and m["model_sha256"] == V1_SHA and m["engine_sha256"] == ENGINE_SHA
          and m["protocol_sha256"] == sha(protocol), "Frozen on-time V1 registration")
    check(set(m["files"]) == {"v1_forecasts.parquet", "v1_target_weights.parquet"}
          and all(sha(folder / n) == h for n, h in m["files"].items()), "Forecast payloads verified")
    ar = P / "checkpoints" / ("QuantResearch_AI_PR6_" + session + ".zip")
    backup = archive(ar, None, "PR6_SHA256.json")
    for path in [protocol, folder / "manifest.json", *(folder/n for n in m["files"])]:
        check(digest(backup[str(path.relative_to(P))]) == sha(path), "Archived registration matches " + path.name)
    import pandas as pd
    frame = pd.read_parquet(folder/"v1_forecasts.parquet", columns=["trade_date", "ticker", "rank", "accepted_score"])
    check(len(frame) == m["valid_predictions"] and frame.ticker.is_unique
          and pd.to_datetime(frame.trade_date).dt.strftime("%Y-%m-%d").eq(session).all()
          and sorted(frame["rank"].tolist()) == list(range(1, len(frame)+1)), "Forecast rows and dates verified")
    rows = []
    for row in frame.sort_values("rank").head(15).itertuples(index=False):
        ticker = str(row.ticker)
        check(bool(re.fullmatch(r"[A-Z0-9&_.-]{1,32}", ticker)), "Public ticker syntax")
        rows.append({"rank": int(row.rank), "ticker": ticker, "score": number(float(row.accepted_score))})
    return {"status": "VERIFIED_PROSPECTIVE_FORECASTS", "signal_date": session, "rows": rows}

def map_snapshot(base, daily, pred, econ, monitor, prefix, latest, allow_signals=True):
    data = copy.deepcopy(base)
    check(daily["V1_retained"] and daily["V2_shadow_only"] and not daily["production_bridge_authorized"]
          and monitor["V1_retained"] and monitor["V2_shadow_only"] and not monitor["real_money_orders"]
          and not daily["real_money_orders"], "Incumbent/shadow and no-order policy unchanged")
    check(econ["predictive_monitoring"] == pred["prospective_acceptance"], "Predictive and economic monitor receipts aligned")
    pr = pred["prospective_acceptance"]
    ec = econ["paper_economic_acceptance"]
    records = daily["records_after"]
    check(records["registered_v1_dates"] == monitor["prospective_v1_signal_dates"]
          and records["registered_shadow_dates"] == monitor["prospective_v2_signal_dates"]
          and records["paper_session_receipts"] == monitor["paper_monitoring"]["paper_sessions_recorded"],
          "Daily registration and paper ledger counts reconcile")
    session = day(monitor["latest_audited_market_session"])
    provider = integer(monitor["current_stocks"], 0, 240)
    check(session >= base["data_as_of"] and monitor["required_stocks"] == 228
          and bool(monitor["market_coverage_gate"]) == (provider >= 228), "Original coverage gate retained")
    data["source"] = "verified_daily_checkpoint_export"
    data["data_as_of"] = session
    data["published_at"] = datetime.now(IST).isoformat()
    data["latest_completed_benchmark_session"] = day(econ["last_observed_benchmark_session"])
    check(session <= data["latest_completed_benchmark_session"], "Coverage audit does not exceed verified benchmark calendar")
    data["last_workflow_status"] = daily["decision"]
    data["coverage"].update(provider=provider, reference_as_of=base["data_as_of"],
                            production_authorized=False)
    # Use all-time registered counts, explicitly labeled in the interface;
    # the session progress remains the fixed-window counter.
    data["prospective"].update(status=pr["status"], required_sessions=252, required_valid_dates=228,
        sessions_observed=integer(len(prefix["sessions"]), 0, 252),
        v1_dates=integer(records["registered_v1_dates"]), shadow_dates=integer(records["registered_shadow_dates"]),
        matured_dates=integer(records["matured_receipts"]))
    check(data["prospective"]["shadow_dates"] <= data["prospective"]["v1_dates"]
          and data["prospective"]["matured_dates"] <= data["prospective"]["v1_dates"], "Prospective count bounds")
    pg = monitor["paper_monitoring"]
    fills = integer(ec["simulated_fills"])
    check(fills <= integer(pg["simulated_fills"]), "Fixed-window paper fills reconcile")
    data["paper"].update(status=ec["status"], verified_sessions=integer(ec.get("verified_paper_sessions", ec.get("sessions")), 0, 252),
        required_sessions=252, fills=fills,
        nav_inr=number(ec.get("ending_nav_inr")),
        net_annual_return=number(ec["net_annual_return"]),
        sharpe=number(ec["sharpe_zero_risk_free"]), sortino=number(ec["sortino_zero_target"]),
        max_drawdown=number(ec["maximum_drawdown"]),
        benchmark_verified=False, economic_acceptance_authorized=False)
    check(not ec["benchmark_total_return_verified"] and not ec["economic_acceptance_authorized"], "Economic claims remain gated")
    if fills == 0:
        check(all(data["paper"][k] is None for k in ("nav_inr", "net_annual_return", "sharpe", "sortino", "max_drawdown")),
              "No fabricated paper returns")
    data["latest_forecasts"] = latest if allow_signals else {"status": "NO_PROSPECTIVE_FORECASTS", "signal_date": None, "rows": []}
    data["coverage"]["production_authorized"] = (provider >= 228 and latest["status"] == "VERIFIED_PROSPECTIVE_FORECASTS"
         and latest["signal_date"] == session == data["latest_completed_benchmark_session"]
         and allow_signals)
    if not data["coverage"]["production_authorized"]:
        data["latest_forecasts"] = {"status": "NO_PROSPECTIVE_FORECASTS", "signal_date": None, "rows": []}
    check(not any(data["limits"].values()), "Unresolved research limitations preserved")
    return data

def render_site(builder, data):
    files = builder["site_files"](data)
    # Make age, reference-only lineage and manual refresh explicit.
    html = files["index.html"].decode()
    js = files["dashboard.js"].decode()
    html = html.replace("Experimental reference</span>", "Experimental reference (18 Dec 2026)</span>")
    html = html.replace("Observed market session", "Observed market session")
    html = html.replace("V1 registered dates</span>", "V1 registered dates (all time)</span>")
    html = html.replace("V2 shadow dates</span>", "V2 shadow dates (all time)</span>")
    html = html.replace("Matured outcome receipts</span>", "Matured outcome receipts (all time)</span>")
    html = html.replace("Latest eligible forecasts</h3>", "Latest verified session forecasts</h3>")
    html = html.replace("No registered prospective forecasts</strong>", "No eligible forecasts for the audited session</strong>")
    html = html.replace('<small id="snapshot-status">Verified release snapshot</small>',
        '<small id="snapshot-status">Verified snapshot</small><small id="export-date">—</small>')
    html = html.replace("Research and educational use only.", "Updated after a successful manual research run and publication. Research and educational use only.")
    js = js.replace("put('observed-as-of','Observed market session · '+text(data.data_as_of));",
                    "put('observed-as-of','Coverage audit · '+text(data.data_as_of));\n  put('export-date','Snapshot exported · '+text(data.published_at).slice(0,16).replace('T',' ')+' IST');")
    js = js.replace("'Production data coverage blocked';", "(c.provider<c.minimum?'Production data coverage blocked':'No eligible forecast verified');")
    js = js.replace(":'", ":'")  # no-op, retain original JS structure
    js = js.replace("Experimental bridge prices cannot authorize forecasts or paper fills.';",
        "Experimental bridge prices cannot authorize forecasts or paper fills.';\n  if(!production&&c.provider>=c.minimum) alert.querySelector('p').textContent='Quote coverage is sufficient, but there is no verified eligible forecast for the latest completed benchmark session.';")
    js = js.replace("Eligible forecasts may be registered under the frozen protocol.", "Registered research forecasts verified for the audited session; not an execution recommendation.")
    files["index.html"] = html.encode()
    files["dashboard.js"] = js.encode()
    files["README.md"] = b"# QuantResearch AI research dashboard\n\nStatic site with a verified public snapshot exported from a private Colab backend. Manual daily refresh and publication required. No raw market data, private paths, credentials, model weights, real-money orders or automated backend claim. Historical reference coverage is dated 2026-12-18.\n"
    check(set(files) == PUBLIC_FILES, "Exact public file allowlist")
    check(json.loads(files["snapshot.json"]) == data and "__SNAPSHOT__" not in html, "Public snapshot and interface aligned")
    check(all(b"/content/" not in b and b"/MyDrive/" not in b and b"Authorization: Bearer" not in b for b in files.values()),
          "No private paths or credentials exported")
    return files

def run():
    start = time.time()
    print("="*70 + "\nD2 | VERIFIED PRIVATE-TO-PUBLIC RESULT EXPORT\n" + "="*70, flush=True)
    basefiles = archive(P/"DEPLOY/D1/QuantResearch_AI_dashboard.zip", D1_SHA, "SHA256_manifest.json")
    base = json.loads(basefiles["snapshot.json"])
    builder = P/"source/D1_dashboard.py"
    check(sha(builder) == BUILDER_SHA, "Original D1 dashboard builder verified")
    daily_runner = P/"source/PR9_daily.py"
    check(sha(daily_runner) == DAILY_SHA, "Frozen daily workflow verified")
    daily, _, dh = receipt("PR8/Block2/PR8_block2_latest_summary.json", prefix="PR8/Block2/daily_receipts/daily_")
    pred, pm, ph = receipt("PR8/Block1/PR8_block1_checkpoint_receipt.json", "PR8/Block1/PR8_block1_summary.json")
    econ, _, eh = receipt("PR8/Block3/PR8_final_checkpoint_receipt.json", "PR8/Block3/PR8_final_summary.json")
    monitor, _, mh = receipt("PR6/Block3/PR6_final_checkpoint_receipt.json", "PR6/Block3/PR6_final_summary.json")
    prefix = json.loads(pm["PR8/Block1/observed_session_prefix.json"])
    check(len(set(prefix["sessions"])) == len(prefix["sessions"]) and prefix["sessions"] == sorted(prefix["sessions"])
          and all(day(d) > FREEZE_DAY for d in prefix["sessions"]), "Frozen prospective calendar prefix verified")
    session = day(monitor["latest_audited_market_session"])
    latest = registered_forecast(session, monitor["current_stocks"])
    data = map_snapshot(base, daily, pred, econ, monitor, prefix, latest)
    data["evidence_sha256"] = {"historical_release": D1_SHA, "daily_checkpoint": dh, "predictive_checkpoint": ph,
                               "economic_checkpoint": eh, "monitor_checkpoint": mh}
    ns = runpy.run_path(str(builder), run_name="d2_builder_only")
    files = render_site(ns, data)
    out = P/"DEPLOY/D2"
    source = P/"source/D2_backend.py"
    preserve(source, Path(__file__).read_bytes())
    # Stable entry point: original daily workflow first, exporter only on success.
    wrapper = (
        "from pathlib import Path\nimport hashlib, runpy\n"
        "P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')\n"
        "for name, expected in [('PR9_daily.py'," + repr(DAILY_SHA) + "),('D2_backend.py'," + repr(sha(source)) + ")]:\n"
        "    p=P/name\n    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name+' checksum mismatch'\n"
        "    _=runpy.run_path(str(p),run_name='__main__')\n"
    ).encode()
    compile(wrapper, "D2_daily.py", "exec")
    preserve(P/"source/D2_daily.py", wrapper)
    site = out/"site"
    for n, b in files.items():
        write(site/n, b)
    package = out/"QuantResearch_AI_integrated_dashboard.zip"
    tmp = package.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("SHA256_manifest.json", encode({n:digest(b) for n,b in files.items()}))
    check(archive(tmp, None, "SHA256_manifest.json") == files, "Integrated dashboard ZIP verified")
    os.replace(tmp, package)
    report = {"phase":"D2_BACKEND", "execution_status":"COMPLETE",
        "decision":"VERIFIED_BACKEND_EXPORT_READY_FOR_HOSTING", "dashboard_path":str(site),
        "dashboard_zip":str(package), "dashboard_zip_sha256":sha(package),
        "dashboard_size_mb":round(package.stat().st_size/1e6,4),
        "exporter_sha256":sha(source), "daily_runner":str(P/"source/D2_daily.py"),
        "daily_runner_sha256":sha(P/"source/D2_daily.py"), "data_as_of":data["data_as_of"],
        "provider_coverage":data["coverage"]["provider"], "required":228,
        "current_verified_forecast":data["coverage"]["production_authorized"],
        "registered_v1_dates":data["prospective"]["v1_dates"], "paper_fills":data["paper"]["fills"],
        "latest_workflow_status":daily["decision"], "historical_metrics_unchanged":data["historical"]==base["historical"],
        "backend_mode":"PRIVATE_MANUAL_COLAB_VERIFIED_EXPORT", "automatic_backend_verified":False,
        "credentials_exported":False, "raw_data_exported":False, "model_weights_exported":False,
        "new_downloads":False, "models_retrained":False, "real_money_orders":0,
        "github_push_performed":False, "site_hosted":False, "backup_verified":True,
        "cost_inr":0, "execution_seconds":round(time.time()-start,2), "next":"D3 free GitHub Pages hosting and verified publication"}
    write(out/"D2_summary.json", encode(report))
    print(json.dumps(report,indent=2), flush=True)
    print("STATUS: D2 COMPLETE | READY_FOR_D3", flush=True)

if __name__ == "__main__":
    run()
