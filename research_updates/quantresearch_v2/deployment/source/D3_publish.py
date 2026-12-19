"""D3: deploy the exact verified public dashboard via a dedicated GitHub Pages branch.
The private research backend remains in Colab/Drive; no raw data or models are uploaded.
GitHub token is read with getpass, used only for this repository's REST API, and never saved.
"""
import getpass
import hashlib
import json
import os
import re
import runpy
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

P = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
OWNER, REPO, BRANCH = "Mynk724", "QuantResearch-AI", "gh-pages"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"
PUBLIC = f"https://{OWNER.lower()}.github.io/{REPO}/"
SETTINGS = f"https://github.com/{OWNER}/{REPO}/settings/pages"
ORIGINAL_RELEASE = "b5ffa9b33e499e3baae49033b07765274750bd02"
D2_INITIAL = "12679b08c13d89076239acc48a7c46c3b948dfb0ce0f1373e95cf87fa021cedc"
D2_SOURCE = "9264f9ed35c30597d7c6e62ddaf9fb8766cb223de8326a7be0f08016e9c0ef3d"
D2_DAILY = "54e3340b36fb24e13d27419da9fe78bdf51d9c21905d093034a7613d1c8e5912"
FILES = {"index.html", "styles.css", "dashboard.js", "snapshot.json", ".nojekyll", "README.md"}
MARKER = ".quantresearch-dashboard"
MARKER_BYTES = b"QuantResearch AI public dashboard deployment v1\n"
IST = ZoneInfo("Asia/Kolkata")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def blob_sha(b):
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)
    print("PASS |", msg, flush=True)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(b)
    os.replace(tmp, p)


def save(p, obj):
    write(p, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False).encode())


def preserve(p, b):
    if p.exists():
        check(p.read_bytes() == b, p.name + " unchanged")
    else:
        write(p, b)


def out():
    return P / "DEPLOY/D3"


def load_bundle():
    check(sha(P/"source/D2_backend.py") == D2_SOURCE, "Verified D2 exporter unchanged")
    check(sha(P/"source/D2_daily.py") == D2_DAILY, "Verified D2 daily runner unchanged")
    r = read(P/"DEPLOY/D2/D2_summary.json")
    package = P/"DEPLOY/D2/QuantResearch_AI_integrated_dashboard.zip"
    check(r["execution_status"] == "COMPLETE" and r["decision"] == "VERIFIED_BACKEND_EXPORT_READY_FOR_HOSTING"
          and r["exporter_sha256"] == D2_SOURCE and r["daily_runner_sha256"] == D2_DAILY
          and not r["credentials_exported"] and not r["raw_data_exported"] and not r["model_weights_exported"]
          and r["real_money_orders"] == 0, "D2 public export receipt verified")
    h = sha(package)
    check(h == r["dashboard_zip_sha256"], "Public dashboard archive SHA256 verified")
    if not (out()/"deployment_policy.json").exists():
        check(h == D2_INITIAL, "Initial audited dashboard package verified")
    with zipfile.ZipFile(package) as z:
        man = json.loads(z.read("SHA256_manifest.json"))
        check(len(z.namelist()) == len(set(z.namelist())) and set(z.namelist()) == FILES | {"SHA256_manifest.json"}
              and set(man) == FILES, "Public archive contains exactly six allowed files")
        check(z.testzip() is None and all(digest(z.read(n)) == man[n] for n in FILES),
              "All public archive member hashes verified")
        files = {n: z.read(n) for n in sorted(FILES)}
    check(sum(map(len, files.values())) < 500_000, "Compact public deployment")
    for name, b in files.items():
        check(b"/content/" not in b and b"/MyDrive/" not in b and not re.search(
            rb"(?i)(github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)", b),
              "Public content screened: " + name)
    snap = json.loads(files["snapshot.json"])
    check(snap["schema_version"] == 1 and snap["source"] == "verified_daily_checkpoint_export"
          and snap["model"]["incumbent"] == "V1" and snap["model"]["role"] == "V2_SHADOW_ONLY"
          and snap["coverage"]["minimum"] == 228 and snap["coverage"]["universe"] == 240
          and not snap["limits"]["real_money_authorized"] and not snap["limits"]["automated_backend_verified"],
          "Frozen research disclosures retained")
    check(snap["data_as_of"] == r["data_as_of"] and snap["coverage"]["provider"] == r["provider_coverage"]
          and snap["prospective"]["v1_dates"] == r["registered_v1_dates"] and snap["paper"]["fills"] == r["paper_fills"],
          "Public coverage and monitoring metrics reconcile")
    # Ensure HTML embedded snapshot is precisely the same as the JSON file.
    embedded = re.search(rb'<script id="initial-snapshot" type="application/json">(.*?)</script>', files["index.html"], re.S)
    check(embedded is not None and json.loads(embedded.group(1)) == snap, "Embedded and fetched snapshots match")
    check(files[".nojekyll"] == b"", "Static Pages build configured")
    return files, snap, h


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http(method, url, headers=None, payload=None, timeout=20):
    hdr = dict(headers or {})
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        hdr["Content-Type"] = "application/json"
    req = Request(url, data=body, headers=hdr, method=method)
    opener = build_opener(NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, r.read(2_000_000)
    except HTTPError as r:
        # Never print server body; only use a sanitized status.
        with r:
            return r.code, b""


class GitHub:
    def __init__(self, token):
        self.headers = {"Authorization": "Bearer " + token,
                        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                        "User-Agent": "QuantResearchAI-deployment/1.0"}

    def close(self):
        self.headers.pop("Authorization", None)

    def call(self, method, path, payload=None, allowed=(200,)):
        status, body = http(method, API + path, self.headers, payload, timeout=40)
        if status not in allowed:
            # Deliberately do not print headers or arbitrary server response bodies.
            raise RuntimeError(f"GitHub API {method} {path}: HTTP {status}. Check repository access/token permission.")
        return status, json.loads(body) if body else {}

    def ref(self, branch, optional=False):
        code, obj = self.call("GET", "/git/ref/heads/" + branch, allowed=(200, 404) if optional else (200,))
        return None if code == 404 else obj["object"]["sha"]

    def contents(self, commit):
        _, c = self.call("GET", "/git/commits/" + commit)
        _, t = self.call("GET", "/git/trees/" + c["tree"]["sha"])
        check(not t.get("truncated", False), "Remote deployment tree complete")
        check(all(x["type"] == "blob" and x["mode"] == "100644" for x in t["tree"]), "Remote deployment tree is flat regular files")
        return {x["path"]: x["sha"] for x in t["tree"]}

    def push(self, files):
        _, repo = self.call("GET", "")
        check(repo["full_name"].lower() == f"{OWNER}/{REPO}".lower() and not repo["private"],
              "Exact public target repository verified")
        self.call("GET", "/git/commits/" + ORIGINAL_RELEASE)
        check(repo["default_branch"] != BRANCH, "Research default branch protected")
        # Do not disturb an existing Pages site configured from another branch.
        status, pages = self.call("GET", "/pages", allowed=(200, 403, 404))
        if status == 200:
            source = pages.get("source") or {}
            check(source.get("branch") == BRANCH and source.get("path") == "/" and pages.get("build_type") != "workflow"
                  and not pages.get("cname"), "Existing Pages source matches intended deployment")
        else:
            print("Pages configuration not confirmed through this token; enable/check it manually in Settings.", flush=True)
        main_before = self.ref(repo["default_branch"])
        desired = dict(files)
        desired[MARKER] = MARKER_BYTES
        wanted = {n: blob_sha(b) for n,b in desired.items()}
        head = self.ref(BRANCH, optional=True)
        if head:
            old = self.contents(head)
            check(set(old) == set(desired) and old.get(MARKER) == blob_sha(MARKER_BYTES),
                  "Existing branch created by this deployment workflow; no unrelated files overwritten")
            if old == wanted:
                print("PASS | Dashboard branch already current", flush=True)
                return head, main_before, False
        # Git data API creates a branch-only tree. A first deployment uses a root
        # commit; subsequent deployments use the existing branch head as parent.
        tree = [{"path": n, "mode": "100644", "type": "blob", "content": b.decode("utf-8")} for n,b in desired.items()]
        _, t = self.call("POST", "/git/trees", {"tree":tree}, allowed=(201,))
        check({x["path"]:x["sha"] for x in t["tree"]} == wanted, "Staged Git tree exactly matches reviewed public files")
        _, commit = self.call("POST", "/git/commits", {"message":"Publish verified QuantResearch AI research dashboard",
            "tree":t["sha"], "parents":[head] if head else []}, allowed=(201,))
        cid = commit["sha"]
        check(self.contents(cid) == wanted, "New commit contains only the approved files")
        if head:
            check(self.ref(BRANCH) == head, "No concurrent deployment branch change")
            self.call("PATCH", "/git/refs/heads/" + BRANCH, {"sha":cid, "force":False})
        else:
            self.call("POST", "/git/refs", {"ref":"refs/heads/" + BRANCH, "sha":cid}, allowed=(201,))
        check(self.ref(BRANCH) == cid and self.contents(cid) == wanted, "Remote deployment commit confirmed")
        check(self.ref(repo["default_branch"]) == main_before, "Original research default branch unchanged")
        return cid, main_before, True


def verify_public(files, timeout=90):
    # Anonymous verification: no token is sent to the public site.
    # Fetch all four runtime files and require exact SHA256 equality.
    deadline = time.monotonic() + timeout
    last = {}
    while True:
        last = {}
        try:
            for name in ["index.html", "snapshot.json", "styles.css", "dashboard.js"]:
                url = PUBLIC + ("" if name == "index.html" else name)
                status, body = http("GET", url + "?" + urlencode({"v":digest(files[name])[:16]}), timeout=12,
                                    headers={"Cache-Control":"no-cache", "User-Agent":"QuantResearchAI-deployment-check/1.0"})
                last[name] = {"http_status":status, "match":status == 200 and digest(body) == digest(files[name])}
                if not last[name]["match"]:
                    break
            if len(last) == 4 and all(x["match"] for x in last.values()):
                return True, last
        except (URLError, TimeoutError, OSError):
            last["network"] = {"match":False}
        if time.monotonic() >= deadline:
            return False, last
        print("WAIT | GitHub Pages build or exact content verification pending", flush=True)
        time.sleep(8)


def install():
    o = out()
    s = P/"source/D3_publish.py"
    preserve(s, Path(__file__).read_bytes())
    policy = {"repository":f"{OWNER}/{REPO}", "branch":BRANCH, "source_path":"/", "initial_bundle_sha256":D2_INITIAL,
              "d2_exporter_sha256":D2_SOURCE, "d2_runner_sha256":D2_DAILY, "publisher_sha256":sha(s),
              "public_files":sorted(FILES | {MARKER}), "no_force_push":True, "automatic_backend":False}
    preserve(o/"deployment_policy.json", json.dumps(policy, indent=2).encode())
    wrapper = (
        "from pathlib import Path\nimport hashlib, runpy\n"
        "P=Path('/content/drive/MyDrive/QuantResearch_AI_V2_Persistent/source')\n"
        f"for name, expected in [('D2_daily.py',{D2_DAILY!r}),('D3_publish.py',{sha(s)!r})]:\n"
        "    p=P/name\n    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, name+' checksum mismatch'\n"
        "    _=runpy.run_path(str(p),run_name='__main__')\n"
    ).encode()
    compile(wrapper, "D3_daily.py", "exec")
    preserve(P/"source/D3_daily.py", wrapper)


def run():
    t = time.time()
    print("="*70 + "\nD3 | FREE GITHUB PAGES DEPLOYMENT\n" + "="*70, flush=True)
    files, snap, bundle_hash = load_bundle()
    install()
    host = out()/"D3_latest_summary.json"
    previous = read(host) if host.exists() else {}
    print("\nPUBLIC DEPLOYMENT PREVIEW", flush=True)
    for n,b in files.items():
        print(f"  {n}: {len(b):,} bytes", flush=True)
    print("Target:", f"https://github.com/{OWNER}/{REPO}/tree/{BRANCH}", flush=True)
    print("Expected public URL:", PUBLIC, flush=True)
    print("Only the verified static site is published; no training, models, raw prices, or private paths.", flush=True)
    mode = input("Type PUBLISH to commit these files, VERIFY to check an existing deployment, or Enter to stop: ").strip().upper()
    if mode not in {"PUBLISH", "VERIFY"}:
        print("STOP | No repository changes.", flush=True)
        return
    cid = None
    main = None
    pushed = False
    if mode == "PUBLISH":
        token = getpass.getpass("GitHub token (hidden; repository Contents write): ").strip()
        if not token:
            print("STOP | No token supplied.", flush=True)
            return
        git = GitHub(token)
        del token
        try:
            cid, main, pushed = git.push(files)
        finally:
            git.close()
        # Save remote commit receipt before checking asynchronous hosting.
        save(host, {"phase":"D3_DEPLOYMENT","execution_status":"BRANCH_PUBLISHED",
             "commit":cid,"main_commit":main,"branch":BRANCH,"bundle_sha256":bundle_hash,
             "github_push_performed":pushed,"site_hosted":False,"public_url":PUBLIC,
             "decision":"AWAITING_PAGES_BUILD_OR_SETTINGS"})
        print("\nIf Pages is not enabled, open:", SETTINGS, flush=True)
        print("Build and deployment → Deploy from a branch → gh-pages → /(root) → Save.", flush=True)
    elif previous.get("bundle_sha256") == bundle_hash:
        cid, main = previous.get("commit"), previous.get("main_commit")
    ready, verification = verify_public(files, timeout=75 if mode=="PUBLISH" else 60)
    summary = {"phase":"D3_DEPLOYMENT", "execution_status":"COMPLETE" if ready else "PUBLICATION_PENDING",
        "decision":"PUBLIC_DASHBOARD_VERIFIED" if ready else "PAGES_ENABLE_OR_BUILD_PENDING",
        "public_url":PUBLIC, "settings_url":SETTINGS, "branch":BRANCH, "commit":cid, "main_commit":main,
        "bundle_sha256":bundle_hash, "public_asset_verification":verification,
        "github_push_performed":pushed, "site_hosted":ready, "public_snapshot_verified":ready,
        "data_as_of":snap["data_as_of"], "provider_coverage":snap["coverage"]["provider"],
        "registered_v1_dates":snap["prospective"]["v1_dates"], "paper_fills":snap["paper"]["fills"],
        "backend_mode":"PRIVATE_MANUAL_COLAB_VERIFIED_EXPORT", "unattended_backend_verified":False,
        "daily_runner":str(P/"source/D3_daily.py"), "daily_runner_sha256":sha(P/"source/D3_daily.py"),
        "credentials_saved":False, "raw_data_copied":False, "model_weights_copied":False,
        "new_training":False,"real_money_orders":0,"cost_inr":0,"execution_seconds":round(time.time()-t,2)}
    save(host, summary)
    tag = datetime.now(IST).strftime("%Y%m%d_%H%M%S_%f")
    save(out()/"receipts"/f"D3_{tag}.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if ready:
        print("STATUS: D3 COMPLETE | PUBLIC DASHBOARD VERIFIED", flush=True)
        print("Open the URL in a normal browser to inspect the visual layout before recording.", flush=True)
    else:
        print("STATUS: PUBLICATION PENDING | ENABLE PAGES OR WAIT, THEN RUN VERIFY", flush=True)
        print("Do NOT re-publish unnecessarily. Rerun this script and select VERIFY.", flush=True)


if __name__ == "__main__":
    run()
