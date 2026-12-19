import time
import json
import hashlib
import requests
import duckdb
import shutil
import io
import gc

import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

START = time.time()

ROOT = Path("/content/quantresearch-ai")
DB = ROOT / "database/quantresearch.duckdb"

OUT = ROOT / "reports/performance_recovery_v2/PR1"

BASE = ROOT / "data/financial_intelligence_v2"
PILOT = BASE / "pilot"
EXPANDED = BASE / "historical"

ANN_DIR = EXPANDED / "announcements"
DEL_DIR = EXPANDED / "delivery"

for directory in [OUT, ANN_DIR, DEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MODEL = (
    ROOT / "reports/performance_recovery/R4/"
    "models/R4_frozen_20d_champion.joblib"
)

checks = []

def check(condition, message):
    if not condition:
        raise AssertionError(message)

    checks.append(message)
    print("PASS |", message, flush=True)

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

db_hash = sha256(DB)
model_hash = sha256(MODEL)

previous = json.loads(
    (OUT / "pr1_block2_summary.json").read_text()
)

check(
    previous["announcement_pilot_feasible"],
    "Corporate announcement pilot passed"
)

check(
    previous["delivery_pilot_feasible"],
    "Delivery data pilot passed"
)

print("=" * 70)
print("QUANTRESEARCH AI V2 | PR1 BLOCK 3")
print("HISTORICAL FINANCIAL INTELLIGENCE")
print("=" * 70)

# ==========================================================
# 1. Acquisition configuration
# ==========================================================

NOW = datetime.now(
    ZoneInfo("Asia/Kolkata")
)

ANN_START = pd.Timestamp("2021-07-05")
DEL_START = pd.Timestamp("2020-07-06")

END = min(
    pd.Timestamp("2026-12-16"),
    pd.Timestamp(NOW.date()) - pd.Timedelta(days=1)
)

# Bounded requests per execution.
# Rerun this same cell to resume unfinished acquisition.

MAX_NEW_REQUESTS = 150
MAX_RESPONSE_BYTES = 12 * 1024**2
MAX_LOCAL_CACHE_GB = 1.5
REQUEST_DELAY = 1.0

HEADERS = {
    "User-Agent": (
        "QuantResearchAI/2.0 "
        "(Academic financial research)"
    ),
    "Accept": "*/*"
}

universe = pd.read_csv(
    ROOT / "reports/historical_data_validation/"
    "equity_quality_summary.csv"
)["ticker"].dropna().unique()

symbols = {
    str(t).removesuffix(".NS").upper()
    for t in universe
}

check(
    len(symbols) == 255,
    "Existing research universe preserved"
)

con = duckdb.connect(
    str(DB),
    read_only=True
)

recent_calendar = con.execute("""
    SELECT DISTINCT trade_date
    FROM benchmark_prices
    ORDER BY trade_date
""").fetchdf()

con.close()

historical_calendar = pd.read_parquet(
    ROOT / "data/historical_expansion_validated/"
    "benchmark.parquet",
    columns=["trade_date"]
)

calendar = pd.DatetimeIndex(
    pd.to_datetime(
        pd.concat([
            historical_calendar["trade_date"],
            recent_calendar["trade_date"]
        ])
    ).drop_duplicates().sort_values()
)

calendar = calendar[calendar <= END]

# ==========================================================
# 2. Freeze V2 research protocol before feature testing
# ==========================================================

protocol_path = OUT / "v2_research_protocol.json"

protocol = {
    "version": "2.0",
    "announcement_start": str(ANN_START.date()),
    "delivery_start": str(DEL_START.date()),
    "acquisition_end": str(END.date()),

    "development_start": "2022-01-01",
    "development_end": "2023-12-31",

    "validation_start": "2024-01-01",
    "validation_end": "2025-12-12",

    "temporal_reassessment_start": "2025-12-15",
    "temporal_reassessment_end": str(END.date()),

    "prospective_validation": (
        "Starts after final V2 model registration"
    ),

    "prediction_horizon": 20,

    "label_purging_required": True,
    "historical_periods_fully_independent": False,
    "historical_universe_bias_resolved": False,

    "announcement_availability_rule": (
        "First exchange trading session strictly "
        "after dissemination calendar date"
    ),

    "delivery_availability_rule": (
        "First exchange trading session strictly "
        "after delivery observation date"
    ),

    "delivery_publication_timestamp_verified": False,

    "fundamentals_without_verified_release_date": (
        "EXCLUDED"
    ),

    "existing_v1_model_preserved": True,
    "existing_v1_paper_trading_preserved": True,

    "new_data_must_demonstrate_incremental_alpha": True
}

if not protocol_path.exists():

    protocol_path.write_text(
        json.dumps(protocol, indent=2)
    )

else:

    protocol = json.loads(
        protocol_path.read_text()
    )

    check(
        protocol["prediction_horizon"] == 20,
        "Existing V2 research protocol retained"
    )

print("\nV2 RESEARCH PROTOCOL")

print(json.dumps(protocol, indent=2))

# ==========================================================
# 3. Reusable acquisition utilities
# ==========================================================

def fetch_payload(url, params=None):

    with requests.get(
        url,
        params=params,
        headers=HEADERS,
        timeout=(8, 20),
        stream=True
    ) as response:

        if response.status_code != 200:

            raise RuntimeError(
                f"HTTP {response.status_code}"
            )

        chunks = []
        total = 0

        for chunk in response.iter_content(65536):

            total += len(chunk)

            if total > MAX_RESPONSE_BYTES:

                raise RuntimeError(
                    "Response size limit exceeded"
                )

            chunks.append(chunk)

        payload = b"".join(chunks)

    if payload.lstrip().lower().startswith(
        (b"<html", b"<!doctype html")
    ):

        raise RuntimeError(
            "HTML returned instead of data"
        )

    return payload


def numeric(series):

    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce"
    )


def next_session(dates):

    dates = pd.to_datetime(
        dates
    ).to_numpy(dtype="datetime64[ns]")

    positions = calendar.searchsorted(
        dates,
        side="right"
    )

    output = np.full(
        len(dates),
        np.datetime64("NaT"),
        dtype="datetime64[ns]"
    )

    valid = (
        ~np.isnat(dates)
        & (positions < len(calendar))
    )

    output[valid] = (
        calendar.to_numpy()[positions[valid]]
    )

    return output


def verified_read(path):

    metadata_path = path.with_suffix(".json")

    if not path.exists():
        return None

    if not metadata_path.exists():

        raise RuntimeError(
            f"Missing metadata: {path.name}"
        )

    metadata = json.loads(
        metadata_path.read_text()
    )

    if metadata["sha256"] != sha256(path):

        raise RuntimeError(
            f"Hash mismatch: {path.name}"
        )

    return pd.read_parquet(path)


def write_verified(df, path, metadata):

    temporary = path.with_suffix(
        ".tmp.parquet"
    )

    df.to_parquet(
        temporary,
        index=False,
        compression="zstd"
    )

    temporary.replace(path)

    metadata = {
        **metadata,
        "rows": len(df),
        "sha256": sha256(path),
        "retrieved_at": NOW.isoformat()
    }

    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2)
    )


# ==========================================================
# 4. Announcement normalization
# ==========================================================

def normalize_announcements(raw, start, end):

    required = {
        "symbol",
        "seq_id",
        "exchdisstime",
        "desc",
        "attchmntText"
    }

    if not required.issubset(raw.columns):

        raise ValueError(
            "Announcement schema incomplete"
        )

    raw = raw.copy()

    timestamps = pd.to_datetime(
        raw["exchdisstime"],
        format="%d-%b-%Y %H:%M:%S",
        errors="coerce"
    )

    local_dates = timestamps.dt.normalize()

    valid = (
        timestamps.notna()
        & raw["symbol"].notna()
        & raw["seq_id"].notna()
        & local_dates.between(start, end)
    )

    raw = raw.loc[valid].copy()

    timestamps = timestamps.loc[valid]

    result = pd.DataFrame({
        "symbol": (
            raw["symbol"].astype(str)
            .str.strip().str.upper()
        ),

        "seq_id": raw["seq_id"].astype(str),

        "disseminated_at": (
            timestamps.dt.tz_localize(
                "Asia/Kolkata"
            )
        ),

        "event_category": (
            raw["desc"].fillna("UNKNOWN")
            .astype(str).str.strip()
        ),

        "announcement_text": (
            raw["attchmntText"].fillna("")
            .astype(str).str.strip()
        ),

        "isin": (
            raw["sm_isin"].fillna("")
            .astype(str).str.strip().str.upper()
            if "sm_isin" in raw
            else ""
        ),

        "attachment_url": (
            raw["attchmntFile"].fillna("")
            .astype(str)
            if "attchmntFile" in raw
            else ""
        )
    })

    result["event_date"] = (
        result["disseminated_at"]
        .dt.tz_localize(None)
        .dt.normalize()
    )

    result["available_session"] = next_session(
        result["event_date"]
    )

    result["in_existing_universe"] = (
        result["symbol"].isin(symbols)
    )

    result["has_text"] = (
        result["announcement_text"]
        .str.len().gt(0)
    )

    result = result.drop_duplicates(
        ["symbol", "seq_id"]
    )

    if result.empty:

        raise ValueError(
            "No valid dated announcements"
        )

    return result.reset_index(drop=True)


# ==========================================================
# 5. Delivery normalization
# ==========================================================

def normalize_delivery(raw, date):

    raw = raw.copy()

    raw.columns = (
        raw.columns.astype(str).str.strip()
    )

    required = {
        "SYMBOL",
        "SERIES",
        "DATE1",
        "TTL_TRD_QNTY",
        "DELIV_QTY",
        "DELIV_PER",
        "NO_OF_TRADES",
        "TURNOVER_LACS"
    }

    if not required.issubset(raw.columns):

        raise ValueError(
            "Delivery schema incomplete"
        )

    result = pd.DataFrame({

        "symbol": (
            raw["SYMBOL"].astype(str)
            .str.strip().str.upper()
        ),

        "series": (
            raw["SERIES"].astype(str)
            .str.strip().str.upper()
        ),

        "trade_date": pd.to_datetime(
            raw["DATE1"].astype(str).str.strip(),
            format="%d-%b-%Y",
            errors="coerce"
        ),

        "traded_quantity": numeric(
            raw["TTL_TRD_QNTY"]
        ),

        "delivery_quantity": numeric(
            raw["DELIV_QTY"]
        ),

        "delivery_percentage": numeric(
            raw["DELIV_PER"]
        ),

        "number_of_trades": numeric(
            raw["NO_OF_TRADES"]
        ),

        "turnover_lacs": numeric(
            raw["TURNOVER_LACS"]
        )
    })

    calculated = (
        100 * result["delivery_quantity"]
        / result["traded_quantity"].replace(
            0, np.nan
        )
    )

    valid = (
        result["series"].eq("EQ")
        & result["trade_date"].eq(date)
        & result["traded_quantity"].gt(0)
        & result["delivery_quantity"].ge(0)
        & result["delivery_quantity"].le(
            result["traded_quantity"]
        )
        & result["delivery_percentage"].between(
            0, 100
        )
        & result["number_of_trades"].gt(0)
        & (
            calculated
            - result["delivery_percentage"]
        ).abs().le(0.15)
    )

    result = result.loc[valid].copy()

    result["available_session"] = next_session(
        result["trade_date"]
    )

    result["in_existing_universe"] = (
        result["symbol"].isin(symbols)
    )

    result = result.drop_duplicates(
        ["symbol", "trade_date"]
    )

    if result.empty:

        raise ValueError(
            "No valid delivery observations"
        )

    return result.reset_index(drop=True)


# ==========================================================
# 6. Reuse previously acquired pilot datasets
# ==========================================================

pilot_audit = pd.read_csv(
    OUT / "pr1_acquisition_audit.csv"
)

pilot_success = pilot_audit.loc[
    pilot_audit["status"].isin([
        "ACQUIRED", "CACHED"
    ])
]

reused = 0

for _, row in pilot_success.iterrows():

    if row["category"] not in [
        "announcements", "delivery"
    ]:
        continue

    source = Path(row["path"])

    raw = verified_read(source)

    if raw is None:
        continue

    start = pd.Timestamp(row["start"])
    end = pd.Timestamp(row["end"])

    if row["category"] == "announcements":

        # Reuse pilot windows as supplemental data.
        # Overlapping windows are deduplicated later.

        destination = (
            ANN_DIR / f"pilot_{row['key']}.parquet"
        )

        if destination.exists():
            continue

        normalized = normalize_announcements(
            raw, start, end
        )

    else:

        destination = (
            DEL_DIR / f"delivery_{start:%Y%m%d}.parquet"
        )

        if destination.exists():
            continue

        normalized = normalize_delivery(
            raw, start
        )

    write_verified(
        normalized,
        destination,
        {
            "source": "verified_PR1_pilot",
            "start": str(start.date()),
            "end": str(end.date())
        }
    )

    reused += 1

print("\nPILOT DATASETS REUSED:", reused)

# ==========================================================
# 7. Historical acquisition schedule
# ==========================================================

jobs = []

# Weekly announcement windows

start = ANN_START

while start <= END:

    end = min(
        start + pd.Timedelta(days=6),
        END
    )

    jobs.append({
        "category": "announcements",
        "start": start,
        "end": end,
        "path": (
            ANN_DIR /
            f"ann_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
        )
    })

    start = end + pd.Timedelta(days=1)

# Daily delivery observations

for date in calendar[calendar >= DEL_START]:

    jobs.append({
        "category": "delivery",
        "start": date,
        "end": date,
        "path": (
            DEL_DIR /
            f"delivery_{date:%Y%m%d}.parquet"
        )
    })

# Interleave sources and prioritize development history.

jobs.sort(
    key=lambda job: (
        job["start"],
        job["category"]
    )
)

# ==========================================================
# 8. Resumable acquisition ledger
# ==========================================================

ledger_path = OUT / "pr1_expansion_ledger.csv"

if ledger_path.exists():

    ledger = pd.read_csv(
        ledger_path
    ).to_dict("records")

else:

    ledger = []

previous_failures = {
    str(row["key"]): row
    for row in ledger
    if row.get("status") == "FAILED"
}

new_requests = 0
successful_requests = 0
failed_requests = 0

session_failures = 0
halt_reason = None

print("\nTOTAL PLANNED DATASETS:", len(jobs))

for job in jobs:

    path = job["path"]
    key = path.stem

    if path.exists():

        # Existing files are verified in the
        # consolidation stage.

        continue

    # Do not repeatedly retry failed requests.
    # Failures remain explicit coverage gaps.

    if key in previous_failures:
        continue

    if new_requests >= MAX_NEW_REQUESTS:

        halt_reason = "REQUEST_BUDGET_REACHED"
        break

    if session_failures >= 5:

        halt_reason = "CONSECUTIVE_FAILURE_LIMIT"
        break

    cache_bytes = sum(
        p.stat().st_size
        for p in EXPANDED.rglob("*")
        if p.is_file()
    )

    if cache_bytes >= MAX_LOCAL_CACHE_GB * 1024**3:

        halt_reason = "LOCAL_STORAGE_BUDGET_REACHED"
        break

    if shutil.disk_usage("/content").free < 5 * 1024**3:

        halt_reason = "INSUFFICIENT_LOCAL_STORAGE"
        break

    new_requests += 1

    record = {
        "key": key,
        "category": job["category"],
        "start": str(job["start"].date()),
        "end": str(job["end"].date()),
        "status": "FAILED",
        "rows": 0,
        "matched_rows": 0,
        "error": None
    }

    try:

        if job["category"] == "announcements":

            url = (
                "https://www.nseindia.com/api/"
                "corporate-announcements"
            )

            params = {
                "index": "equities",
                "from_date": (
                    job["start"].strftime("%d-%m-%Y")
                ),
                "to_date": (
                    job["end"].strftime("%d-%m-%Y")
                )
            }

            payload = fetch_payload(
                url, params
            )

            obj = json.loads(payload)

            if isinstance(obj, list):

                raw = pd.DataFrame(obj)

            elif isinstance(obj, dict):

                candidates = [
                    v for v in obj.values()
                    if isinstance(v, list)
                    and v
                    and isinstance(v[0], dict)
                ]

                raw = (
                    pd.DataFrame(candidates[0])
                    if candidates
                    else pd.DataFrame()
                )

            else:

                raw = pd.DataFrame()

            normalized = normalize_announcements(
                raw,
                job["start"],
                job["end"]
            )

        else:

            date = job["start"]

            url = (
                "https://archives.nseindia.com/"
                "products/content/"
                f"sec_bhavdata_full_{date:%d%m%Y}.csv"
            )

            params = None

            payload = fetch_payload(url)

            raw = pd.read_csv(
                io.BytesIO(payload)
            )

            normalized = normalize_delivery(
                raw, date
            )

        write_verified(
            normalized,
            path,
            {
                "source_url": url,
                "params": params,
                "start": record["start"],
                "end": record["end"]
            }
        )

        record["status"] = "ACQUIRED"
        record["rows"] = len(normalized)

        record["matched_rows"] = int(
            normalized["in_existing_universe"].sum()
        )

        successful_requests += 1
        session_failures = 0

    except Exception as error:

        record["error"] = str(error)[:300]

        failed_requests += 1
        session_failures += 1

        # Respect access restrictions and rate limits.
        # No bypass or repeated aggressive requests.

        if any(
            code in record["error"]
            for code in ["HTTP 403", "HTTP 429"]
        ):

            halt_reason = "ACCESS_OR_RATE_RESTRICTION"

    ledger.append(record)

    # Persist progress after every request.

    pd.DataFrame(ledger).to_csv(
        ledger_path,
        index=False
    )

    print(
        f"{new_requests}/{MAX_NEW_REQUESTS}",
        key,
        "|", record["status"],
        "| Rows:", record["rows"],
        "| Matched:", record["matched_rows"],
        "|", record["error"] or "",
        flush=True
    )

    if halt_reason == "ACCESS_OR_RATE_RESTRICTION":
        break

    time.sleep(REQUEST_DELAY)

print("\nACQUISITION CHECKPOINT")

print("New requests:", new_requests)
print("Successful:", successful_requests)
print("Failed:", failed_requests)
print("Stop reason:", halt_reason or "SCHEDULE_EXHAUSTED")

# ==========================================================
# 9. Verified historical data consolidation
# ==========================================================

def consolidate(directory, keys):

    frames = []

    for path in sorted(
        directory.glob("*.parquet")
    ):

        if ".tmp." in path.name:
            continue

        frame = verified_read(path)

        if frame is not None:

            frames.append(
                frame.loc[
                    frame["in_existing_universe"]
                ].copy()
            )

    if not frames:

        return pd.DataFrame()

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    return combined.drop_duplicates(
        keys
    ).reset_index(drop=True)


ann = consolidate(
    ANN_DIR,
    ["symbol", "seq_id"]
)

delivery = consolidate(
    DEL_DIR,
    ["symbol", "trade_date"]
)

check(
    not ann.empty,
    "Verified announcement data available"
)

check(
    not delivery.empty,
    "Verified delivery data available"
)

# Recalculate availability using the current
# known exchange calendar.

ann["available_session"] = next_session(
    ann["event_date"]
)

delivery["available_session"] = next_session(
    delivery["trade_date"]
)

# Preserve unresolved latest events for future
# live inference rather than discarding them.

pending_ann = ann.loc[
    ann["available_session"].isna()
].copy()

pending_delivery = delivery.loc[
    delivery["available_session"].isna()
].copy()

ann_ready = ann.loc[
    ann["available_session"].notna()
].copy()

delivery_ready = delivery.loc[
    delivery["available_session"].notna()
].copy()

check(
    (
        ann_ready["available_session"]
        > ann_ready["event_date"]
    ).all(),
    "Announcement availability strictly after event date"
)

check(
    (
        delivery_ready["available_session"]
        > delivery_ready["trade_date"]
    ).all(),
    "Delivery availability strictly after observation date"
)

check(
    not ann.duplicated(
        ["symbol", "seq_id"]
    ).any(),
    "Unique announcement identifiers"
)

check(
    not delivery.duplicated(
        ["symbol", "trade_date"]
    ).any(),
    "Unique delivery observations"
)

# ==========================================================
# 10. Historical coverage and identity diagnostics
# ==========================================================

ann_coverage = (
    ann.groupby(
        ann["event_date"].dt.year
    )
    .agg(
        events=("seq_id", "count"),
        securities=("symbol", "nunique"),
        observed_dates=("event_date", "nunique")
    )
    .reset_index()
    .rename(columns={"event_date": "year"})
)

delivery_coverage = (
    delivery.groupby(
        delivery["trade_date"].dt.year
    )
    .agg(
        observations=("symbol", "count"),
        securities=("symbol", "nunique"),
        observed_sessions=("trade_date", "nunique")
    )
    .reset_index()
    .rename(columns={"trade_date": "year"})
)

expected_sessions = (
    pd.DataFrame({
        "year": calendar[
            calendar >= DEL_START
        ].year
    })
    .groupby("year")
    .size()
    .reset_index(name="expected_sessions")
)

delivery_coverage = delivery_coverage.merge(
    expected_sessions,
    on="year",
    how="left"
)

delivery_coverage["session_coverage"] = (
    delivery_coverage["observed_sessions"]
    / delivery_coverage["expected_sessions"]
)

print("\nANNOUNCEMENT YEARLY COVERAGE")
print(ann_coverage.to_string(index=False))

print("\nDELIVERY YEARLY COVERAGE")
print(delivery_coverage.to_string(index=False))

ann_coverage.to_csv(
    OUT / "expanded_announcement_coverage.csv",
    index=False
)

delivery_coverage.to_csv(
    OUT / "expanded_delivery_coverage.csv",
    index=False
)

# Reuse previously acquired exchange security master.

security_path = OUT / "pr1_security_identity_pilot.csv"

security = pd.read_csv(security_path)

ann_identity = ann.loc[
    ann["isin"].str.fullmatch(
        r"[A-Z]{2}[A-Z0-9]{9}[0-9]",
        na=False
    ),
    ["symbol", "isin", "event_date"]
].copy()

ann_identity = (
    ann_identity.groupby(["symbol", "isin"])
    .agg(
        first_announcement=("event_date", "min"),
        last_announcement=("event_date", "max")
    )
    .reset_index()
)

identity = security.merge(
    ann_identity,
    on=["symbol", "isin"],
    how="outer"
)

identity["identity_status"] = np.where(
    identity["first_observed"].notna()
    & identity["first_announcement"].notna(),
    "OBSERVED_IN_BOTH_SOURCES",
    "SINGLE_SOURCE_OBSERVATION"
)

identity.to_csv(
    OUT / "expanded_security_identity.csv",
    index=False
)

# ==========================================================
# 11. Earnings and financial-result intelligence
# ==========================================================

earnings_mask = (
    ann["event_category"].str.contains(
        r"financial result|earnings|quarterly result",
        case=False,
        regex=True,
        na=False
    )
    |
    ann["announcement_text"].str.contains(
        r"financial results|quarterly results",
        case=False,
        regex=True,
        na=False
    )
)

earnings = ann.loc[
    earnings_mask
].copy()

earnings["accounting_values_extracted"] = False

earnings["fundamental_status"] = (
    "CANDIDATE_DOCUMENT_REQUIRES_EXTRACTION"
)

# These are timestamped document candidates.
# They are NOT verified accounting statements.

earnings.to_parquet(
    OUT / "expanded_earnings_document_queue.parquet",
    index=False,
    compression="zstd"
)

# ==========================================================
# 12. Point-in-time feature staging
# ==========================================================

ann_ready["category_normalized"] = (
    ann_ready["event_category"]
    .str.lower()
    .str.strip()
)

ann_ready["is_earnings_event"] = (
    ann_ready["category_normalized"].str.contains(
        r"financial result|earnings|quarterly result",
        regex=True,
        na=False
    )
    |
    ann_ready["announcement_text"].str.contains(
        r"financial results|quarterly results",
        case=False,
        regex=True,
        na=False
    )
)

ann_ready["is_credit_rating"] = (
    ann_ready["category_normalized"]
    .str.contains("credit rating", na=False)
)

ann_ready["is_acquisition"] = (
    ann_ready["category_normalized"]
    .str.contains("acquisition", na=False)
)

ann_ready["is_management_change"] = (
    ann_ready["category_normalized"]
    .str.contains(
        r"management|director",
        regex=True,
        na=False
    )
)

announcement_daily = (
    ann_ready.groupby(
        ["symbol", "available_session"]
    )
    .agg(
        announcement_count=("seq_id", "count"),
        earnings_event_count=(
            "is_earnings_event", "sum"
        ),
        credit_rating_event_count=(
            "is_credit_rating", "sum"
        ),
        acquisition_event_count=(
            "is_acquisition", "sum"
        ),
        management_event_count=(
            "is_management_change", "sum"
        )
    )
    .reset_index()
)

# Missing announcement rows are NOT automatically
# interpreted as zero events. Source coverage
# must first be established.

delivery_ready["average_trade_quantity"] = (
    delivery_ready["traded_quantity"]
    / delivery_ready["number_of_trades"]
)

delivery_ready["delivery_turnover_proxy"] = (
    delivery_ready["turnover_lacs"]
    * delivery_ready["delivery_percentage"]
    / 100
)

# Delivery turnover is a proxy, not actual
# institution-specific capital flow.

# ==========================================================
# 13. Save research staging artifacts
# ==========================================================

datasets = {
    "historical_announcements.parquet": ann,
    "historical_delivery.parquet": delivery,
    "announcement_daily_staging.parquet":
        announcement_daily,
    "delivery_daily_staging.parquet":
        delivery_ready,
    "pending_live_announcements.parquet":
        pending_ann,
    "pending_live_delivery.parquet":
        pending_delivery
}

for filename, frame in datasets.items():

    write_verified(
        frame,
        OUT / filename,
        {
            "stage": "PR1_BLOCK3",
            "research_ready": False,
            "source": "validated_acquisition_cache"
        }
    )

# ==========================================================
# 14. Acquisition completeness
# ==========================================================

scheduled = pd.DataFrame([
    {
        "category": job["category"],
        "key": job["path"].stem,
        "start": str(job["start"].date()),
        "end": str(job["end"].date()),
        "available": job["path"].exists()
    }
    for job in jobs
])

scheduled.to_csv(
    OUT / "historical_acquisition_schedule.csv",
    index=False
)

schedule_summary = (
    scheduled.groupby("category")
    .agg(
        planned=("key", "count"),
        acquired=("available", "sum")
    )
    .reset_index()
)

schedule_summary["completion"] = (
    schedule_summary["acquired"]
    / schedule_summary["planned"]
)

print("\nHISTORICAL ACQUISITION PROGRESS")

print(
    schedule_summary.to_string(index=False)
)

ledger_df = pd.DataFrame(ledger)

failed_keys = (
    set(
        ledger_df.loc[
            ledger_df["status"].eq("FAILED"),
            "key"
        ]
    )
    if not ledger_df.empty
    else set()
)

remaining = int(
    (
        ~scheduled["available"]
        & ~scheduled["key"].isin(failed_keys)
    ).sum()
)

# ==========================================================
# 15. Development coverage assessment
# ==========================================================

dev_start = pd.Timestamp(
    protocol["development_start"]
)

dev_end = pd.Timestamp(
    protocol["development_end"]
)

val_start = pd.Timestamp(
    protocol["validation_start"]
)

val_end = pd.Timestamp(
    protocol["validation_end"]
)

coverage_records = []

for name, start, end in [
    ("development", dev_start, dev_end),
    ("validation", val_start, val_end)
]:

    expected = calendar[
        (calendar >= start)
        & (calendar <= end)
    ]

    subset = delivery_ready.loc[
        delivery_ready["available_session"]
        .between(start, end)
    ]

    daily_counts = (
        subset.groupby("available_session")
        ["symbol"].nunique()
    )

    usable = int(
        daily_counts.ge(100).sum()
    )

    coverage_records.append({
        "split": name,
        "expected_sessions": len(expected),
        "delivery_sessions_100_stocks": usable,
        "delivery_coverage": (
            usable / len(expected)
            if len(expected) else 0
        ),
        "announcement_events": int(
            ann_ready["available_session"]
            .between(start, end).sum()
        )
    })

coverage = pd.DataFrame(
    coverage_records
)

coverage.to_csv(
    OUT / "v2_research_split_coverage.csv",
    index=False
)

print("\nV2 RESEARCH SPLIT COVERAGE")

print(coverage.to_string(index=False))

# Preliminary coverage gates.
# Publication timing, identity mapping and
# announcement completeness remain separate gates.

delivery_coverage_gate = bool(
    coverage["delivery_coverage"]
    .ge(0.90).all()
)

announcement_volume_gate = bool(
    coverage["announcement_events"]
    .ge(1000).all()
)

# ==========================================================
# 16. Final integrity checks
# ==========================================================

check(
    sha256(DB) == db_hash,
    "Original database unchanged"
)

check(
    sha256(MODEL) == model_hash,
    "Frozen V1 model unchanged"
)

check(
    delivery["delivery_percentage"]
    .between(0, 100).all(),
    "Delivery values remain valid"
)

check(
    not earnings["accounting_values_extracted"].any(),
    "Unextracted earnings not treated as fundamentals"
)

cache_mb = sum(
    p.stat().st_size
    for p in EXPANDED.rglob("*")
    if p.is_file()
) / 1024**2

decision = (
    "ACQUISITION_IN_PROGRESS"
    if remaining > 0
    else (
        "COVERAGE_GATES_PASSED_REVIEW_INTEGRITY"
        if delivery_coverage_gate
        and announcement_volume_gate
        else "COVERAGE_INSUFFICIENT_REASSESS"
    )
)

summary = {

    "phase": "PR1_BLOCK3",
    "decision": decision,

    "requests_this_run": new_requests,
    "successful_requests_this_run":
        successful_requests,
    "failed_requests_this_run":
        failed_requests,

    "planned_datasets": len(scheduled),

    "available_datasets": int(
        scheduled["available"].sum()
    ),

    "remaining_unattempted_datasets": remaining,

    "recorded_failed_datasets": len(failed_keys),

    "unique_matched_announcements": len(ann),

    "announcement_securities": int(
        ann["symbol"].nunique()
    ),

    "delivery_observations": len(delivery),

    "delivery_securities": int(
        delivery["symbol"].nunique()
    ),

    "delivery_sessions": int(
        delivery["trade_date"].nunique()
    ),

    "candidate_earnings_documents": len(earnings),

    "security_identity_pairs": len(identity),

    "identities_observed_in_both_sources": int(
        identity["identity_status"]
        .eq("OBSERVED_IN_BOTH_SOURCES").sum()
    ),

    "pending_live_announcements": len(pending_ann),
    "pending_live_delivery": len(pending_delivery),

    "delivery_coverage_gate":
        delivery_coverage_gate,

    "announcement_volume_gate":
        announcement_volume_gate,

    "announcement_completeness_verified": False,
    "delivery_publication_timestamp_verified": False,
    "point_in_time_fundamentals_verified": False,
    "historical_membership_verified": False,
    "total_return_benchmark_verified": False,
    "research_ready_new_datasets": 0,

    "local_historical_cache_mb": round(
        cache_mb, 3
    ),

    "local_free_gb": round(
        shutil.disk_usage("/content").free / 1024**3,
        3
    ),

    "original_database_modified": False,
    "frozen_model_modified": False,
    "new_models_trained": False,
    "additional_drive_backup": False,

    "checks_passed": len(checks),

    "execution_seconds": round(
        time.time() - START, 2
    ),

    "halt_reason": halt_reason
}

(OUT / "pr1_block3_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n" + "=" * 70)
print("PR1 BLOCK 3 | CHECKPOINT SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=2))

if remaining > 0:

    print(
        "\nACQUISITION INCOMPLETE."
        "\nRerun this same cell to resume."
        "\nExisting verified files will be reused."
    )

print("\nPASS | Original project preserved")
print("PASS | Frozen V1 model preserved")
print("PASS | No additional Drive backup")

gc.collect()