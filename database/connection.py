
from pathlib import Path
import json
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_DIR = PROJECT_ROOT / "database"

with open(
    PROJECT_ROOT / "config/settings.json",
    encoding="utf-8"
) as file:
    CONFIG = json.load(file)

DB_PATH = PROJECT_ROOT / CONFIG["database_path"]
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

SCHEMA_FILES = [
    SCHEMA_PATH,
    DATABASE_DIR / "calendar.sql",
    DATABASE_DIR / "anomaly_schema.sql"
]

ANOMALY_SEED_PATH = DATABASE_DIR / "anomaly_seeds.sql"


def get_connection(read_only=False, db_path=None):

    path = Path(db_path) if db_path is not None else DB_PATH

    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)

    return duckdb.connect(
        str(path),
        read_only=read_only,
        config={
            "threads": 2,
            "memory_limit": "256MB"
        }
    )


def initialize_database(db_path=None):

    with get_connection(db_path=db_path) as con:

        con.execute("BEGIN TRANSACTION")

        try:
            for path in SCHEMA_FILES:
                con.execute(
                    path.read_text(encoding="utf-8")
                )

            con.execute("COMMIT")

        except Exception:
            con.execute("ROLLBACK")
            raise


def seed_return_anomalies(db_path=None):

    required_tickers = {
        "TMPV.NS",
        "TRENT.NS",
        "ADANIENT.NS",
        "ADANIPORTS.NS"
    }

    with get_connection(db_path=db_path) as con:

        con.execute("BEGIN TRANSACTION")

        try:

            available = {
                row[0] for row in con.execute(
                    "SELECT ticker FROM instruments"
                ).fetchall()
            }

            missing = required_tickers - available

            if missing:
                con.execute("ROLLBACK")

                return {
                    "status": "DEFERRED",
                    "missing_tickers": sorted(missing)
                }

            con.execute(
                ANOMALY_SEED_PATH.read_text(
                    encoding="utf-8"
                )
            )

            count = con.execute(
                "SELECT COUNT(*) FROM return_anomalies"
            ).fetchone()[0]

            con.execute("COMMIT")

            return {
                "status": "SUCCESS",
                "anomaly_records": count
            }

        except Exception:
            con.execute("ROLLBACK")
            raise


def execute_query(query, parameters=None, db_path=None):

    with get_connection(
        read_only=True,
        db_path=db_path
    ) as con:

        return con.execute(
            query,
            parameters if parameters is not None else []
        ).fetchdf()


def get_database_status(db_path=None):

    with get_connection(
        read_only=True,
        db_path=db_path
    ) as con:

        objects = con.execute("""
            SELECT table_name, table_type
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_name
        """).fetchall()

        results = {}

        for name, object_type in objects:

            safe_name = name.replace('"', '""')

            count = con.execute(
                f'SELECT COUNT(*) FROM "{safe_name}"'
            ).fetchone()[0]

            results[name] = count

        return results


# Phase 2.7 analytical view migrations

for _migration_name in (
    "research_views.sql",
    "canonical_views.sql"
):

    _migration_path = DATABASE_DIR / _migration_name

    if _migration_path not in SCHEMA_FILES:

        SCHEMA_FILES.append(_migration_path)
