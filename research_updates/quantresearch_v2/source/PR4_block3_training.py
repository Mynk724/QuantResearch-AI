"""QuantResearch AI: PR4 Block 3. Run in the current mounted Colab runtime."""
import os
import sys
import json
import time
import hashlib
import shutil
import zipfile
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

PERSIST = Path("/content/drive/MyDrive/QuantResearch_AI_V2_Persistent")
ROOT = Path("/content/quantresearch-ai")
PR4 = PERSIST / "PR4"
OUT = PR4 / "Block3"
CACHE = PR4 / "market_cache_20190101_20261216"
SOURCE = PERSIST / "source" / "PR4_block3_training.py"
ENGINE = PR4 / "frozen_engine_verified.py"
MODEL = ROOT / "reports/performance_recovery/R4/models/R4_frozen_20d_champion.joblib"
DB = ROOT / "database/quantresearch.duckdb"
PR3_PROTOCOL = PERSIST / "PR3/V2_frozen_temporal_protocol.json"
EXPECTED_MODEL = "e0e16b926152d2cc991a4369b319b3220107a5c0a98600dbd1a88bdbc0ef12fd"
EXPECTED_ENGINE = "6c8858de52489bcb93f577f50b430cbb49bdcfa2a27836a9f637003f04daa59f"
EXPECTED_DB = "7ab7266ea692087b6c0a058d5342c83b9227e1fedad7e0db0e1a145dea99a464"
PERIODS = {
    "development": ("2021-01-01", "2024-12-31", 200),
    "validation": ("2025-01-01", "2025-12-12", 100),
    "recent_evaluation": ("2025-12-15", "2026-12-16", 100),
}
FOLDS = {
    "2022": ("2022-01-01", "2022-12-31"),
    "2023": ("2023-01-01", "2023-12-31"),
    "2024": ("2024-01-01", "2024-12-31"),
}
CANDIDATES = {
    "ridge_25": ("ridge", 0.25),
    "ridge_50": ("ridge", 0.50),
    "hgb_25": ("hgb", 0.25),
    "hgb_50": ("hgb", 0.50),
}
MIN_STOCKS = 50
SEED = 42
KEY = ["trade_date", "ticker"]
Y = "forward_20d_excess_return"


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)
    print("PASS |", message, flush=True)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_parquet(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    data.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def atomic_joblib(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(data, tmp, compress=3)
    os.replace(tmp, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def feature_path(period):
    return PR4 / f"PR4_features_{period}.parquet"


def label_path(period):
    return PR4 / f"PR4_labels_{period}.parquet"


def normalize_keys(frame):
    frame = frame.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame["ticker"] = frame["ticker"].astype(str).str.upper().str.strip()
    assert not frame[KEY].isna().any().any()
    assert not frame.duplicated(KEY).any(), "Duplicate stock-date keys"
    return frame


def coverage(frame, minimum=MIN_STOCKS):
    return int(frame.groupby("trade_date").size().ge(minimum).sum())


def model_for(family):
    if family == "ridge":
        return Ridge(alpha=100.0, solver="lsqr", tol=1e-6)
    if family == "hgb":
        return HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=100, max_leaf_nodes=15,
            max_depth=3, min_samples_leaf=100, l2_regularization=10.0,
            early_stopping=False, random_state=SEED
        )
    raise ValueError(family)


def finite(value):
    return float(value) if np.isfinite(value) else None


def stats(series):
    s = pd.Series(series).dropna().astype(float)
    sd = s.std(ddof=1)
    return {
        "dates": int(len(s)),
        "mean_ic": finite(s.mean()),
        "icir": finite(s.mean() / sd) if sd > 0 else None,
        "positive_frequency": finite((s > 0).mean()),
    }


def daily_ic(frame, score_columns):
    """Common sample on every date; no outcome-based feature transformation."""
    cols = ["trade_date", Y] + score_columns
    clean = frame[cols].replace([np.inf, -np.inf], np.nan).dropna()
    date_counts = clean.groupby("trade_date").size()
    clean = clean.loc[clean.trade_date.isin(date_counts[date_counts >= MIN_STOCKS].index)]
    # Vectorized within-date Pearson correlation of average ranks = Spearman.
    ranks = clean.groupby("trade_date")[[Y] + score_columns].rank(method="average")
    centered = ranks - ranks.groupby(clean.trade_date).transform("mean")
    denom_y = centered[Y].pow(2).groupby(clean.trade_date).sum()
    out = pd.DataFrame(index=denom_y.index)
    out["stocks"] = clean.groupby("trade_date").size()
    for score in score_columns:
        product = (centered[Y] * centered[score]).groupby(clean.trade_date).sum()
        denom_s = centered[score].pow(2).groupby(clean.trade_date).sum()
        out[score] = product / np.sqrt(denom_y * denom_s)
    return out.replace([np.inf, -np.inf], np.nan).dropna().reset_index()


def paired_inference(daily, v2="v2"):
    """Two-sided HAC and paired moving-block bootstrap on ordered sessions."""
    x = (daily[v2] - daily["v1"]).to_numpy(float)
    out = {"mean_delta": float(x.mean()), "hac": {}, "bootstrap": {}}
    for lag in [19, 39, 59]:
        fit = sm.OLS(x, np.ones((len(x), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": min(lag, len(x)-1)},
            use_t=True
        )
        ci = np.asarray(fit.conf_int())[0]
        out["hac"][str(lag)] = {
            "p": finite(fit.pvalues[0]), "ci_lower": finite(ci[0]),
            "ci_upper": finite(ci[1])
        }
    for length in [20, 40, 60]:
        if len(x) // length < 4:
            out["bootstrap"][str(length)] = {"status": "INSUFFICIENT_BLOCKS"}
            continue
        rng = np.random.default_rng(SEED + length)
        nblocks = int(np.ceil(len(x) / length))
        offsets = rng.integers(0, len(x)-length+1, size=(3000, nblocks))
        indices = (offsets[:, :, None] + np.arange(length)).reshape(3000, -1)[:, :len(x)]
        means = x[indices].mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        out["bootstrap"][str(length)] = {
            "status": "COMPLETE", "ci_lower": float(lo), "ci_upper": float(hi),
            "positive_fraction": float((means > 0).mean())
        }
    offsets = [x[i::20].mean() for i in range(min(20, len(x)))]
    out["nonoverlap_positive_fraction"] = float(np.mean(np.array(offsets) > 0))
    return out


def longest_contiguous(daily, calendar):
    positions = calendar.get_indexer(pd.DatetimeIndex(daily.trade_date))
    assert (positions >= 0).all(), "IC date outside benchmark calendar"
    assert np.all(np.diff(positions) > 0)
    run = np.r_[0, np.cumsum(np.diff(positions) != 1)]
    count = pd.Series(run).value_counts()
    best = count[count.eq(count.max())].index.min()
    return daily.loc[run == best].copy()


def standalone_hac(series):
    x = np.asarray(series, dtype=float)
    fit = sm.OLS(x, np.ones((len(x), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": min(19, len(x)-1)}, use_t=True
    )
    ci = np.asarray(fit.conf_int())[0]
    return {"p": finite(fit.pvalues[0]), "ci_lower": finite(ci[0]), "ci_upper": finite(ci[1])}


def infer_v1(engine, artifact, paths):
    bench = normalize_keys(pd.read_parquet(CACHE / "^NSEI.parquet"))
    check(bench.ticker.nunique() == 1, "Benchmark identifier unique")
    check(bench.trade_date.is_unique, "Benchmark calendar unique")
    bench = bench.set_index("trade_date").sort_index()
    bench = bench.loc[:PERIODS["recent_evaluation"][1]]
    bench["benchmark_adj_close"] = pd.to_numeric(bench["adjusted_close"], errors="coerce")
    check(np.isfinite(bench.benchmark_adj_close).all() and bench.benchmark_adj_close.gt(0).all(),
          "Benchmark adjusted prices valid")
    bench["benchmark_return"] = bench.benchmark_adj_close.pct_change(fill_method=None)
    calendar = bench.index
    market_return = bench["benchmark_return"].astype(float)
    required = list(dict.fromkeys(artifact["controls"] + artifact["selected_features"]))
    base_cols = [f for f in required if not f.startswith("alt_")]
    alt_cols = [f for f in required if f.startswith("alt_")]
    frames, tickers = [], set()
    for i, path in enumerate(paths, 1):
        stock = normalize_keys(pd.read_parquet(path))
        assert stock.ticker.nunique() == 1, path
        ticker = stock.ticker.iloc[0]
        assert ticker not in tickers, ticker
        tickers.add(ticker)
        stock["adj_close"] = pd.to_numeric(stock["adjusted_close"], errors="coerce")
        stock = stock.loc[stock.trade_date.le(calendar.max())]
        corrected = engine.reconstruct_eligibility(stock, calendar)
        base = engine.calculate_features(corrected, market_return)[base_cols].astype("float32")
        alt = engine.alternative_features(corrected, market_return)[alt_cols]
        features = base.join(alt)
        eligible = corrected.set_index("trade_date")["causal_eligible"]
        features = features.loc[eligible.reindex(features.index).fillna(False).astype(bool)]
        features = features.loc[PERIODS["development"][0]:].copy()
        features.index.name = "trade_date"
        features["ticker"] = ticker
        frames.append(features.reset_index())
        if i % 30 == 0 or i == len(paths):
            print(f"V1 RECONSTRUCTION | {i}/{len(paths)}", flush=True)
    check(len(tickers) == 240, "Original 240-stock cache universe preserved")
    split_tickers = set()
    for period in PERIODS:
        split_tickers.update(pd.read_parquet(feature_path(period), columns=["ticker"]).ticker.astype(str).str.strip().str.upper().unique())
    check(tickers == split_tickers, "Market cache and reconstructed feature universe identical")
    panel = pd.concat(frames, ignore_index=True)
    check(not panel.duplicated(KEY).any(), "V1 inference keys unique")
    regimes = engine.market_regimes(bench, artifact)
    pred = engine.frozen_predictions(panel, regimes, artifact)
    check(not pred.duplicated(KEY).any(), "Exact V1 prediction keys unique")
    # Rank ALL available eligible V1 predictions before any label join.
    pred = pred.loc[np.isfinite(pred.accepted_score)].copy()
    pred["v1"] = pred.groupby("trade_date").accepted_score.rank(pct=True, method="average")
    check(pred.v1.between(0, 1).all(), "V1 ranking valid")
    return pred, calendar, tickers


def signal_panel(period, pred, features):
    start, end, minimum = PERIODS[period]
    v1 = pred.loc[pred.trade_date.between(start, end)].copy()
    f = normalize_keys(pd.read_parquet(feature_path(period)))
    check(f.trade_date.between(start, end).all(), f"{period}: feature dates verified")
    assert set(features).issubset(f.columns)
    v1 = v1.merge(f[KEY + features], on=KEY, how="left", validate="one_to_one")
    vals = v1[features].replace([np.inf, -np.inf], np.nan)
    rank = vals.groupby(v1.trade_date).rank(pct=True, method="average")
    missing = vals.isna().astype("float32")
    missing.columns = [f"missing__{f}" for f in features]
    rank.columns = [f"rank__{f}" for f in features]
    # 0.5 is neutral percentile, not an imputed raw zero; keep missingness explicit.
    v1 = pd.concat([v1.drop(columns=features), rank.fillna(0.5).astype("float32"), missing], axis=1)
    v1["has_new_data"] = ~vals.isna().all(axis=1)
    check(coverage(v1) >= minimum, f"{period}: V1 signal coverage gate")
    return v1


def attach_labels(period, signals):
    start, end, minimum = PERIODS[period]
    lab = normalize_keys(pd.read_parquet(label_path(period)))
    for field in ["entry_date", "label_end_date"]:
        lab[field] = pd.to_datetime(lab[field]).dt.normalize()
    check(lab.trade_date.between(start, end).all() and
          lab.label_end_date.le(pd.Timestamp(end)).all() and
          lab.entry_date.gt(lab.trade_date).all() and
          lab.label_end_date.gt(lab.entry_date).all(),
          f"{period}: matured labels and boundary purge verified")
    matched = signals.merge(lab[KEY + [Y, "entry_date", "label_end_date"]],
                            on=KEY, how="inner", validate="one_to_one")
    matched = matched.loc[np.isfinite(matched[Y])].copy()
    enough = matched.groupby("trade_date").size()
    matched = matched.loc[matched.trade_date.isin(enough[enough >= MIN_STOCKS].index)].copy()
    check(coverage(matched) >= minimum, f"{period}: matched evaluation dates gate")
    # Targets are only created after causal feature transforms, and never used as features.
    matched["target_rank"] = matched.groupby("trade_date")[Y].rank(pct=True, method="average")
    matched["residual_target"] = matched.target_rank - matched.v1
    return matched


def fit_family(family, train, columns):
    use = train.loc[train.has_new_data]
    assert len(use) and coverage(use) >= 100, "Insufficient training coverage"
    model = model_for(family)
    # Equal total weight for each signal date, normalized to mean sample weight one.
    counts = use.groupby("trade_date").trade_date.transform("size")
    weights = 1.0 / counts.to_numpy(float)
    weights /= weights.mean()
    with threadpool_limits(limits=2):
        model.fit(use[columns].to_numpy(np.float32),
                  use.residual_target.to_numpy(float), sample_weight=weights)
    return model


def score_model(model, frame, columns, blend):
    with threadpool_limits(limits=2):
        delta = model.predict(frame[columns].to_numpy(np.float32))
    delta = np.where(frame.has_new_data.to_numpy(bool), delta, 0.0)
    score = frame.v1.to_numpy(float) + blend * delta
    assert np.isfinite(score).all()
    return score


def verify_existing(path, receipt):
    return path.is_file() and receipt.is_file() and sha(path) == load_json(receipt).get("sha256")


def run():
    started = time.time()
    print("=" * 70 + "\nPR4 BLOCK 3 | FROZEN V2 TRAINING AND PREDICTIVE EVALUATION\n" + "=" * 70)
    check(PERSIST.is_dir() and PR4.is_dir(), "Persistent PR4 available")
    OUT.mkdir(exist_ok=True)
    check(MODEL.is_file() and sha(MODEL) == EXPECTED_MODEL, "Exact frozen V1 model verified")
    check(ENGINE.is_file() and sha(ENGINE) == EXPECTED_ENGINE, "Exact frozen V1 engine verified")
    check(DB.is_file() and sha(DB) == EXPECTED_DB, "Original database verified")
    check(PR3_PROTOCOL.is_file(), "Existing V2 temporal protocol available")
    check(load_json(PR4 / "PR4_block2_summary.json")["feature_coverage_gate"], "PR4 feature coverage passed")

    # Save this exact executable, never overwrite an incompatible existing source.
    src = Path(__file__).read_bytes()
    if SOURCE.exists():
        check(SOURCE.read_bytes() == src, "Persistent executable unchanged")
    else:
        SOURCE.parent.mkdir(exist_ok=True)
        SOURCE.write_bytes(src)
        print("PASS | Executable source saved persistently", flush=True)

    paths = sorted(p for p in CACHE.glob("*.parquet") if p.name != "^NSEI.parquet")
    check(len(paths) == 240 and (CACHE / "^NSEI.parquet").is_file(), "All 241 cache files available")
    inputs = paths + [CACHE / "^NSEI.parquet", ENGINE, MODEL, DB, PR3_PROTOCOL, SOURCE]
    inputs += [p for period in PERIODS for p in (feature_path(period), label_path(period))]
    hashes = {str(p): sha(p) for p in inputs}

    features = [c for c in pd.read_parquet(feature_path("development"), engine="pyarrow").columns
                if c.startswith(("nlp_", "delivery_"))]
    check(len(features) == 31 and len(set(features)) == 31, "Exactly 31 new V2 features")
    check(sum(c.startswith("nlp_") for c in features) == 15, "15 NLP features")
    check(sum(c.startswith("delivery_") for c in features) == 16, "16 delivery features")
    columns = [f"rank__{f}" for f in features] + [f"missing__{f}" for f in features]
    protocol = {
        "periods": PERIODS, "folds": FOLDS, "candidates": CANDIDATES, "seed": SEED,
        "model_parameters": {"ridge": {"alpha": 100, "solver": "lsqr"},
                             "hgb": model_for("hgb").get_params()},
        "features": features, "design_columns": columns, "input_hashes": hashes,
        "target": Y, "residual_target": "daily realized target percentile minus frozen V1 percentile",
        "missingness": "neutral feature percentile 0.5 plus missing indicators; no adjustment if all new features missing",
        "training": "expanding annual purged folds, dates equal-weighted, fixed candidate family and blends",
        "selection_rule": "highest development matched mean IC delta among candidates with delta > 0 and >=2/3 positive folds; otherwise best development candidate frozen for diagnostics only",
        "retrospective_gate": "positive full-sample and contiguous mean delta on both periods, positive primary HAC lower bound and paired local BY q < 0.05 on both, all feasible block-bootstrap lower bounds positive on both, >=60% positive nonoverlap offsets on both",
        "inference_sample": "longest contiguous benchmark-session segment; minimum 100 sessions, full matched sample IC additionally reported",
        "local_multiple_testing": "BY on 2 primary paired retrospective comparisons; separately BY on 4 standalone model-period comparisons",
        "evaluation": "paired same-stock same-date matured labels; retrospective, not independent holdout",
    }
    protocol_path = OUT / "training_protocol.json"
    if protocol_path.exists():
        check(load_json(protocol_path) == json.loads(json.dumps(protocol)), "Frozen PR4 training protocol unchanged")
    else:
        atomic_json(protocol_path, protocol)
        print("PASS | Candidate specifications and selection rule frozen before evaluation", flush=True)
    protocol_hash = sha(protocol_path)

    final_path = OUT / "PR4_block3_summary.json"
    if final_path.exists():
        old = load_json(final_path)
        if old.get("execution_status") == "COMPLETE":
            receipt = Path(old["backup_path"])
            check(receipt.is_file() and sha(receipt) == old["backup_sha256"], "Completed checkpoint verified")
            check(all(Path(p).is_file() and sha(Path(p)) == h
                      for p, h in old["output_hashes"].items()), "Completed result artifacts verified")
            print(json.dumps(old, indent=2))
            print("STATUS: PR4 BLOCK 3 ALREADY COMPLETE")
            return

    spec = importlib.util.spec_from_file_location("frozen_engine_verified_pr4", ENGINE)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    artifact = joblib.load(MODEL)
    check(int(artifact["horizon"]) == 20, "Frozen 20-session champion confirmed")

    vp_path = OUT / "v1_matched_universe_signals.parquet"
    vp_receipt = OUT / "v1_signals_receipt.json"
    if verify_existing(vp_path, vp_receipt):
        check(load_json(vp_receipt)["protocol_sha256"] == protocol_hash, "V1 signal checkpoint provenance verified")
        pred = pd.read_parquet(vp_path)
        print("REUSED | Verified V1 inference checkpoint", flush=True)
    else:
        pred, calendar, tickers = infer_v1(engine, artifact, paths)
        atomic_parquet(vp_path, pred)
        atomic_json(vp_receipt, {"sha256": sha(vp_path), "protocol_sha256": protocol_hash})
    print("V1 valid score rows:", len(pred), flush=True)
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(
        CACHE / "^NSEI.parquet", columns=["trade_date"]
    ).trade_date)).normalize().sort_values()
    check(calendar.is_unique, "Inference calendar unique")

    # Only development feature/label rows used in candidate selection and fitting.
    dev = attach_labels("development", signal_panel("development", pred, features))

    frozen = OUT / "V2_frozen_20d_challenger.joblib"
    frozen_receipt = OUT / "V2_frozen_model_receipt.json"
    dev_path = OUT / "development_candidate_comparison.csv"
    if frozen.exists() or frozen_receipt.exists():
        check(verify_existing(frozen, frozen_receipt), "Existing frozen V2 checkpoint verified")
        check(load_json(frozen_receipt)["protocol_sha256"] == protocol_hash, "Frozen V2 protocol verified")
        saved = joblib.load(frozen)
        check(dev_path.exists(), "Development selection evidence preserved")
        print("REUSED | Frozen V2 model; no re-selection or refitting", flush=True)
    else:
        fold_tables = []
        for name, (start, end) in FOLDS.items():
            fp = OUT / f"development_fold_{name}.parquet"
            fr = OUT / f"development_fold_{name}_receipt.json"
            if verify_existing(fp, fr):
                check(load_json(fr)["protocol_sha256"] == protocol_hash, f"Fold {name} checkpoint provenance")
                fold_tables.append(pd.read_parquet(fp))
                print("REUSED | Development fold", name, flush=True)
                continue
            train = dev.loc[dev.label_end_date.lt(pd.Timestamp(start))].copy()
            test = dev.loc[dev.trade_date.between(start, end) &
                           dev.label_end_date.le(pd.Timestamp(end))].copy()
            check(len(train) > 0 and coverage(train) >= 100 and coverage(test) >= 100,
                  f"Fold {name}: sufficient purged samples")
            check(train.label_end_date.max() < test.trade_date.min(), f"Fold {name}: no label overlap")
            print(f"TRAINING | {name} | Train rows {len(train):,} | Test rows {len(test):,}", flush=True)
            test_scores = test[["trade_date", Y, "v1"]].copy()
            for family in ("ridge", "hgb"):
                model = fit_family(family, train, columns)
                for candidate, (fam, blend) in CANDIDATES.items():
                    if fam == family:
                        test_scores[candidate] = score_model(model, test, columns, blend)
                print("COMPLETE |", name, family, flush=True)
            ic = daily_ic(test_scores, ["v1"] + list(CANDIDATES))
            check(len(ic) >= 100, f"Fold {name}: matched IC sessions")
            ic["fold"] = name
            atomic_parquet(fp, ic)
            atomic_json(fr, {"sha256": sha(fp), "protocol_sha256": protocol_hash})
            fold_tables.append(ic)
        oof = pd.concat(fold_tables, ignore_index=True)
        check(oof.trade_date.is_unique, "Development OOF dates unique")
        rows = []
        for candidate in CANDIDATES:
            diff = oof[candidate] - oof.v1
            by_fold = diff.groupby(oof.fold).mean()
            row = {
                "candidate": candidate, "dates": len(oof), "v1_rank_ic": float(oof.v1.mean()),
                "v2_rank_ic": float(oof[candidate].mean()),
                "delta_rank_ic": float(diff.mean()),
                "v1_icir": stats(oof.v1)["icir"],
                "v2_icir": stats(oof[candidate])["icir"],
                "positive_folds": int((by_fold > 0).sum()),
            }
            row["development_pass"] = row["delta_rank_ic"] > 0 and row["positive_folds"] >= 2
            rows.append(row)
        compare = pd.DataFrame(rows).sort_values(["development_pass", "delta_rank_ic", "candidate"],
                                                 ascending=[False, False, True])
        compare.to_csv(dev_path, index=False)
        print("\nDEVELOPMENT MATCHED-SAMPLE LEADERBOARD\n", compare.to_string(index=False), flush=True)
        winner = compare.iloc[0]
        family, blend = CANDIDATES[winner.candidate]
        check(dev.label_end_date.max() <= pd.Timestamp(PERIODS["development"][1]), "Final fit uses development labels only")
        model = fit_family(family, dev, columns)
        saved = {
            "model": model, "candidate": str(winner.candidate), "family": family,
            "blend": blend, "features": features, "design_columns": columns,
            "development_pass": bool(winner.development_pass),
            "training_cutoff": PERIODS["development"][1], "protocol_sha256": protocol_hash,
            "v1_model_sha256": EXPECTED_MODEL, "v1_engine_sha256": EXPECTED_ENGINE,
            "prediction_rule": "v1_percentile + blend * predicted_residual",
        }
        atomic_joblib(frozen, saved)
        atomic_json(frozen_receipt, {"sha256": sha(frozen), "protocol_sha256": protocol_hash})
        print("PASS | Challenger frozen before reading retrospective labels", flush=True)
    check(saved["protocol_sha256"] == protocol_hash and saved["design_columns"] == columns,
          "Frozen challenger definition verified")
    frozen_hash = sha(frozen)
    print("FROZEN CHALLENGER |", saved["candidate"], "| Development pass:", saved["development_pass"], flush=True)

    results = {}
    for period in ("validation", "recent_evaluation"):
        signals = signal_panel(period, pred, features)
        signals["v2"] = score_model(saved["model"], signals, columns, saved["blend"])
        # Persist all causal signal rows (including final unmatured dates).
        signal_file = OUT / f"frozen_signals_{period}.parquet"
        atomic_parquet(signal_file, signals[KEY + ["regime", "accepted_score", "v1", "v2", "has_new_data"]])
        sample = attach_labels(period, signals)
        daily = daily_ic(sample, ["v1", "v2"])
        check(len(daily) >= PERIODS[period][2], f"{period}: sufficient common nonconstant IC dates")
        daily["delta"] = daily.v2 - daily.v1
        daily.to_csv(OUT / f"daily_ic_{period}.csv", index=False)
        contiguous = longest_contiguous(daily, calendar)
        check(len(contiguous) >= 100, f"{period}: contiguous inference coverage")
        inference = paired_inference(contiguous)
        inference["contiguous_dates"] = len(contiguous)
        inference["contiguous_start"] = str(contiguous.trade_date.min().date())
        inference["contiguous_end"] = str(contiguous.trade_date.max().date())
        inference["full_sample_mean_delta"] = float(daily.delta.mean())
        feasible = [r for r in inference["bootstrap"].values() if r["status"] == "COMPLETE"]
        h = inference["hac"]["19"]
        gate = (
            inference["mean_delta"] > 0 and inference["full_sample_mean_delta"] > 0 and
            h["ci_lower"] is not None and h["ci_lower"] > 0 and
            len(feasible) >= 2 and all(r["ci_lower"] > 0 for r in feasible) and
            inference["nonoverlap_positive_fraction"] >= 0.60
        )
        v1_stats, v2_stats = stats(daily.v1), stats(daily.v2)
        results[period] = {
            "matched_rows": int(sample.trade_date.isin(daily.trade_date).sum()),
            "dates": len(daily), "v1": v1_stats, "v2": v2_stats,
            "paired": inference, "pre_adjustment_retrospective_gate": bool(gate),
            "standalone_hac": {m: standalone_hac(contiguous[m]) for m in ["v1", "v2"]},
            "standalone_targets": {
                "rank_ic_at_least_0_10": v2_stats["mean_ic"] >= 0.10,
                "icir_at_least_0_75": v2_stats["icir"] is not None and v2_stats["icir"] >= 0.75,
                "positive_frequency_at_least_75pct": v2_stats["positive_frequency"] >= 0.75,
            }
        }
        print("\nRETROSPECTIVE |", period, flush=True)
        print(json.dumps(results[period], indent=2), flush=True)

    names = list(results)
    paired_p = [results[p]["paired"]["hac"]["19"]["p"] for p in names]
    paired_q = multipletests([p if p is not None else 1.0 for p in paired_p], method="fdr_by")[1]
    standalone_keys = [(period, model) for period in names for model in ["v1", "v2"]]
    pvals = [results[p]["standalone_hac"][m]["p"] for p, m in standalone_keys]
    standalone_q = multipletests([p if p is not None else 1.0 for p in pvals], method="fdr_by")[1]
    for period, q in zip(names, paired_q):
        r = results[period]
        r["paired"]["local_by_q"] = float(q)
        r["retrospective_incremental_gate"] = bool(r["pre_adjustment_retrospective_gate"] and q < 0.05)
    for (period, model), q in zip(standalone_keys, standalone_q):
        results[period]["standalone_hac"][model]["local_by_q"] = float(q)
        if model == "v2":
            results[period]["standalone_targets"]["local_by_q_below_0_05"] = bool(q < 0.05)
    supported = saved["development_pass"] and all(r["retrospective_incremental_gate"] for r in results.values())
    decision = "V2_RETROSPECTIVE_CHALLENGER_SUPPORTED" if supported else "V1_RETAINED_V2_NOT_ACCEPTED"
    check(sha(frozen) == frozen_hash, "V2 model unchanged during evaluation")
    check(all(sha(Path(p)) == h for p, h in hashes.items()), "All original inputs and frozen artifacts unchanged")
    summary = {
        "phase": "PR4_BLOCK_3",
        "execution_status": "COMPLETE",
        "decision": decision,
        "challenger": saved["candidate"],
        "development_selection_passed": saved["development_pass"],
        "candidate_count": len(CANDIDATES),
        "purged_development_folds": len(FOLDS),
        "development_matched_rows": len(dev),
        "financial_nlp_features": 15,
        "delivery_features": 16,
        "frozen_V1_preserved": True,
        "V2_model": str(frozen),
        "V2_model_sha256": frozen_hash,
        "retrospective_predictive_improvement_supported": bool(supported),
        "fully_independent_improvement_verified": False,
        "economic_performance_evaluated": False,
        "prospective_performance_evaluated": False,
        "historical_selection_bias_resolved": False,
        "point_in_time_fundamentals_verified": False,
        "announcement_completeness_verified": False,
        "sentiment_accuracy_independently_verified": False,
        "corporate_actions_independently_verified": False,
        "benchmark_total_return_verified": False,
        "multiple_comparisons_note": "Four candidates selected on development only; local BY adjustment across two paired and separately four standalone tests. Not adjusted for all previous research trials, and not independently confirmatory.",
        "project_rating_previous": 8.2,
        "project_rating": 8.2,
        "rating_status": "Provisional rating held pending economic and prospective evidence",
        "original_database_modified": False,
        "market_downloaded": False,
        "finbert_reprocessed": False,
        "models_trained": True,
        "github_update_prepared": True,
        "github_push_performed": False,
        "results": results,
    }
    milestone = OUT / "PR4_GITHUB_MILESTONE.md"
    lines = [
        "# PR4 — Financial intelligence challenger", "",
        "31 additional financial NLP and delivery features. Frozen V1 inference preserved.",
        f"Development-selected challenger: `{saved['candidate']}`.",
        f"Research decision: **{decision}**.", "",
        "| Period | V1 Rank IC | V2 Rank IC | Delta | Paired HAC p |",
        "|---|---:|---:|---:|---:|",
    ]
    for period, r in results.items():
        p = r["paired"]["hac"]["19"]["p"]
        pstr = f"{p:.6f}" if p is not None else "unavailable"
        lines.append(f"| {period} | {r['v1']['mean_ic']:.6f} | {r['v2']['mean_ic']:.6f} | "
                     f"{r['paired']['full_sample_mean_delta']:.6f} | {pstr} |")
    lines += ["", "These are retrospective comparisons; not independent prospective verification.",
              "No live deployment or real-money trading authorized. Economic revalidation pending.",
              "Survivorship bias, publication completeness, point-in-time fundamentals and total-return benchmark remain unresolved."]
    milestone.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Incremental PR4-only archive. Do not duplicate old V1/PR1/PR2 full project.
    # Include PR4 data, source, engine and all result outputs for runtime recovery.
    checkpoint_dir = PERSIST / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    backup = checkpoint_dir / "QuantResearch_AI_PR4_verified_checkpoint.zip"
    staged_summary = OUT / "PR4_block3_prebackup_summary.json"
    atomic_json(staged_summary, summary)
    files_to_backup = sorted({
        p for p in PR4.rglob("*")
        if p.is_file() and not p.name.endswith(".tmp") and "__pycache__" not in p.parts
        and p != final_path
    } | {SOURCE, PR3_PROTOCOL} | {
        p for p in (PERSIST / "source").glob("PR4*.py") if p.is_file()
    })
    expected_size = sum(p.stat().st_size for p in files_to_backup)
    check(shutil.disk_usage(PERSIST).free > 2 * expected_size + 25_000_000,
          "Sufficient reported storage for compact incremental archive")
    archive_manifest = {str(p.relative_to(PERSIST)): sha(p) for p in files_to_backup}
    tmp = backup.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in files_to_backup:
            z.write(p, str(p.relative_to(PERSIST)))
        z.writestr("PR4_ARCHIVE_SHA256.json", json.dumps(archive_manifest, indent=2))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None, "Incremental backup CRC verified")
        check(all(hashlib.sha256(z.read(name)).hexdigest() == h for name, h in archive_manifest.items()),
              "All archived file SHA256 hashes verified")
    # Never overwrite a different existing archive. ZIP metadata timestamps may differ.
    if backup.exists():
        with zipfile.ZipFile(backup) as old_zip:
            check(old_zip.testzip() is None and
                  json.loads(old_zip.read("PR4_ARCHIVE_SHA256.json")) == archive_manifest and
                  all(hashlib.sha256(old_zip.read(name)).hexdigest() == h for name, h in archive_manifest.items()),
                  "Existing backup contents exactly match; refusing overwrite otherwise")
        tmp.unlink()
    else:
        os.replace(tmp, backup)
    summary.update({
        "backup_verified": True,
        "backup_path": str(backup),
        "backup_sha256": sha(backup),
        "backup_files": len(files_to_backup),
        "backup_size_mb": round(backup.stat().st_size / 1e6, 3),
        "full_project_backup": False,
        "backup_scope": "PR4 incremental artifacts, market cache, feature/label splits, sources and frozen V2",
        "output_hashes": {str(p): sha(p) for p in OUT.iterdir() if p.is_file() and p != final_path},
        "execution_seconds": round(time.time() - started, 2),
    })
    atomic_json(final_path, summary)
    printed = dict(summary)
    printed.pop("output_hashes")
    print("\n" + "=" * 70 + "\nPR4 | FINAL SUMMARY\n" + "=" * 70, flush=True)
    print(json.dumps(printed, indent=2), flush=True)
    print("STATUS: PR4 COMPLETE", flush=True)


if __name__ == "__main__":
    run()
