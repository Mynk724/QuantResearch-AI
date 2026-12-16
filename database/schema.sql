
CREATE TABLE IF NOT EXISTS instruments (
    ticker VARCHAR PRIMARY KEY,
    company_name VARCHAR NOT NULL,
    sector VARCHAR,
    industry VARCHAR,
    exchange VARCHAR,
    currency VARCHAR DEFAULT 'INR',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS market_prices (
    ticker VARCHAR REFERENCES instruments(ticker),
    trade_date DATE,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    adjusted_close DOUBLE,
    volume BIGINT,
    source VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS fundamentals (
    ticker VARCHAR REFERENCES instruments(ticker),
    reporting_date DATE,
    available_date DATE,
    period_type VARCHAR,
    statement_type VARCHAR,
    metric_name VARCHAR,
    metric_value DOUBLE,
    currency VARCHAR,
    source VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (
        ticker, reporting_date, available_date,
        period_type, statement_type, metric_name
    )
);

CREATE TABLE IF NOT EXISTS corporate_actions (
    ticker VARCHAR REFERENCES instruments(ticker),
    action_date DATE,
    action_type VARCHAR,
    action_value DOUBLE,
    source VARCHAR,
    PRIMARY KEY (ticker, action_date, action_type)
);

CREATE TABLE IF NOT EXISTS benchmark_prices (
    benchmark VARCHAR,
    trade_date DATE,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    volume BIGINT,
    source VARCHAR,
    PRIMARY KEY (benchmark, trade_date)
);

CREATE TABLE IF NOT EXISTS etl_logs (
    run_id VARCHAR PRIMARY KEY,
    pipeline_name VARCHAR,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    status VARCHAR,
    rows_extracted BIGINT DEFAULT 0,
    rows_inserted BIGINT DEFAULT 0,
    rows_updated BIGINT DEFAULT 0,
    error_message VARCHAR
);

CREATE TABLE IF NOT EXISTS data_quality_logs (
    check_id VARCHAR PRIMARY KEY,
    run_id VARCHAR REFERENCES etl_logs(run_id),
    table_name VARCHAR,
    check_name VARCHAR,
    status VARCHAR,
    records_checked BIGINT,
    failed_records BIGINT,
    details VARCHAR,
    checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
