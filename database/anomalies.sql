
CREATE TABLE IF NOT EXISTS return_anomalies (
    ticker VARCHAR REFERENCES instruments(ticker),
    trade_date DATE,
    classification VARCHAR NOT NULL,
    explanation VARCHAR,
    treatment VARCHAR NOT NULL,
    verification_status VARCHAR NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, trade_date)
);

INSERT INTO return_anomalies (
    ticker, trade_date, classification,
    explanation, treatment, verification_status
)
VALUES
(
    'TMPV.NS', '2025-10-14',
    'POSSIBLE_DEMERGER',
    'Suspected corporate restructuring discontinuity',
    'EXCLUDE_RETURN',
    'PENDING_VERIFICATION'
),
(
    'TRENT.NS', '2026-01-01',
    'POSSIBLE_ADJUSTMENT_ERROR',
    'Suspected inconsistent historical price adjustment',
    'EXCLUDE_RETURN',
    'PENDING_VERIFICATION'
),
(
    'ADANIENT.NS', '2023-02-01',
    'POSSIBLE_MARKET_EVENT',
    'Suspected Hindenburg-related sell-off',
    'RETAIN_RETURN',
    'PENDING_VERIFICATION'
),
(
    'ADANIENT.NS', '2023-02-02',
    'POSSIBLE_MARKET_EVENT',
    'Suspected continuation of sell-off',
    'RETAIN_RETURN',
    'PENDING_VERIFICATION'
),
(
    'ADANIENT.NS', '2024-11-21',
    'POSSIBLE_MARKET_EVENT',
    'Suspected indictment-related sell-off',
    'RETAIN_RETURN',
    'PENDING_VERIFICATION'
),
(
    'ADANIENT.NS', '2023-02-08',
    'POSSIBLE_MARKET_EVENT',
    'Suspected market recovery',
    'RETAIN_RETURN',
    'PENDING_VERIFICATION'
),
(
    'ADANIPORTS.NS', '2024-06-04',
    'POSSIBLE_MARKET_EVENT',
    'Suspected election results-related sell-off',
    'RETAIN_RETURN',
    'PENDING_VERIFICATION'
)
ON CONFLICT (ticker, trade_date) DO NOTHING;

CREATE OR REPLACE VIEW research_daily_returns AS
WITH previous_prices AS (
    SELECT
        ticker,
        trade_date,
        adjusted_close,
        LAG(adjusted_close) OVER (
            PARTITION BY ticker
            ORDER BY trade_date
        ) AS previous_close
    FROM clean_market_prices
),
calculated_returns AS (
    SELECT *,
        adjusted_close /
            NULLIF(previous_close, 0) - 1
            AS observed_return
    FROM previous_prices
)
SELECT
    r.ticker,
    r.trade_date,
    r.adjusted_close,
    r.previous_close,
    r.observed_return,
    CASE
        WHEN a.treatment = 'EXCLUDE_RETURN'
        THEN NULL
        ELSE r.observed_return
    END AS research_return,
    COALESCE(
        a.classification, 'NORMAL'
    ) AS classification,
    COALESCE(
        a.treatment, 'RETAIN_RETURN'
    ) AS treatment,
    a.verification_status
FROM calculated_returns r
LEFT JOIN return_anomalies a
    ON r.ticker = a.ticker
    AND r.trade_date = a.trade_date;
