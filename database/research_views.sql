
CREATE OR REPLACE VIEW latest_fundamental_snapshots AS

SELECT *
FROM fundamentals
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY ticker,
                 reporting_date,
                 period_type,
                 statement_type,
                 metric_name
    ORDER BY available_date DESC
) = 1;


CREATE OR REPLACE VIEW fundamental_statement_coverage AS

WITH categories AS (
    SELECT *
    FROM (
        VALUES
            ('ANNUAL', 'INCOME'),
            ('ANNUAL', 'BALANCE_SHEET'),
            ('ANNUAL', 'CASH_FLOW'),
            ('QUARTERLY', 'INCOME'),
            ('QUARTERLY', 'BALANCE_SHEET'),
            ('QUARTERLY', 'CASH_FLOW')
    ) AS c(period_type, statement_type)
)

SELECT
    i.ticker,
    i.company_name,
    c.period_type,
    c.statement_type,
    COUNT(f.metric_name) AS observations,
    COUNT(DISTINCT f.reporting_date) AS periods,
    MAX(f.reporting_date) AS latest_period,
    CASE
        WHEN COUNT(f.metric_name) = 0
        THEN 'UNAVAILABLE'
        ELSE 'AVAILABLE'
    END AS coverage_status
FROM instruments i
CROSS JOIN categories c
LEFT JOIN latest_fundamental_snapshots f
    ON i.ticker = f.ticker
    AND c.period_type = f.period_type
    AND c.statement_type = f.statement_type
WHERE i.is_active = TRUE
GROUP BY
    i.ticker,
    i.company_name,
    c.period_type,
    c.statement_type;


CREATE OR REPLACE VIEW aligned_price_returns AS

WITH stock_returns AS (
    SELECT
        ticker,
        trade_date,
        close,
        LAG(close) OVER (
            PARTITION BY ticker
            ORDER BY trade_date
        ) AS previous_close,
        LAG(trade_date) OVER (
            PARTITION BY ticker
            ORDER BY trade_date
        ) AS previous_date
    FROM clean_market_prices
),

benchmark_returns AS (
    SELECT
        trade_date,
        close,
        LAG(close) OVER (
            ORDER BY trade_date
        ) AS previous_close,
        LAG(trade_date) OVER (
            ORDER BY trade_date
        ) AS previous_date
    FROM benchmark_prices
    WHERE benchmark = '^NSEI'
)

SELECT
    s.ticker,
    s.trade_date,
    s.previous_date,
    CASE
        WHEN a.treatment = 'EXCLUDE_RETURN'
        THEN NULL
        ELSE s.close / NULLIF(s.previous_close, 0) - 1
    END AS stock_price_return,
    b.close / NULLIF(b.previous_close, 0) - 1
        AS benchmark_price_return,
    COALESCE(a.classification, 'NORMAL')
        AS anomaly_classification,
    a.verification_status
FROM stock_returns s
JOIN benchmark_returns b
    ON s.trade_date = b.trade_date
    AND s.previous_date = b.previous_date
LEFT JOIN return_anomalies a
    ON s.ticker = a.ticker
    AND s.trade_date = a.trade_date;
