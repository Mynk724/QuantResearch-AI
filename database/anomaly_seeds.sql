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