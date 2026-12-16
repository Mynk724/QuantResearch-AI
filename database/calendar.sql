
CREATE TABLE IF NOT EXISTS exchange_holidays (
    exchange VARCHAR,
    holiday_date DATE,
    reason VARCHAR NOT NULL,
    circular_reference VARCHAR,
    source_url VARCHAR,
    PRIMARY KEY (exchange, holiday_date)
);

INSERT INTO exchange_holidays VALUES (
    'NSE',
    DATE '2026-01-15',
    'Municipal Corporation Elections in Maharashtra',
    'NSE/CMTR/72260',
    'https://archives.nseindia.com/content/circulars/CMTR72260.pdf'
)
ON CONFLICT (exchange, holiday_date) DO NOTHING;

CREATE OR REPLACE VIEW clean_market_prices AS
SELECT m.*
FROM market_prices m
JOIN instruments i ON m.ticker = i.ticker
WHERE NOT EXISTS (
    SELECT 1
    FROM exchange_holidays h
    WHERE h.exchange = i.exchange
      AND h.holiday_date = m.trade_date
);
