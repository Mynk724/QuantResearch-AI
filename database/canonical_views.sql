
CREATE OR REPLACE VIEW canonical_fundamentals AS

WITH metric_mapping AS (

    SELECT *
    FROM (
        VALUES
        ('INCOME', 'Operating Revenue', 'operating_revenue'),
('INCOME', 'Net Income', 'net_income'),
('INCOME', 'Normalized EBITDA', 'normalized_ebitda'),
('INCOME', 'Operating Income', 'operating_income'),
('INCOME', 'EBIT', 'ebit'),
('BALANCE_SHEET', 'Total Assets', 'total_assets'),
('BALANCE_SHEET', 'Total Debt', 'total_debt'),
('BALANCE_SHEET', 'Stockholders Equity', 'shareholder_equity'),
('BALANCE_SHEET', 'Total Liabilities Net Minority Interest', 'total_liabilities'),
('BALANCE_SHEET', 'Cash And Cash Equivalents', 'cash_and_equivalents'),
('CASH_FLOW', 'Operating Cash Flow', 'operating_cash_flow'),
('CASH_FLOW', 'Capital Expenditure', 'capital_expenditure'),
('CASH_FLOW', 'Free Cash Flow', 'free_cash_flow')
    ) AS m(
        statement_type,
        provider_metric,
        canonical_metric
    )
)

SELECT
    f.ticker,
    f.reporting_date,
    f.available_date,
    f.period_type,
    f.statement_type,
    m.canonical_metric,
    f.metric_name AS provider_metric,
    f.metric_value,
    f.currency,
    f.source
FROM fundamentals f
JOIN metric_mapping m
    ON f.statement_type = m.statement_type
    AND f.metric_name = m.provider_metric;
