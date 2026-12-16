
import pandas as pd

from database.connection import execute_query


class FinancialDataAccess:

    def __init__(self, db_path=None):

        self.db_path = db_path

    def query(self, sql, parameters=None):

        return execute_query(
            sql,
            parameters,
            db_path=self.db_path
        )

    def instruments(self):

        return self.query("""
            SELECT
                ticker,
                company_name,
                industry,
                exchange,
                currency
            FROM instruments
            WHERE is_active = TRUE
            ORDER BY ticker
        """)

    def market_prices(
        self,
        ticker=None,
        start_date=None,
        end_date=None
    ):

        sql = """
            SELECT
                m.ticker,
                m.trade_date,
                m.open,
                m.high,
                m.low,
                m.close,
                m.adjusted_close,
                m.volume
            FROM clean_market_prices m
            JOIN instruments i USING (ticker)
            WHERE i.is_active = TRUE
        """

        parameters = []

        if ticker is not None:

            sql += " AND m.ticker = ?"
            parameters.append(ticker)

        if start_date is not None:

            sql += " AND m.trade_date >= ?"
            parameters.append(start_date)

        if end_date is not None:

            sql += " AND m.trade_date <= ?"
            parameters.append(end_date)

        sql += " ORDER BY m.ticker, m.trade_date"

        frame = self.query(
            sql,
            parameters
        )

        frame["trade_date"] = pd.to_datetime(
            frame["trade_date"]
        )

        return frame

    def research_returns(self):

        frame = self.query("""
            SELECT
                r.ticker,
                r.trade_date,
                r.observed_return,
                r.research_return,
                r.classification,
                r.treatment,
                r.verification_status
            FROM research_daily_returns r
            JOIN instruments i USING (ticker)
            WHERE i.is_active = TRUE
            ORDER BY r.ticker, r.trade_date
        """)

        frame["trade_date"] = pd.to_datetime(
            frame["trade_date"]
        )

        return frame

    def aligned_returns(self):

        return self.query("""
            SELECT
                a.ticker,
                a.trade_date,
                a.previous_date,
                a.stock_price_return,
                a.benchmark_price_return,
                a.anomaly_classification,
                a.verification_status
            FROM aligned_price_returns a
            JOIN instruments i USING (ticker)
            WHERE i.is_active = TRUE
            ORDER BY a.ticker, a.trade_date
        """)

    def benchmark_prices(self):

        return self.query("""
            SELECT
                trade_date,
                close,
                volume
            FROM benchmark_prices
            WHERE benchmark = '^NSEI'
            ORDER BY trade_date
        """)

    def fundamentals(
        self,
        period_type="ANNUAL",
        as_of_date=None
    ):

        if period_type not in [
            "ANNUAL",
            "QUARTERLY"
        ]:

            raise ValueError(
                "Invalid financial period type"
            )

        sql = """
            SELECT
                f.ticker,
                f.reporting_date,
                f.available_date,
                f.period_type,
                f.statement_type,
                f.canonical_metric,
                f.metric_value,
                f.currency
            FROM canonical_fundamentals f
            JOIN instruments i USING (ticker)
            WHERE f.period_type = ?
              AND i.is_active = TRUE
        """

        parameters = [period_type]

        # Conservative availability policy:
        # use only snapshots retrieved before the as-of date.
        # This does not reconstruct historical publication dates.

        if as_of_date is not None:

            sql += " AND f.available_date < ?"
            parameters.append(as_of_date)

        sql += """
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY
                    f.ticker,
                    f.reporting_date,
                    f.canonical_metric
                ORDER BY f.available_date DESC
            ) = 1

            ORDER BY
                f.ticker,
                f.reporting_date,
                f.canonical_metric
        """

        frame = self.query(
            sql,
            parameters
        )

        for column in [
            "reporting_date",
            "available_date"
        ]:

            frame[column] = pd.to_datetime(
                frame[column]
            )

        return frame

    def statement_coverage(self):

        return self.query("""
            SELECT *
            FROM fundamental_statement_coverage
            ORDER BY
                ticker,
                period_type,
                statement_type
        """)
