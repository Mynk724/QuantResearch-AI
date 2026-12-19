def capped_normalize(raw, cap):

    raw = np.asarray(raw, dtype=float)

    assert np.isfinite(raw).all()
    assert (raw >= 0).all()
    assert raw.sum() > 0
    assert len(raw) * cap >= 1 - 1e-10

    weights = np.zeros(len(raw))
    active = np.ones(len(raw), dtype=bool)

    remaining = 1.0

    while active.any():

        idx = np.flatnonzero(active)

        values = raw[idx]

        if values.sum() <= 1e-15:
            values = np.ones(len(idx))

        allocation = (
            remaining * values / values.sum()
        )

        over = allocation > cap + 1e-12

        if not over.any():

            weights[idx] = allocation
            break

        capped = idx[over]

        weights[capped] = cap
        active[capped] = False

        remaining = 1.0 - weights.sum()

        if remaining <= 1e-12:
            break

    return weights

def valid_weights(weights):

    return (
        np.isfinite(weights).all()
        and abs(weights.sum() - 1) < 1e-6
        and weights.min() >= -1e-8
        and weights.max() <= MAX_WEIGHT + 1e-6
    )

def optimize_weights(covariance, alpha=None):

    n = covariance.shape[0]

    w = cp.Variable(n)

    risk = cp.quad_form(
        w,
        cp.psd_wrap(covariance)
    )

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= MAX_WEIGHT
    ]

    if alpha is None:

        objective = cp.Minimize(risk)

    else:

        objective = cp.Maximize(
            alpha @ w -
            RISK_AVERSION * risk
        )

    problem = cp.Problem(
        objective,
        constraints
    )

    installed = cp.installed_solvers()

    for solver in ["CLARABEL", "OSQP", "SCS"]:

        if solver not in installed:
            continue

        try:

            problem.solve(
                solver=solver,
                verbose=False
            )

            if (
                problem.status in [
                    "optimal",
                    "optimal_inaccurate"
                ]
                and w.value is not None
            ):

                result = np.asarray(
                    w.value,
                    dtype=float
                ).ravel()

                if valid_weights(result):

                    result = capped_normalize(
                        np.maximum(result, 0),
                        MAX_WEIGHT
                    )

                    return result, solver

        except Exception:
            continue

    return None, "optimization_failed"

def execute_orders(
    holdings,
    cash,
    target_weights,
    executable,
    liquidity_caps,
    cost_rate
):

    holdings = holdings.copy()

    pretrade_nav = float(
        holdings.sum() + cash
    )

    # Estimate target invested capital after costs.
    # Actual purchases remain cash-constrained.

    estimated_nav = pretrade_nav

    for _ in range(10):

        desired = (
            target_weights * estimated_nav
        )

        estimated_trade = np.where(
            executable,
            np.clip(
                desired - holdings,
                -liquidity_caps,
                liquidity_caps
            ),
            0.0
        )

        estimated_nav = (
            pretrade_nav -
            cost_rate *
            np.abs(estimated_trade).sum()
        )

    desired = (
        target_weights * estimated_nav
    )

    orders = desired - holdings

    # Sell first to release cash.

    sell = np.where(
        executable,
        np.minimum(
            np.maximum(-orders, 0),
            np.minimum(
                holdings,
                liquidity_caps
            )
        ),
        0.0
    )

    sell_notional = float(sell.sum())
    sell_cost = sell_notional * cost_rate

    holdings -= sell
    cash += sell_notional - sell_cost

    # Purchases cannot exceed available cash.

    buy = np.where(
        executable,
        np.minimum(
            np.maximum(orders, 0),
            liquidity_caps
        ),
        0.0
    )

    requested_buy = float(buy.sum())

    affordable = max(
        cash, 0.0
    ) / (1 + cost_rate)

    if requested_buy > affordable:

        buy *= (
            affordable / requested_buy
        )

    buy_notional = float(buy.sum())
    buy_cost = buy_notional * cost_rate

    holdings += buy
    cash -= buy_notional + buy_cost

    total_cost = sell_cost + buy_cost

    posttrade_nav = float(
        holdings.sum() + cash
    )

    assert cash >= -1e-6
    assert holdings.min() >= -1e-6

    assert np.isclose(
        posttrade_nav,
        pretrade_nav - total_cost,
        rtol=1e-10,
        atol=1e-5
    )

    actual_orders = buy - sell

    unfilled = float(
        np.abs(
            orders - actual_orders
        ).sum()
    )

    return (
        holdings,
        max(cash, 0.0),
        sell_notional,
        buy_notional,
        total_cost,
        unfilled
    )

def run_backtest(horizon, strategy, cost_bps):

    cost_rate = cost_bps / 10000

    schedule = target_schedules[
        (horizon, strategy)
    ]

    holdings = np.zeros(len(tickers))
    cash = float(INITIAL_CAPITAL)

    previous_nav = float(INITIAL_CAPITAL)

    daily_records = []
    trade_records = []

    for date in test_calendar:

        i = date_positions[date]

        # Mark yesterday's holdings using today's
        # closing valuation before today's trading.

        if i > 0:

            held = holdings > 1e-8

            valid_marks = (
                np.isfinite(V[i]) &
                np.isfinite(V[i-1]) &
                (V[i-1] > 0)
            )

            assert not (
                held & ~valid_marks
            ).any(), "Held security lacks valuation"

            ratio = np.ones(len(tickers))

            ratio[valid_marks] = (
                V[i, valid_marks] /
                V[i-1, valid_marks]
            )

            holdings *= ratio

        pretrade_nav = float(
            holdings.sum() + cash
        )

        stale = (
            (holdings > 1e-8) &
            ~np.isfinite(P[i])
        )

        stale_exposure = float(
            holdings[stale].sum() /
            pretrade_nav
        )

        market_return_before_cost = (
            pretrade_nav / previous_nav - 1
        )

        sell_notional = 0.0
        buy_notional = 0.0
        trading_cost = 0.0
        unfilled = 0.0

        rebalanced = date in schedule

        if rebalanced:

            executable = (
                np.isfinite(P[i]) &
                np.isfinite(Q[i]) &
                (Q[i] > 0) &
                np.isfinite(L[i]) &
                (L[i] > 0)
            )

            caps = np.where(
                executable,
                L[i] * MAX_PARTICIPATION,
                0.0
            )

            target = schedule[date]

            old_holdings = holdings.copy()

            (
                holdings,
                cash,
                sell_notional,
                buy_notional,
                trading_cost,
                unfilled
            ) = execute_orders(
                holdings,
                cash,
                target,
                executable,
                caps,
                cost_rate
            )

            actual_trades = (
                holdings - old_holdings
            )

            assert np.all(
                np.abs(actual_trades)
                <= caps + 1e-5
            )

            assert np.all(
                np.abs(
                    actual_trades[~executable]
                ) < 1e-6
            )

            trade_records.append({
                "trade_date": date,
                "horizon": horizon,
                "strategy": strategy,
                "cost_bps": cost_bps,
                "pretrade_nav": pretrade_nav,
                "buy_notional": buy_notional,
                "sell_notional": sell_notional,
                "transaction_cost": trading_cost,
                "unfilled_notional": unfilled,
                "blocked_target_stocks": int(
                    (
                        (target > 0) &
                        ~executable
                    ).sum()
                )
            })

        nav = float(
            holdings.sum() + cash
        )

        assert nav > 0
        assert cash >= -1e-6

        portfolio_return = (
            nav / previous_nav - 1
        )

        assert np.isclose(
            portfolio_return,
            market_return_before_cost -
            trading_cost / previous_nav,
            atol=1e-10
        )

        invested_weights = holdings / nav

        daily_records.append({
            "trade_date": date,
            "horizon": horizon,
            "strategy": strategy,
            "cost_bps": cost_bps,
            "portfolio_return": portfolio_return,
            "return_before_daily_cost":
                market_return_before_cost,
            "nav": nav,
            "cash": cash,
            "cash_weight": cash / nav,
            "invested_exposure":
                float(invested_weights.sum()),
            "maximum_actual_weight":
                float(invested_weights.max()),
            "stale_price_exposure":
                stale_exposure,
            "buy_notional": buy_notional,
            "sell_notional": sell_notional,
            "transaction_cost": trading_cost,
            "two_way_turnover": (
                buy_notional + sell_notional
            ) / pretrade_nav,
            "unfilled_notional": unfilled,
            "rebalanced": rebalanced
        })

        previous_nav = nav

    return (
        pd.DataFrame(daily_records),
        pd.DataFrame(trade_records)
    )

def performance_metrics(returns, benchmark):

    r = np.asarray(
        returns, dtype=float
    )

    b = np.asarray(
        benchmark, dtype=float
    )

    n = len(r)

    wealth = np.cumprod(1+r)

    # Include starting NAV in drawdown calculation.

    wealth_with_start = np.r_[
        1.0, wealth
    ]

    peak = np.maximum.accumulate(
        wealth_with_start
    )

    drawdown = (
        wealth_with_start / peak - 1
    )

    annual_return = (
        wealth[-1] ** (
            TRADING_DAYS/n
        ) - 1
    )

    annual_volatility = (
        r.std(ddof=1) *
        np.sqrt(TRADING_DAYS)
    )

    excess = (
        r - RISK_FREE_RATE/TRADING_DAYS
    )

    downside = np.sqrt(
        np.mean(
            np.minimum(excess, 0)**2
        )
    )

    tracking = r-b

    tracking_error = (
        tracking.std(ddof=1) *
        np.sqrt(TRADING_DAYS)
    )

    max_drawdown = float(
        -drawdown.min()
    )

    return {
        "sessions": n,
        "total_return":
            float(wealth[-1]-1),
        "annual_return":
            float(annual_return),
        "annual_volatility":
            float(annual_volatility),
        "sharpe": float(
            excess.mean() *
            np.sqrt(TRADING_DAYS) /
            excess.std(ddof=1)
        ) if excess.std(ddof=1) > 0 else np.nan,
        "sortino": float(
            excess.mean() *
            np.sqrt(TRADING_DAYS) /
            downside
        ) if downside > 0 else np.nan,
        "maximum_drawdown":
            max_drawdown,
        "calmar": float(
            annual_return / max_drawdown
        ) if max_drawdown > 0 else np.nan,
        "tracking_error":
            float(tracking_error),
        "information_ratio": float(
            tracking.mean() *
            TRADING_DAYS /
            tracking_error
        ) if tracking_error > 0 else np.nan,
        "positive_day_frequency":
            float(np.mean(r > 0))
    }
