"""Single daily execution state machine shared by candidate labels and accounts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

COSTS = {"low": (0.00015, 0.0005), "base": (0.0012, 0.0008), "high": (0.002, 0.0012)}
CAPITAL = 100_000_000
SLOTS = 6


@dataclass
class Position:
    entry: float
    qty: int = 1
    age: int = 0
    pending: str = ""
    signal: int = -1
    shoulder: bool = False
    peak: float = 0


def opening(p, b):
    if not b.tradable:
        return None
    if b.open <= p.entry * 0.965:
        return b.open, "gap"
    if p.pending:
        return b.open, p.pending
    if not p.shoulder and b.open >= p.entry * 1.05:
        return b.open, "gap_target"


def intraday(p, b):
    if not b.tradable:
        return None
    p.age += 1
    if b.low <= p.entry * 0.965:
        return p.entry * 0.965, "stop"
    if not p.shoulder and b.high >= p.entry * 1.05:
        return p.entry * 1.05, "target"
    if p.shoulder:
        p.peak = max(p.peak, b.high)
        if p.age >= 2 and p.peak >= 1.03 * p.entry and b.close > p.entry:
            if b.cross or b.zero or (b.weak and b.close <= 0.965 * p.peak):
                p.pending = "shoulder"
        if b.bb_sell:
            p.pending = "bb_sell"
    elif b.sell:
        p.pending = "close_signal"
    if p.age >= 29:
        p.pending = "limit"


def outcome(bars, i, cost, shoulder=False):
    if i + 1 >= len(bars) or not bars[i + 1].tradable:
        return np.nan, np.nan
    p = Position(bars[i + 1].open, shoulder=shoulder)
    for j in range(i + 1, len(bars)):
        b = bars[j]
        result = opening(p, b) or intraday(p, b)
        if result:
            return b.date, result[0] * (1 - cost) / (p.entry * (1 + cost)) - 1
    return np.nan, np.nan


def replay(panel, orders, days, scenario="base", audit=False, shoulder=False):
    fee, slip = COSTS[scenario]
    cost = fee + slip
    cash = CAPITAL
    held = {}
    nav = []
    fills = []
    positions = []
    requests = []
    previous = CAPITAL
    queue = []
    last = None
    for date in days:
        bars = panel[date]

        def record(s, p, price, side, reason):
            nonlocal cash
            amount = p.qty * price
            cash += amount * (-side - cost)
            fills.append(
                (
                    date,
                    s,
                    p.signal,
                    side,
                    p.qty,
                    price,
                    amount * fee,
                    amount * slip,
                    reason,
                    cash,
                )
            )
            if side < 0:
                del held[s]

        for s, p in list(held.items()):
            hit = opening(p, bars[s])
            if hit:
                record(s, p, hit[0], -1, hit[1])
        for s in queue:
            b = bars[s]
            reason = "filled"
            if s in held:
                reason = "held"
            elif len(held) >= SLOTS:
                reason = "full"
            elif not b.tradable:
                reason = "blocked"
            else:
                qty = int(min(cash, previous / SLOTS) / (b.open * (1 + cost)))
                if qty:
                    held[s] = Position(b.open, qty, signal=last, shoulder=shoulder)
                    record(s, held[s], b.open, 1, "buy")
                else:
                    reason = "cash"
            if audit:
                requests.append((last, date, s, reason))
        for s, p in list(held.items()):
            hit = intraday(p, bars[s])
            if hit:
                record(s, p, hit[0], -1, hit[1])
            elif audit:
                positions.append((date, s, p.qty, bars[s].close, p.age, p.pending))
        value = sum(p.qty * bars[s].close for s, p in held.items())
        assert cash >= -1e-6 and len(held) <= SLOTS
        previous = cash + value
        nav.append((date, cash, value, previous, len(held)))
        queue = orders.get(date, [])
        last = date
    daily = pd.DataFrame(
        nav, columns=["date", "cash", "stocks", "nav", "held"]
    ).set_index("date")
    daily["ret"] = daily.nav.div(daily.nav.shift(fill_value=CAPITAL)) - 1
    daily["dd"] = daily.nav / daily.nav.cummax().clip(lower=CAPITAL) - 1
    trades = pd.DataFrame(
        fills,
        columns=[
            "date",
            "code",
            "signal",
            "side",
            "qty",
            "price",
            "fee",
            "slip",
            "reason",
            "cash",
        ],
    )
    if audit:
        for s in queue:
            requests.append((last, None, s, "pending"))
        return (
            daily,
            trades,
            pd.DataFrame(
                positions, columns=["date", "code", "qty", "close", "age", "pending"]
            ),
            pd.DataFrame(requests, columns=["signal", "date", "code", "status"]),
        )
    return daily, trades
