#!/usr/bin/env python3
"""Momentum rotation bot for solana-bars-1h
(Free Solana Hourly Bars Sprint).

Scoring: net PnL over a 72-hour forward
hourly-bars window; a prize needs net PnL
above the house buy-and-hold baseline, at
least 8 trades, and max drawdown <= 25%.

Design, chosen from a local replay of the
kit's frozen dev window (136 hourly bars x
7 symbols, fills at next open, 10 bps fee +
5 bps slippage + pool-depth impact, 10,000
USDC, 25% weight cap):

- Rank the 7 symbols by trailing 24-bar
  return (exact integer cross-multiplication,
  ties keep universe order). Every 8 bars,
  hold the top 3 with positive 24-bar
  momentum, equal slices capped by
  max_weight_bps; symbols outside the target
  are sold whole and the buys go out on the
  next batch, when the proceeds are in cash.
  Positive-only is the cash defence: in a
  falling tape the bot sits in cash instead
  of holding the least-bad losers, which is
  where it earns its margin over
  buy-and-hold.
- A -9% stop against average cost (fees
  included) exits a position between
  rebalances; there is no trend-exit churn
  (a trend exit tripled the trade count and
  lost more in every dev slice).
- Pacing guardrail: from bar 36 of the
  scored window, if fewer than 12 orders
  have been sent, every 4 bars the weakest
  holding is rotated into the strongest
  non-held symbol, so a quiet window still
  clears the 8-trade minimum with margin.

Dev-window replay (72-bar slices): -69 /
-140 / -135 USDC against buy-and-hold's
-684 / -16 / -310, max drawdown <= 2.0%,
12-20 orders per slice. The pure house
momentum (24-bar rebalance, no cash defence)
lost more in the falling slices; faster
rotation (8 bars) plus the positive-only
filter is what carries the margin.

Deterministic: integer arithmetic only, no
clock, no randomness, dicts iterated in
insertion order.
"""
import os
import sys

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "vendor",
    ),
)

import makefun_bars  # noqa: E402

LOOKBACK = 24
TOP_N = 3
REBALANCE_EVERY = 8
STOP_NUM, STOP_DEN = 91, 100  # exit below 91% of avg cost
PACE_FROM_BAR = 36
PACE_MIN_ORDERS = 12
PACE_EVERY = 4
MAX_SLIPPAGE_BPS = 500

history = {}  # symbol -> [close or None, ...] by batch
first_trade_seq = None
entering = None  # symbols to buy next batch (sells filled)
orders_sent = 0


def _record(state):
    for entry in state.hello["symbols"]:
        symbol = entry["symbol"]
        history.setdefault(symbol, []).append(
            state.close(symbol)
        )


class _RankKey:
    """Compare now/then ratios exactly by
    cross-multiplication (no floats)."""

    __slots__ = ("now", "then")

    def __init__(self, now, then):
        self.now = now
        self.then = then

    def __lt__(self, other):
        return self.now * other.then < other.now * self.then

    def __eq__(self, other):
        return self.now * other.then == other.now * self.then


def _ranked(state):
    """Symbols with 24 bars of history, best
    24-bar return first. The sort is stable,
    so ties keep universe order."""
    ranked = []
    for entry in state.hello["symbols"]:
        symbol = entry["symbol"]
        closes = history[symbol]
        if len(closes) <= LOOKBACK:
            continue
        now = closes[-1]
        then = closes[-1 - LOOKBACK]
        if now is not None and then is not None:
            ranked.append((symbol, now, then))
    ranked.sort(
        key=lambda x: _RankKey(x[1], x[2]),
        reverse=True,
    )
    return ranked


def _slots(state):
    caps = state.hello["caps"]
    return min(
        TOP_N,
        caps["max_open_positions"],
        caps["max_orders_per_bar"],
    )


def _buys(state, symbols):
    fees = state.hello["fees"]
    room = _slots(state) - len(state.positions)
    coming = [
        s
        for s in symbols
        if s not in state.positions
        and state.close(s) is not None
    ][: max(room, 0)]
    if not coming:
        return []
    even = state.cash // len(coming)
    by_weight = (
        state.hello["caps"]["max_weight_bps"]
        * state.equity
        // makefun_bars.BPS
    )
    slice_ = min(even, by_weight)
    if slice_ <= 0:
        return []
    if slice_ < int(fees["min_notional_quote_units"]):
        return []
    return [
        {
            "side": "buy",
            "symbol": s,
            "notional_quote_units": slice_,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }
        for s in coming
    ]


def _sells(state, symbols):
    cap = state.hello["caps"]["max_orders_per_bar"]
    return [
        {
            "side": "sell",
            "symbol": s,
            "qty": state.positions[s].qty,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }
        for s in symbols
        if s in state.positions
    ][:cap]


def _momentum_key(symbol):
    closes = history[symbol]
    now = closes[-1]
    then = closes[-1 - LOOKBACK]
    if now is None or then is None:
        return _RankKey(0, 1)  # missing data ranks last
    return _RankKey(now, then)


def on_batch(state, batch):
    global first_trade_seq, entering, orders_sent
    _record(state)
    if state.warming_up:
        return []
    if first_trade_seq is None:
        first_trade_seq = state.seq
    rel = state.seq - first_trade_seq

    # Protective stop between rebalances.
    stopped = [
        s
        for s, held in state.positions.items()
        if state.value(s, held.qty) * STOP_DEN
        < held.cost * STOP_NUM
    ]
    if stopped:
        entering = "recheck"
        orders = _sells(state, stopped)
        orders_sent += len(orders)
        return orders

    if entering is not None:
        want = entering
        entering = None
        if want != "recheck":
            orders = _buys(state, want)
            orders_sent += len(orders)
            return orders
        # "recheck": fall through, recompute now.

    pacing = (
        rel >= PACE_FROM_BAR
        and orders_sent < PACE_MIN_ORDERS
        and rel % PACE_EVERY == 0
    )
    have_history = (
        len(next(iter(history.values()))) > LOOKBACK
    )
    if not have_history:
        return []
    if (
        entering is None
        and not pacing
        and rel % REBALANCE_EVERY != 0
    ):
        return []

    ranked = _ranked(state)
    if not ranked:
        return []
    want = [
        s
        for s, now, then in ranked[: _slots(state)]
        if now > then
    ]
    if pacing:
        if not want:
            want = [ranked[0][0]]
        sells = [
            s for s in state.positions if s not in want
        ]
        if not sells and state.positions:
            weakest = min(
                state.positions, key=_momentum_key
            )
            best_out = next(
                s
                for s, _, _ in ranked
                if s not in state.positions
            )
            sells = [weakest]
            want = [
                s for s in want if s != weakest
            ] + [best_out]
    else:
        sells = [
            s for s in state.positions if s not in want
        ]
    if sells:
        entering = want
        orders = _sells(state, sells)
        orders_sent += len(orders)
        return orders
    orders = _buys(state, want)
    orders_sent += len(orders)
    return orders


makefun_bars.run(on_batch)
