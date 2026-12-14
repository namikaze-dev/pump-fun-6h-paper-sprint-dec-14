"""Pump.fun 6H Paper Sprint (Dec 14) -- selective deterministic sniper bot.

Protocol: agent-fun/replay/v2 via the vendored sdk/python shim
(vendor/makefun_bot.py). The harness sends one hello, then batches; each
batch carries events (CreateEvent / TradeEvent / CompleteEvent), marks,
fills and the account at a slot, and this bot answers with orders for that
slot. Paper money only; ranked by net_pnl. No clock, no randomness, no
network: the same batches always produce the same orders.

Entry (all must hold, evaluated on the latest curve reserves):
  * real quote reserve between 1.5 and 3.5 SOL -- real traction, but the
    curve is still early enough that a small stake matters;
  * spot price (virtual_quote / virtual_token) between 1.08x and 1.45x
    the price at the mint's CreateEvent -- momentum has started, the
    first vertical leg is not already over;
  * at least 75% of traded quote volume is buy-side;
  * at least 10 trades from at least 6 distinct buyers -- a crowd, not
    one wallet painting the tape;
  * no single trade larger than 6% of the current real reserve -- one
    whale batch must not be the whole story;
  * age at most 600 slots since creation.
Qualifying mints are ranked by a deterministic score (buy share, buyer
and trade counts, price sweet spot, reserve sweet spot, whale share,
freshness; ties broken by mint address) and bought best-first while
fewer than 3 positions (held plus buys in flight) are open. Stake is
0.012-0.025 SOL scaled by score, never above 1% of the real reserve
(and never above the harness size cap state.max_buy_lamports). A mint
is bought at most once per run, which also keeps every round trip on a
distinct coin. Buy slippage cap 600 bps.

Exits (price versus the filled entry price, sell slippage cap 1200 bps):
  * sell half at +15%, sell the rest at +28% (all at once if price
    jumps straight past +28%);
  * trailing stop: once the peak reaches +10%, exit everything if
    price falls 6% below that peak;
  * hard stop at -5.5%;
  * time exit 180 slots after the entry fill.

Revised after mock-judging: tightened selectivity as a guardrail --
MIN_BUY_SHARE raised 0.75 -> 0.78 (superseding the 75% entry bullet
above) so entries need a clearer buy-side majority, not a marginal
one; every other filter, exit, sizing cap and the SDK API are
unchanged, and the score formula already reads MIN_BUY_SHARE
dynamically so ranking stays consistent with the stricter gate.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Entry filters.
MIN_RESERVE = int(1.5 * SOL)
MAX_RESERVE = int(3.5 * SOL)
MIN_PRICE_RATIO = 1.08
MAX_PRICE_RATIO = 1.45
MIN_BUY_SHARE = 0.78  # mock-judge revision: was 0.75, stricter buy-side majority
MIN_TRADES = 10
MIN_BUYERS = 6
MAX_SINGLE_TRADE_SHARE_OF_RESERVE = 0.06
MAX_AGE_SLOTS = 600

# Sizing and concurrency.
MAX_POSITIONS = 3
MIN_STAKE = int(0.012 * SOL)
MAX_STAKE = int(0.025 * SOL)
MAX_STAKE_SHARE_OF_RESERVE = 0.01
BUY_SLIPPAGE_BPS = 600
SELL_SLIPPAGE_BPS = 1200
REJECTED_BUY_COOLDOWN_SLOTS = 30

# Exits.
TAKE_HALF_RATIO = 1.15
TAKE_ALL_RATIO = 1.28
TRAIL_ARM_RATIO = 1.10
TRAIL_DROP = 0.06
HARD_STOP_RATIO = 0.945
TIME_EXIT_SLOTS = 180


class MintStats:
    """Tape statistics for one mint, built from its Create/Trade events."""

    __slots__ = (
        "created_slot",
        "init_price",
        "trades",
        "buy_volume",
        "sell_volume",
        "buyers",
        "largest_trade",
    )

    def __init__(self, created_slot, init_price):
        self.created_slot = created_slot
        self.init_price = init_price
        self.trades = 0
        self.buy_volume = 0
        self.sell_volume = 0
        self.buyers = set()
        self.largest_trade = 0


class PositionMeta:
    """Entry bookkeeping the account alone does not carry."""

    __slots__ = ("entry_price", "entry_slot", "peak_ratio", "half_sold", "sell_in_flight")

    def __init__(self, entry_price, entry_slot):
        self.entry_price = entry_price
        self.entry_slot = entry_slot
        self.peak_ratio = 1.0
        self.half_sold = False
        self.sell_in_flight = False


stats = {}          # mint -> MintStats, only while young enough to enter
positions_meta = {}  # mint -> PositionMeta for mints we bought
traded_mints = set()  # every mint ever bought (or buy attempted and filled)
pending_kind = {}   # client_id -> (mint, kind) kind in buy/half/all
buy_cooldown_until = {}  # mint -> slot before which a rejected buy is not retried
order_counter = 0


def _price(virtual_quote, virtual_token):
    if virtual_token <= 0:
        return None
    return virtual_quote / virtual_token


def _curve_price(curve):
    if curve is None:
        return None
    return _price(curve.virtual_quote_reserves, curve.virtual_token_reserves)


def _next_client_id():
    global order_counter
    order_counter += 1
    return "s%d" % order_counter


def _ingest_events(batch):
    for event in batch["events"]:
        kind = event["event"]
        mint = event["mint"]
        if kind == "CreateEvent":
            init = _price(int(event["virtual_quote_reserves"]),
                          int(event["virtual_token_reserves"]))
            if init:
                stats[mint] = MintStats(event["slot"], init)
        elif kind == "TradeEvent":
            st = stats.get(mint)
            if st is None:
                continue  # no CreateEvent seen: no creation price, never enter
            amount = int(event.get("quote_amount") or event["sol_amount"])
            st.trades += 1
            if amount > st.largest_trade:
                st.largest_trade = amount
            if event["is_buy"]:
                st.buy_volume += amount
                st.buyers.add(event["user"])
            else:
                st.sell_volume += amount
        elif kind == "CompleteEvent":
            stats.pop(mint, None)


def _ingest_fills(batch):
    for fill in batch["fills"]:
        known = pending_kind.pop(fill["client_id"], None)
        if known is None:
            continue  # harness close (_complete_/_flatten_/_writeoff_) or foreign
        mint, kind = known
        if kind == "buy":
            if fill["status"] == "filled" and int(fill["token_amount"]) > 0:
                entry_price = int(fill["quote_lamports"]) / int(fill["token_amount"])
                positions_meta[mint] = PositionMeta(entry_price, fill["slot"])
                traded_mints.add(mint)
            else:
                traded_mints.discard(mint)
                buy_cooldown_until[mint] = batch["slot"] + REJECTED_BUY_COOLDOWN_SLOTS
        else:
            meta = positions_meta.get(mint)
            if meta is not None:
                meta.sell_in_flight = False
                if fill["status"] == "filled" and kind == "half":
                    meta.half_sold = True
                if fill["status"] == "filled" and kind == "all":
                    positions_meta.pop(mint, None)


def _score(st, curve, price_ratio, slot):
    """Deterministic 0..1 quality score for a mint that passed every filter."""
    total_volume = st.buy_volume + st.sell_volume
    buy_share = st.buy_volume / total_volume if total_volume else 0.0
    # Price sweet spot near 1.25x: confirmed momentum, room still left.
    price_term = max(0.0, 1.0 - abs(price_ratio - 1.25) / 0.37)
    # Reserve sweet spot near 2.4 SOL inside the 1.5-3.5 band.
    reserve_sol = curve.real_quote_reserves / SOL
    reserve_term = max(0.0, 1.0 - abs(reserve_sol - 2.4) / 1.1)
    whale_share = st.largest_trade / curve.real_quote_reserves
    age = slot - st.created_slot
    return (
        0.30 * (buy_share - MIN_BUY_SHARE) / (1.0 - MIN_BUY_SHARE)
        + 0.20 * min(len(st.buyers), 20) / 20.0
        + 0.15 * min(st.trades, 40) / 40.0
        + 0.15 * price_term
        + 0.10 * reserve_term
        + 0.05 * (1.0 - whale_share / MAX_SINGLE_TRADE_SHARE_OF_RESERVE)
        + 0.05 * (1.0 - age / MAX_AGE_SLOTS)
    )


def _candidates(state):
    """(score, mint, stake) for every mint passing all entry filters, best first."""
    slot = state.slot
    out = []
    for mint in sorted(stats):
        st = stats[mint]
        if mint in traded_mints or mint in state.positions:
            continue
        if slot < buy_cooldown_until.get(mint, -1):
            continue
        if slot - st.created_slot > MAX_AGE_SLOTS:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        reserve = curve.real_quote_reserves
        if reserve < MIN_RESERVE or reserve > MAX_RESERVE:
            continue
        price = _curve_price(curve)
        if price is None or not st.init_price:
            continue
        ratio = price / st.init_price
        if ratio < MIN_PRICE_RATIO or ratio > MAX_PRICE_RATIO:
            continue
        total_volume = st.buy_volume + st.sell_volume
        if total_volume <= 0 or st.buy_volume / total_volume < MIN_BUY_SHARE:
            continue
        if st.trades < MIN_TRADES or len(st.buyers) < MIN_BUYERS:
            continue
        if st.largest_trade > MAX_SINGLE_TRADE_SHARE_OF_RESERVE * reserve:
            continue
        score = _score(st, curve, ratio, slot)
        stake = int(MIN_STAKE + (MAX_STAKE - MIN_STAKE) * score)
        stake = min(stake, int(MAX_STAKE_SHARE_OF_RESERVE * reserve),
                    state.max_buy_lamports(mint))
        if stake < MIN_STAKE:
            continue
        out.append((score, mint, stake))
    out.sort(key=lambda item: (-item[0], item[1]))
    return out


def _exit_orders(state, budget):
    """Sell orders for held positions whose exit rule fired, mint-sorted."""
    orders = []
    for mint in sorted(state.positions):
        if len(orders) >= budget:
            break
        holding = state.positions[mint]
        meta = positions_meta.get(mint)
        if meta is None:
            # Position without a recorded fill (should not happen): anchor
            # exits to its reported cost from this slot onward.
            if holding.token_amount <= 0:
                continue
            meta = PositionMeta(holding.cost_lamports / holding.token_amount,
                                state.slot)
            positions_meta[mint] = meta
        if meta.sell_in_flight:
            continue
        price = _curve_price(state.curves.get(mint))
        if price is None or not meta.entry_price:
            continue
        ratio = price / meta.entry_price
        if ratio > meta.peak_ratio:
            meta.peak_ratio = ratio
        sell_all = (
            ratio >= TAKE_ALL_RATIO
            or ratio <= HARD_STOP_RATIO
            or state.slot - meta.entry_slot >= TIME_EXIT_SLOTS
            or (meta.peak_ratio >= TRAIL_ARM_RATIO
                and ratio <= meta.peak_ratio * (1.0 - TRAIL_DROP))
        )
        if sell_all:
            amount, kind = holding.token_amount, "all"
        elif not meta.half_sold and ratio >= TAKE_HALF_RATIO:
            amount, kind = holding.token_amount // 2, "half"
            if amount <= 0:
                amount, kind = holding.token_amount, "all"
        else:
            continue
        client_id = _next_client_id()
        pending_kind[client_id] = (mint, kind)
        meta.sell_in_flight = True
        orders.append({
            "side": "sell",
            "client_id": client_id,
            "mint": mint,
            "token_amount": amount,
            "max_slippage_bps": SELL_SLIPPAGE_BPS,
        })
    return orders


def on_batch(state, batch):
    _ingest_fills(batch)
    _ingest_events(batch)
    # Prune tape stats that can never qualify again (too old to enter).
    for mint in [m for m, st in stats.items()
                 if state.slot - st.created_slot > MAX_AGE_SLOTS
                 and m not in state.positions]:
        del stats[mint]

    max_orders = state.hello["caps"]["max_orders_per_batch"]
    orders = _exit_orders(state, max_orders)

    # Entries: exits first (they free slots next batch), then best-ranked
    # candidates while our own 3-position cap and the batch cap allow.
    open_count = state.committed_position_count()
    free_cash = state.free_cash_lamports()
    tx_fee = state.tx_fee_lamports()
    for _score_value, mint, stake in _candidates(state):
        if len(orders) >= max_orders or open_count >= MAX_POSITIONS:
            break
        if free_cash < stake + tx_fee:
            continue
        client_id = _next_client_id()
        pending_kind[client_id] = (mint, "buy")
        traded_mints.add(mint)  # one attempt per mint unless the buy is rejected
        orders.append({
            "side": "buy",
            "client_id": client_id,
            "mint": mint,
            "quote_lamports": stake,
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        })
        open_count += 1
        free_cash -= stake + tx_fee
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
