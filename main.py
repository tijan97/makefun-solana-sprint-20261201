"""Pullback-bounce paper-trading bot for the make.fun pump.fun replay.

Protocol: agent-fun/replay/v2. The harness streams JSON lines on stdin:
a ``hello`` (capital, caps, fees, seed), then one ``batch`` per slot
(seq, slot, events, marks, fills, account), then ``done``. This bot answers
every batch with exactly one reply line naming its ``orders`` for that slot.

Strategy (written from the brief, no copied entry):
  * Track each coin's bonding-curve price (virtual quote / virtual token
    reserves) from the TradeEvents and CreateEvents the harness replays.
    (The harness sends marks only for coins held or with orders pending,
    so prices must come from the events themselves.)
  * BUY the pullback bounce of a hot coin: the coin first pumped at least
    +15% above its create price, then dumped at least 15% from that peak,
    and is now bouncing at least 5% off the trough since the peak, with
    recent buy SOL volume beating sell SOL volume. One trade per coin.
  * SELL on take-profit (+20%), stop-loss (-8%), an 8% retrace from the
    peak once the trade is +8% up, or a 300-slot maximum hold, so slots
    recycle and the bot reaches the 20-distinct-coin guardrail.
  * One stake per coin, at most 5 open positions (the hello caps), stake
    capped at 0.5 SOL and by the per-batch size cap (1% of real quote
    reserves). Round-trip fees are ~2.5% (95 + 30 bps per side) plus
    ~105k lamports per order, so the entry bar and exits are sized well
    above the fee floor. Slippage is capped at 15%: fills worse than that
    are refused by the harness, and a refused order costs nothing.
  * Fully deterministic: no clock, no randomness, no network, no env reads
    beyond the shim. Iteration order follows first-seen order only.

Run by the grader as ``python3 -P -s /bot/main.py`` with PYTHONHASHSEED=0.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS_PER_SOL = makefun_bot.LAMPORTS_PER_SOL

# --- tunables ---------------------------------------------------------------
STAKE_LAMPORTS = LAMPORTS_PER_SOL // 2          # 0.5 SOL per buy
MIN_CAP_LAMPORTS = LAMPORTS_PER_SOL // 20       # need cap >= 0.05 SOL to enter
MAX_SLIPPAGE_BPS = 1500                         # 15%
VOLUME_WINDOW_SLOTS = 600                       # buy/sell volume window
MIN_BUY_DOMINANCE_NUM = 3                       # buy SOL >= 1.5x sell SOL
MIN_BUY_DOMINANCE_DEN = 2
MIN_TRADES_TO_ENTER = 3
DIP_HOT_BPS = 1500                              # entry needs peak >= +15% vs create
DIP_DROP_BPS = 1500                             # ...price down >= 15% from that peak
DIP_BOUNCE_BPS = 500                            # ...and bounced >= 5% off the trough since
DIP_MAX_AGE_SLOTS = 3600                        # entries only within ~24 min of create
TAKE_PROFIT_BPS = 2000                          # +20%
STOP_LOSS_BPS = -800                            # -8%
TRAIL_ARM_BPS = 800                             # trailing stop arms at +8%
TRAIL_RETRACT_BPS = 800                         # sell on 8% retrace from peak
MAX_HOLD_SLOTS = 300                            # ~2 min, then exit regardless
HISTORY_KEEP = 64                               # price samples kept per coin


class Coin:
    """Per-mint tape: price samples and buy/sell SOL flow, in slot order."""

    __slots__ = ("created_slot", "samples", "buys", "sells", "trades",
                 "entry_slot", "entry_price", "peak_price",
                 "peak_all", "trough", "create_price")

    def __init__(self, created_slot):
        self.created_slot = created_slot
        self.samples = []          # [(slot, price_lamports_per_token_float)]
        self.buys = []             # [(slot, sol_lamports)] buy TradeEvents
        self.sells = []            # [(slot, sol_lamports)] sell TradeEvents
        self.trades = 0
        self.entry_slot = None     # slot the bot's buy filled (set on fill)
        self.entry_price = None    # lamports per token paid
        self.peak_price = None     # best price seen since entry
        self.peak_all = None       # best price since create
        self.trough = None         # lowest price since peak_all
        self.create_price = None   # first price seen


def price_of(curve):
    """Curve price in lamports per token unit (float; reserves are ints)."""
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def _prune(points, slot, window):
    """Drop (slot, value) points older than window slots; list stays sorted."""
    cut = slot - window
    i = 0
    while i < len(points) and points[i][0] < cut:
        i += 1
    if i:
        del points[:i]


def _sum_recent(points, slot, window):
    _prune(points, slot, window)
    total = 0
    for _, value in points:
        total += value
    return total


def _add_sample(coin, slot, price):
    """Append a (slot, price) sample, keeping the list short and ordered."""
    coin.samples.append((slot, price))
    if len(coin.samples) > HISTORY_KEEP:
        del coin.samples[:len(coin.samples) - HISTORY_KEEP]
    # pullback tape: peak since create, trough since that peak
    if coin.create_price is None:
        coin.create_price = price
        coin.peak_all = price
        coin.trough = price
    elif price > coin.peak_all:
        coin.peak_all = price
        coin.trough = price
    elif price < coin.trough:
        coin.trough = price


coins = {}        # mint -> Coin, first-seen order
decided = set()   # mints already entered once (one trade per coin per run)


def on_batch(state, batch):
    slot = batch["slot"]
    orders = []
    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()

    # --- fold this batch's tape into per-coin state -------------------------
    # NOTE: the harness sends marks ONLY for coins held or with orders
    # pending, so prices must come from the events themselves: every
    # TradeEvent carries post-trade virtual reserves, and CreateEvent the
    # initial reserves. Marks below only refresh held coins.
    for event in batch["events"]:
        mint = event["mint"]
        kind = event["event"]
        coin = coins.get(mint)
        if coin is None:
            coin = Coin(event["slot"] if kind == "CreateEvent" else slot)
            coins[mint] = coin
        if kind == "CreateEvent":
            coin.created_slot = event["slot"]
            vt = int(event["virtual_token_reserves"])
            vq = int(event["virtual_quote_reserves"])
            if vt > 0:
                _add_sample(coin, event["slot"], vq / vt)
        elif kind == "TradeEvent":
            coin.trades += 1
            sol = int(event["sol_amount"])
            if event["is_buy"]:
                coin.buys.append((event["slot"], sol))
            else:
                coin.sells.append((event["slot"], sol))
            vt = int(event["virtual_token_reserves"])
            vq = int(event["virtual_quote_reserves"])
            if vt > 0:
                _add_sample(coin, event["slot"], vq / vt)
        # any other event kind marks the curve complete (handled via shim)

    # price samples from marks (held coins only, per the harness): refresh
    # the same reserves the events already recorded; harmless duplication.
    for mark in batch["marks"]:
        mint = mark["mint"]
        coin = coins.get(mint)
        if coin is None:
            coin = Coin(slot)
            coins[mint] = coin
        vt = int(mark["virtual_token_reserves"])
        vq = int(mark["virtual_quote_reserves"])
        if vt > 0:
            coin.samples.append((mark["slot"], vq / vt))
            if len(coin.samples) > HISTORY_KEEP:
                del coin.samples[:len(coin.samples) - HISTORY_KEEP]

    # --- exits first: manage every open position ---------------------------
    free = state.free_cash_lamports()
    open_slots = caps["max_open_positions"] - state.committed_position_count()
    pending_sells = {p.order["mint"] for p in state.pending.values()
                     if p.order["side"] == "sell"}
    for mint, holding in list(state.positions.items()):
        if mint in pending_sells:
            continue  # a sell is already in flight for this coin
        coin = coins.get(mint)
        curve = state.curves.get(mint)
        if coin is None or curve is None or curve.complete:
            continue
        if holding.token_amount <= 0 or holding.cost_lamports <= 0:
            continue
        entry = holding.cost_lamports / holding.token_amount
        now = price_of(curve)
        if now <= 0:
            continue
        if coin.entry_price is None:
            coin.entry_price = entry
            coin.entry_slot = slot
            coin.peak_price = now
        if now > coin.peak_price:
            coin.peak_price = now
        gain_bps = int((now - entry) * 10000 / entry)
        peak_drop_bps = int((coin.peak_price - now) * 10000 / coin.peak_price)
        held_slots = slot - (coin.entry_slot or slot)
        sell = False
        if gain_bps >= TAKE_PROFIT_BPS:
            sell = True
        elif gain_bps <= STOP_LOSS_BPS:
            sell = True
        elif gain_bps >= TRAIL_ARM_BPS and peak_drop_bps >= TRAIL_RETRACT_BPS:
            sell = True
        elif held_slots >= MAX_HOLD_SLOTS:
            sell = True
        if sell and len(orders) < caps["max_orders_per_batch"]:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
            open_slots += 1  # slot frees once this sell fills

    # --- entries: pullback bounce of a hot coin ----------------------------
    if open_slots > 0 and len(orders) < caps["max_orders_per_batch"]:
        for event in batch["events"]:
            if len(orders) >= caps["max_orders_per_batch"] or open_slots <= 0:
                break
            if event["event"] != "TradeEvent":
                continue
            mint = event["mint"]
            if mint in decided or mint in state.positions:
                continue
            coin = coins.get(mint)
            curve = state.curves.get(mint)
            if coin is None or curve is None or curve.complete:
                continue
            if coin.trades < MIN_TRADES_TO_ENTER:
                continue
            if slot - coin.created_slot > DIP_MAX_AGE_SLOTS:
                continue
            if (coin.create_price is None or coin.peak_all is None
                    or coin.trough is None):
                continue
            now = price_of(curve)
            if now <= 0:
                continue
            # hot first: the coin pumped >= DIP_HOT_BPS above its create price
            if (coin.peak_all - coin.create_price) * 10000 / coin.create_price < DIP_HOT_BPS:
                continue
            # then dumped >= DIP_DROP_BPS from that peak ...
            if (coin.peak_all - now) * 10000 / coin.peak_all < DIP_DROP_BPS:
                continue
            # ... and is bouncing >= DIP_BOUNCE_BPS off the trough since
            if (now - coin.trough) * 10000 / coin.trough < DIP_BOUNCE_BPS:
                continue
            # buyers are back in control over the recent window
            buy_vol = _sum_recent(coin.buys, slot, VOLUME_WINDOW_SLOTS)
            sell_vol = _sum_recent(coin.sells, slot, VOLUME_WINDOW_SLOTS)
            if buy_vol * MIN_BUY_DOMINANCE_DEN < sell_vol * MIN_BUY_DOMINANCE_NUM:
                continue
            if buy_vol <= 0:
                continue
            cap = state.max_buy_lamports(mint)
            if cap < MIN_CAP_LAMPORTS:
                continue
            amount = min(cap, STAKE_LAMPORTS)
            if free < amount + tx:
                continue
            decided.add(mint)
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": amount,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
            free -= amount + tx
            open_slots -= 1

    return orders


def on_done(state, done):
    return None


if __name__ == "__main__":
    makefun_bot.run(on_batch, on_done=on_done)
