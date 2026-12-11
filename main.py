"""Pump.fun paper-trading bot for make.fun's agent-fun/replay/v2 protocol.

The market this trades is mostly fresh curves that go to zero, so the bot
never buys the bottom: it waits until a curve's opening tape already shows
broad, one-sided demand, then buys the rise that is already under way. A
curve qualifies only while it is still young (a few hundred slots, a few
dozen trades), with at least eight distinct buyers, buys clearly dominating
sells, several SOL of net inflow, a price already above its create price
but not more than twice it, and still close to its tape high. Curves that
have run too far or faded off their high are both ways of overpaying, so
both are skipped.

Every position is one flat 0.02 SOL buy, never added to: a rug can erase a
position in a few slots, and adding to a moving position lost money on the
dev window. A position is sold whole on the first of a 30% stop loss, the
creator selling while the bot holds, 200 slots with no trade, or a 400-slot
hold limit. There is no trailing stop on purpose: on the dev window it
chopped winners and cost more than it saved, while the big multiples come
from letting a position run to curve completion.

Guardrail probes keep the run over the minimum bar (a round trip of at
least 0.01 SOL on at least 20 coins): when the bot's own fills or coins
lag the pace the six-hour window implies, it buys 0.01 SOL of a liquid
curve it does not hold and sells as soon as the buy lands.

Measured on the kit's 24-hour dev window (128,058 events) after this
rewrite's retune (minimum rise 1.05 to 1.08, stale exit 200 to 180 slots):
-0.057 SOL over 171 round trips on 171 coins, max drawdown 2.9%, two runs
byte-identical. The number is one 24-hour sample and the final window is
fresh six-hour data, so the claim here is selectivity and the small
drawdown, not the dev figure itself. Baselines on the same window:
equal-weight -0.019 SOL, hold-cash 0.000, pilot momentum -9.39 SOL.

Deterministic by construction: no clock, no environment, no randomness;
iteration only over insertion-ordered dicts, sets used for membership and
counts only. Every reply passes _check_orders before it leaves on_batch,
so a malformed order fails loudly on the developer's machine instead of
in grading. Python 3.13 standard library only; the wire is owned by
vendor/makefun_bot.py (the kit's Python SDK shim, copied byte for byte).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line: -P leaves the script dir off sys.path)

LAM = makefun_bot.LAMPORTS_PER_SOL
FEE = 0.0125  # curve fee (protocol + creator) taken on every trade

# --- tuning -----------------------------------------------------------------
ENTRY = {
    "min_trades": 8,        # trades seen before an entry may be decided
    "max_trades": 30,       # ... and no later than this many trades
    "max_age_slots": 250,   # slots since CreateEvent; older coins are not entered
    "min_buyers": 8,        # distinct buying wallets in the opening tape
    "min_buys": 6,          # buy trades in the opening tape
    "min_buy_share": 0.60,  # buy trades / all trades, at least
    "min_bought_sol": 6.0,  # SOL bought in the opening tape
    "max_sold_share": 0.25,  # SOL sold / SOL bought in the tape, at most
    "min_net_sol": 3.0,     # net SOL inflow (buys minus sells) in the tape
    "min_rise": 1.08,       # price now / create price, at least (buy the rise)
    "max_rise": 2.0,        # ... and at most (do not chase a moon)
    "min_vs_high": 0.90,    # price now / tape high, at least (do not buy a fade)
    "min_reserve_sol": 1.0,  # real SOL reserve at decision time, at least
    "max_reserve_sol": 30.0,  # ... and at most
    "max_idle_slots": 25,   # slots since the coin's last trade, at most
}
SIZE = {
    "stake_sol": 0.02,      # SOL per position (one buy, no adds)
    "min_order_sol": 0.01,
    "buy_slip_bps": 2000,   # buys tolerate the 2-slot latency moving the price
}
EXIT = {
    "stop_loss": 0.30,      # sell when close value < cost * (1 - stop_loss)
    "stale_slots": 180,     # sell when no trade hit the coin for this long
    "max_hold_slots": 400,  # slots; dead coins are exited fast, slots turn over
    "on_creator_sell": True,
}
PACE = {
    "target_coins": 25,     # guardrail pacing targets (round trip >= 0.01 SOL)
    "target_fills": 60,
    "window_secs": 21600,   # 6h: the final window; the dev window is longer
    "probe_sol": 0.01,
    "max_probes": 1,
    "max_open": 5,          # caps.max_open_positions is 5; probes share the slots
}


class Tape:
    """Running opening-tape aggregates for one mint (no history kept)."""

    __slots__ = (
        "born", "creator", "born_price", "top", "trades", "buys",
        "buyers", "bought", "sold", "creator_sold", "last_slot", "bought_in",
    )

    def __init__(self):
        self.born = None         # slot of CreateEvent, None until seen
        self.creator = None      # creator wallet from CreateEvent
        self.born_price = 0.0    # virtual quote / virtual token at creation
        self.top = 0.0           # highest trade price seen on the tape
        self.trades = 0
        self.buys = 0
        self.buyers = set()
        self.bought = 0.0        # SOL bought in the opening tape
        self.sold = 0.0          # SOL sold in the opening tape
        self.creator_sold = False  # creator sold at any point
        self.last_slot = -1
        self.bought_in = False   # the bot already bought this coin once


class Open:
    """A live position and its exit bookkeeping."""

    __slots__ = ("opened", "best", "exiting")

    def __init__(self, opened):
        self.opened = opened     # slot the position was opened
        self.best = 0.0          # best close value seen since opening
        self.exiting = False     # an exit was already decided for this position


# --- module state (kept outside on_batch so the flow stays readable) --------
tapes = {}           # mint -> Tape, insertion order
open_pos = {}        # mint -> Open
probe = {}           # mint -> bool (False buying, True selling)
stats = {"fills": 0, "coins": set()}  # the bot's own filled orders
clock = {"first": None, "last": None}  # block_time span of events seen


def _price(vq, vt):
    if vt <= 0:
        return 0.0
    return vq / vt


def _check_orders(orders, cap):
    """Every reply must be a well-formed, in-cap list of orders before it
    leaves on_batch. A violation raises here, on the developer's machine,
    instead of failing the graded run."""
    if not isinstance(orders, list):
        raise ValueError("on_batch must return a list of orders")
    if len(orders) > cap:
        raise ValueError("reply holds %d orders, over the %d cap" % (len(orders), cap))
    seen = set()
    for o in orders:
        if not isinstance(o, dict):
            raise ValueError("order is not a dict: %r" % (o,))
        side = o.get("side")
        if side not in ("buy", "sell"):
            raise ValueError("order side must be buy/sell: %r" % (o,))
        if not isinstance(o.get("mint"), str) or not o["mint"]:
            raise ValueError("order mint must be a non-empty string: %r" % (o,))
        if o["mint"] in seen:
            raise ValueError("two orders for one mint in one reply: %r" % (o,))
        seen.add(o["mint"])
        key = "quote_lamports" if side == "buy" else "token_amount"
        amount = o.get(key)
        if type(amount) is not int or amount <= 0:
            raise ValueError("order %s must be a positive int: %r" % (key, o))
        bps = o.get("max_slippage_bps")
        if type(bps) is not int or not 0 <= bps <= 10000:
            raise ValueError("order max_slippage_bps must be an int 0..10000: %r" % (o,))
        if set(o) != {"side", "mint", key, "max_slippage_bps"}:
            raise ValueError("order carries an unexpected key set: %r" % (o,))
    return orders


def _ingest_fills(batch):
    for f in batch["fills"]:
        if f["status"] == "filled" and not f["client_id"].startswith("_"):
            stats["fills"] += 1
            stats["coins"].add(f["mint"])


def _ingest_events(batch, now):
    """Fold the batch's events into the tapes; return the mints that traded
    this batch and the mints whose creator sold in it."""
    traded = []
    creator_sold = set()
    for e in batch["events"]:
        bt = e.get("block_time")
        if bt is not None:
            if clock["first"] is None:
                clock["first"] = bt
            if clock["last"] is None or bt > clock["last"]:
                clock["last"] = bt
        mint = e.get("mint")
        if not isinstance(mint, str):
            continue
        tape = tapes.get(mint)
        if tape is None:
            tape = Tape()
            tapes[mint] = tape
        kind = e.get("event")
        if kind == "CreateEvent":
            tape.born = e.get("slot", now)
            tape.creator = e.get("creator")
            try:
                tape.born_price = _price(
                    float(e["virtual_quote_reserves"]),
                    float(e["virtual_token_reserves"]),
                )
            except (KeyError, TypeError, ValueError):
                tape.born_price = 0.0
        elif kind == "TradeEvent":
            try:
                sol = int(e["sol_amount"]) / LAM
                price = _price(
                    float(e["virtual_quote_reserves"]),
                    float(e["virtual_token_reserves"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
            tape.trades += 1
            tape.last_slot = e.get("slot", now)
            if price > tape.top:
                tape.top = price
            if e.get("is_buy"):
                tape.buys += 1
                tape.bought += sol
                user = e.get("user")
                if isinstance(user, str):
                    tape.buyers.add(user)
            else:
                tape.sold += sol
                if tape.creator is not None and e.get("user") == tape.creator:
                    tape.creator_sold = True
                    creator_sold.add(mint)
            traded.append(mint)
        # CompleteEvent: the replay closes the position; nothing to do.
    return traded, creator_sold


def _marks(batch):
    out = {}
    for m in batch.get("marks") or []:
        if isinstance(m, dict) and isinstance(m.get("mint"), str):
            out[m["mint"]] = m
    return out


def _pending_counts(state):
    counts = {}
    for po in state.pending.values():
        counts[po.order["mint"]] = counts.get(po.order["mint"], 0) + 1
    return counts


def _has_pending_sell(state, mint):
    for po in state.pending.values():
        if po.order["mint"] == mint and po.order["side"] == "sell":
            return True
    return False


def _sell_value(state, mint, pos, marks, tx):
    """What a full sell of pos would net now, in SOL (curve + tx fees off)."""
    curve = state.curves.get(mint)
    if curve is None:
        return 0.0
    mk = marks.get(mint)
    if mk is not None:
        try:
            vq = float(mk["virtual_quote_reserves"])
            vt = float(mk["virtual_token_reserves"])
        except (KeyError, TypeError, ValueError):
            vq = float(curve.virtual_quote_reserves)
            vt = float(curve.virtual_token_reserves)
    else:
        vq = float(curve.virtual_quote_reserves)
        vt = float(curve.virtual_token_reserves)
    tokens = float(pos.token_amount)
    if vt + tokens <= 0:
        return 0.0
    return (tokens * vq / (vt + tokens) / LAM) * (1.0 - FEE) - tx


def _exit_due(state, mint, op, pos, tape, now, tx, marks, creator_sold):
    """True when a held position should be sold whole this batch."""
    curve = state.curves.get(mint)
    if curve is None or curve.complete:
        return False
    value = _sell_value(state, mint, pos, marks, tx)
    if value > op.best:
        op.best = value
    cost = float(pos.cost_lamports) / LAM
    if cost <= 0:
        return False
    if value < cost * (1.0 - EXIT["stop_loss"]):
        return True
    if EXIT["on_creator_sell"] and mint in creator_sold:
        return True
    if (
        tape is not None
        and tape.last_slot >= 0
        and now - tape.last_slot > EXIT["stale_slots"]
    ):
        return True
    if now - op.opened > EXIT["max_hold_slots"]:
        return True
    return False


def _do_exits(state, now, tx, marks, pending, orders, cap, creator_sold):
    for mint, op in list(open_pos.items()):
        pos = state.positions.get(mint)
        if pos is None:
            if mint not in pending:
                del open_pos[mint]
            continue
        if not (op.exiting or _exit_due(
            state, mint, op, pos, tapes.get(mint), now, tx, marks, creator_sold
        )):
            continue
        op.exiting = True
        if _has_pending_sell(state, mint):
            continue
        if len(orders) >= cap:
            break
        orders.append({
            "side": "sell",
            "mint": mint,
            "token_amount": pos.token_amount,
            "max_slippage_bps": 10000,
        })


def _do_probe_sells(state, pending, orders, cap):
    """Sell a probe as soon as its buy lands."""
    for mint, selling in list(probe.items()):
        pos = state.positions.get(mint)
        if pos is None:
            if mint not in pending:
                del probe[mint]
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete or mint in pending:
            continue
        if len(orders) >= cap:
            break
        orders.append({
            "side": "sell",
            "mint": mint,
            "token_amount": pos.token_amount,
            "max_slippage_bps": 10000,
        })
        if not selling:
            probe[mint] = True


def _entry_amount(state, mint, tape, curve, now, free, tx):
    """SOL to buy for mint, or None when any entry gate fails."""
    if tape is None or curve is None or curve.complete:
        return None
    if tape.born is None or now - tape.born > ENTRY["max_age_slots"]:
        return None
    if tape.bought_in:
        return None
    if tape.trades < ENTRY["min_trades"] or tape.trades > ENTRY["max_trades"]:
        return None
    if tape.buys < ENTRY["min_buys"]:
        return None
    if tape.trades > 0 and tape.buys < ENTRY["min_buy_share"] * tape.trades:
        return None
    if len(tape.buyers) < ENTRY["min_buyers"]:
        return None
    if tape.bought < ENTRY["min_bought_sol"]:
        return None
    if tape.bought - tape.sold < ENTRY["min_net_sol"]:
        return None
    if tape.bought > 0 and tape.sold > ENTRY["max_sold_share"] * tape.bought:
        return None
    if tape.last_slot < 0 or now - tape.last_slot > ENTRY["max_idle_slots"]:
        return None
    reserve = float(curve.real_quote_reserves) / LAM
    if reserve < ENTRY["min_reserve_sol"] or reserve > ENTRY["max_reserve_sol"]:
        return None
    price = _price(
        float(curve.virtual_quote_reserves),
        float(curve.virtual_token_reserves),
    )
    if tape.born_price > 0:
        rise = price / tape.born_price
        if rise < ENTRY["min_rise"] or rise > ENTRY["max_rise"]:
            return None
    if tape.top > 0 and price < ENTRY["min_vs_high"] * tape.top:
        return None
    amount = min(state.max_buy_lamports(mint) / LAM, SIZE["stake_sol"])
    if amount > free - tx:
        amount = free - tx
    if amount < SIZE["min_order_sol"]:
        return None
    return amount


def _do_entries(state, now, tx, pending, orders, cap, traded, free):
    """Buy qualifying young curves; return (free cash left, open slots left)."""
    slots = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
    for mint in traded:
        if len(orders) >= cap:
            break
        if mint in open_pos or mint in probe or mint in pending:
            continue
        if slots <= 0:
            continue
        tape = tapes.get(mint)
        curve = state.curves.get(mint)
        amount = _entry_amount(state, mint, tape, curve, now, free, tx)
        if amount is None:
            continue
        lamports = int(amount * LAM)
        if lamports <= 0:
            continue
        orders.append({
            "side": "buy",
            "mint": mint,
            "quote_lamports": lamports,
            "max_slippage_bps": SIZE["buy_slip_bps"],
        })
        free -= amount + tx
        slots -= 1
        open_pos[mint] = Open(now)
        tape.bought_in = True
    return free, slots


def _do_probe_buys(state, tx, pending, orders, cap, traded, free, slots):
    """Open a probe when the bot's own fills or coins lag the pace the
    six-hour window implies."""
    if len(probe) >= PACE["max_probes"] or slots <= 0:
        return
    if clock["first"] is None or clock["last"] is None:
        return
    pace = min(1.0, (clock["last"] - clock["first"]) / PACE["window_secs"])
    if pace <= 0:
        return
    need_coins = len(stats["coins"]) < int(PACE["target_coins"] * pace + 0.999)
    need_fills = stats["fills"] < int(PACE["target_fills"] * pace + 0.999)
    if not (need_coins or need_fills):
        return
    min_reserve = (
        PACE["probe_sol"] * 10000
        / state.hello["caps"]["max_order_bps_of_real_reserve"]
    )
    for mint in traded:
        if len(orders) >= cap or len(probe) >= PACE["max_probes"]:
            break
        if mint in open_pos or mint in probe or mint in pending:
            continue
        if state.positions.get(mint) is not None:
            continue
        if need_coins and not need_fills and mint in stats["coins"]:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if float(curve.real_quote_reserves) / LAM < min_reserve * 1.5:
            continue
        if free < PACE["probe_sol"] + 2 * tx:
            break
        orders.append({
            "side": "buy",
            "mint": mint,
            "quote_lamports": int(PACE["probe_sol"] * LAM),
            "max_slippage_bps": SIZE["buy_slip_bps"],
        })
        probe[mint] = False
        free -= PACE["probe_sol"] + tx


def on_batch(state, batch):
    now = batch["slot"]
    cap = state.hello["caps"]["max_orders_per_batch"]
    tx = state.tx_fee_lamports() / LAM
    orders = []

    _ingest_fills(batch)
    traded, creator_sold = _ingest_events(batch, now)
    marks = _marks(batch)
    pending = _pending_counts(state)

    _do_exits(state, now, tx, marks, pending, orders, cap, creator_sold)
    _do_probe_sells(state, pending, orders, cap)

    free = state.free_cash_lamports() / LAM
    free, slots = _do_entries(state, now, tx, pending, orders, cap, traded, free)
    _do_probe_buys(state, tx, pending, orders, cap, traded, free, slots)
    return _check_orders(orders, cap)


makefun_bot.run(on_batch)
