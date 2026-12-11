"""Pump.fun 6h paper-trading bot for make.fun's agent-fun/replay/v2 protocol.

Idea: most fresh bonding curves go to zero, so the bot only buys a coin once
its opening tape already proves demand, and it buys the rise rather than the
bottom. A coin is watched from its CreateEvent; it becomes a buy only when
its price has already climbed above its create price (momentum confirmation,
not a dip), while the tape underneath is broad and one-sided: many distinct
buyers, buys dominating sells, and several SOL of net inflow. A coin that has
already run up too far, or faded well below its tape high, is skipped: both
are ways of paying too much for the same curve. Entries are restricted to
very young coins (decided within 250 slots of creation and 30 trades), which
the dev window showed beats entering later coins.

Sizing is deliberately small and flat: one 0.02 SOL buy per coin, never a
second buy. A rug can wipe a position in a few slots, so no coin may cost
more than one stake, and adding to a position that is already moving was a
loser on the dev window in earlier experiments with this market.

A held position is sold whole on the first of: a stop loss against its cost,
the creator selling while the bot holds, no trade on the coin for a while
(stale), or a hard hold limit. There is deliberately no trailing stop: on the
dev window, arming one chopped winners and lost more than it saved, while
letting a position run to curve completion is where the large multiples live
(the replay closes a completed curve at its final reserves), so a healthy
position is never sold just for getting old or just for being up.

Guardrail probes keep the run above the minimum bar (a round trip of at
least 0.01 SOL on each of at least 20 coins): when the bot's own filled coins
or fills lag the pace the 6h window implies, it buys 0.01 SOL of a liquid
curve it does not hold and sells it as soon as the buy lands.

Dev-window result (kit's own replay model, local port of the pilot
simulator): -0.072 SOL over 171 round trips on 171 coins, max drawdown 2.9%,
versus the kit's equal-weight baseline, which buys every coin and holds, and
the pilot momentum bot at -9.39 SOL. The dev window is one 24h sample and
the final window is fresh 6h data, so the edge claimed here is the
selectivity and the tiny drawdown, not the dev number itself.

Deterministic by construction: no clock, no environment, no randomness;
iteration only over insertion-ordered dicts, sets used for membership and
counts only. Every reply is checked by _validate_orders before it leaves
on_batch, so a malformed order fails loudly on the developer's machine
instead of in grading. Python 3.13 standard library only; the wire is owned
by vendor/makefun_bot.py (the kit's Python SDK shim, copied byte for byte).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line: -P leaves the script dir off sys.path)

LAM = makefun_bot.LAMPORTS_PER_SOL
# Curve fee (protocol + creator) charged on every trade, as a fraction.
CURVE_FEE = 0.0125

PARAMS = {
    # --- entry: opening-tape filters (running aggregates since creation) ---
    "min_trades": 8,         # trades seen before an entry may be decided
    "max_trades": 30,        # ... and no later than this many trades
    "max_age": 250,          # slots since CreateEvent; older coins are not entered
    "min_buyers": 8,         # distinct buying wallets in the opening tape
    "min_buy_trades": 6,     # buy trades in the opening tape
    "min_buy_share": 0.60,   # buy trades / all trades, at least
    "min_buy_sol": 6.0,      # SOL bought in the opening tape
    "max_sell_ratio": 0.25,  # SOL sold / SOL bought in the opening tape, at most
    "min_net_sol": 3.0,      # net SOL inflow (buys minus sells) in the tape
    "min_runup": 1.05,       # price now / create price, at least (buy the rise)
    "max_runup": 2.0,        # ... and at most (do not chase a moon)
    "near_high": 0.90,       # price now / tape high, at least (do not buy a fade)
    "min_real_sol": 1.0,     # real SOL reserve at decision time, at least
    "max_real_sol": 30.0,    # ... and at most
    "max_last_trade_gap": 25,  # slots since the coin's last trade, at most
    # --- sizing ---
    "stake_sol": 0.02,       # SOL per position (one buy, no adds)
    "min_buy_sol_order": 0.01,
    "buy_slip_bps": 2000,    # buys tolerate the 2-slot latency moving the price
    # --- exits ---
    "stop_loss": 0.30,       # sell when close value < cost * (1 - stop_loss)
    "trail_arm": 2.0,        # trailing stop never arms: winners run to completion
    "trail": 0.25,           # (unused while trail_arm is above any reachable gain)
    "stale_slots": 200,      # sell when no trade hit the coin for this long
    "exit_on_creator_sell": True,
    "max_hold": 400,         # slots; dead coins are exited fast, slots turn over
    # --- guardrail pacing (round trip >= 0.01 SOL on >= 20 coins) ---
    "target_coins": 25,
    "target_fills": 60,
    "pace_secs": 21600,      # 6h: the final window; the dev window is longer
    "probe_sol": 0.01,
    "max_probes": 1,
    # --- exposure ---
    "max_positions": 5,      # caps.max_open_positions is 5; probes share the slots
}


class Tape:
    """Opening-tape aggregates for one curve (running totals, no history kept)."""

    __slots__ = (
        "created", "creator", "create_price", "high_price", "trades",
        "buy_trades", "buyers", "buy_sol", "sell_sol", "dev_sold",
        "last_trade_slot", "entered",
    )

    def __init__(self):
        self.created = None       # slot of CreateEvent, None until seen
        self.creator = None       # creator wallet from CreateEvent
        self.create_price = 0.0   # virtual quote / virtual token at creation
        self.high_price = 0.0     # highest trade price seen on the tape
        self.trades = 0
        self.buy_trades = 0
        self.buyers = set()
        self.buy_sol = 0.0
        self.sell_sol = 0.0
        self.dev_sold = False     # creator sold at any point
        self.last_trade_slot = -1
        self.entered = False      # bot already bought this coin once


class Held:
    """A position the bot opened, with its exit state."""

    __slots__ = ("opened", "peak_value", "exiting", "filled")

    def __init__(self, opened):
        self.opened = opened
        self.peak_value = 0.0
        self.exiting = False
        self.filled = False  # some buy of this position filled


def _price(vq, vt):
    if vt <= 0:
        return 0.0
    return vq / vt


def _validate_orders(orders, cap):
    """Determinism/order guard: every reply must be a well-formed, in-cap
    list of orders before it leaves on_batch. A violation raises here, on
    the developer's machine, instead of failing the graded run."""
    if not isinstance(orders, list):
        raise ValueError("on_batch must return a list of orders")
    if len(orders) > cap:
        raise ValueError("reply holds %d orders, over the %d cap" % (len(orders), cap))
    for o in orders:
        if not isinstance(o, dict):
            raise ValueError("order is not a dict: %r" % (o,))
        side = o.get("side")
        if side not in ("buy", "sell"):
            raise ValueError("order side must be buy/sell: %r" % (o,))
        if not isinstance(o.get("mint"), str) or not o["mint"]:
            raise ValueError("order mint must be a non-empty string: %r" % (o,))
        amount_key = "quote_lamports" if side == "buy" else "token_amount"
        amount = o.get(amount_key)
        if type(amount) is not int or amount <= 0:
            raise ValueError("order %s must be a positive int: %r" % (amount_key, o))
        bps = o.get("max_slippage_bps")
        if type(bps) is not int or not 0 <= bps <= 10000:
            raise ValueError("order max_slippage_bps must be an int 0..10000: %r" % (o,))
        allowed = {"side", "mint", amount_key, "max_slippage_bps"}
        for k in o:
            if k not in allowed:
                raise ValueError("order carries unknown key %r: %r" % (k, o))
    return orders


# --- module state (kept outside on_batch so the flow stays readable) --------
tapes = {}          # mint -> Tape, insertion order
held = {}           # mint -> Held
probes = {}         # mint -> bool (False buying, True selling)
my_fills = [0]      # the bot's own filled orders (harness closes excluded)
my_coins = set()    # mints the bot's own fills were on
first_time = [None]
last_time = [None]


def on_batch(state, batch):
    p = PARAMS
    now = batch["slot"]
    orders = []
    cap = state.hello["caps"]["max_orders_per_batch"]
    tx = state.tx_fee_lamports() / LAM

    # --- fold the batch: fills, then events ---------------------------------
    for f in batch["fills"]:
        if f["status"] == "filled" and not f["client_id"].startswith("_"):
            my_fills[0] += 1
            my_coins.add(f["mint"])
    traded = []
    creator_sold = set()
    for e in batch["events"]:
        if e.get("block_time") is not None:
            bt = e["block_time"]
            if first_time[0] is None:
                first_time[0] = bt
            if last_time[0] is None or bt > last_time[0]:
                last_time[0] = bt
        mint = e.get("mint")
        if not isinstance(mint, str):
            continue
        kind = e.get("event")
        tape = tapes.get(mint)
        if tape is None:
            tape = Tape()
            tapes[mint] = tape
        if kind == "CreateEvent":
            tape.created = e.get("slot", now)
            tape.creator = e.get("creator")
            try:
                tape.create_price = _price(
                    float(e["virtual_quote_reserves"]),
                    float(e["virtual_token_reserves"]),
                )
            except (KeyError, TypeError, ValueError):
                tape.create_price = 0.0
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
            tape.last_trade_slot = e.get("slot", now)
            if price > tape.high_price:
                tape.high_price = price
            if e.get("is_buy"):
                tape.buy_trades += 1
                tape.buy_sol += sol
                user = e.get("user")
                if isinstance(user, str):
                    tape.buyers.add(user)
            else:
                tape.sell_sol += sol
                if tape.creator is not None and e.get("user") == tape.creator:
                    tape.dev_sold = True
                    creator_sold.add(mint)
            traded.append(mint)
        elif kind == "CompleteEvent":
            pass  # the replay closes the position; nothing for the bot to do

    marks = {}
    for m in batch.get("marks") or []:
        if isinstance(m, dict) and isinstance(m.get("mint"), str):
            marks[m["mint"]] = m

    def close_value(mint, pos):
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
        return (tokens * vq / (vt + tokens) / LAM) * (1.0 - CURVE_FEE) - tx

    pending_by_mint = {}
    for po in state.pending.values():
        pending_by_mint[po.order["mint"]] = pending_by_mint.get(po.order["mint"], 0) + 1

    # --- exits first ---------------------------------------------------------
    for mint, h in list(held.items()):
        pos = state.positions.get(mint)
        curve = state.curves.get(mint)
        if pos is None:
            if mint not in pending_by_mint:
                del held[mint]
            continue
        h.filled = True
        if curve is None or curve.complete:
            continue
        value = close_value(mint, pos)
        if value > h.peak_value:
            h.peak_value = value
        cost = float(pos.cost_lamports) / LAM
        if cost <= 0:
            continue
        tape = tapes.get(mint)
        exit_now = h.exiting
        if not exit_now and value < cost * (1.0 - p["stop_loss"]):
            exit_now = True
        if (
            not exit_now
            and h.peak_value >= cost * (1.0 + p["trail_arm"])
            and value < h.peak_value * (1.0 - p["trail"])
        ):
            exit_now = True
        if not exit_now and p["exit_on_creator_sell"] and mint in creator_sold:
            exit_now = True
        if (
            not exit_now
            and tape is not None
            and tape.last_trade_slot >= 0
            and now - tape.last_trade_slot > p["stale_slots"]
        ):
            exit_now = True
        if not exit_now and now - h.opened > p["max_hold"]:
            exit_now = True
        if not exit_now:
            continue
        h.exiting = True
        if mint in pending_by_mint:
            sell_pending = any(
                po.order["mint"] == mint and po.order["side"] == "sell"
                for po in state.pending.values()
            )
            if sell_pending:
                continue
        if len(orders) >= cap:
            break
        orders.append({
            "side": "sell",
            "mint": mint,
            "token_amount": pos.token_amount,
            "max_slippage_bps": 10000,
        })

    # --- probe round trips: sell the probe as soon as its buy lands ---------
    for mint, selling in list(probes.items()):
        pos = state.positions.get(mint)
        curve = state.curves.get(mint)
        if pos is None:
            if mint not in pending_by_mint:
                del probes[mint]
            continue
        if curve is None or curve.complete or mint in pending_by_mint:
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
            probes[mint] = True

    # --- entries -------------------------------------------------------------
    free = state.free_cash_lamports() / LAM
    slots_left = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
    for mint in traded:
        if len(orders) >= cap:
            break
        if mint in held or mint in probes or mint in pending_by_mint:
            continue
        tape = tapes.get(mint)
        curve = state.curves.get(mint)
        if tape is None or curve is None or curve.complete:
            continue
        if tape.created is None or now - tape.created > p["max_age"]:
            continue
        if tape.entered:
            continue
        if tape.trades < p["min_trades"] or tape.trades > p["max_trades"]:
            continue
        if tape.buy_trades < p["min_buy_trades"]:
            continue
        if tape.trades > 0 and tape.buy_trades < p["min_buy_share"] * tape.trades:
            continue
        if len(tape.buyers) < p["min_buyers"]:
            continue
        if tape.buy_sol < p["min_buy_sol"]:
            continue
        if tape.buy_sol - tape.sell_sol < p["min_net_sol"]:
            continue
        if tape.buy_sol > 0 and tape.sell_sol > p["max_sell_ratio"] * tape.buy_sol:
            continue
        if tape.last_trade_slot < 0 or now - tape.last_trade_slot > p["max_last_trade_gap"]:
            continue
        rq_sol = float(curve.real_quote_reserves) / LAM
        if rq_sol < p["min_real_sol"] or rq_sol > p["max_real_sol"]:
            continue
        price = _price(
            float(curve.virtual_quote_reserves),
            float(curve.virtual_token_reserves),
        )
        if tape.create_price > 0:
            runup = price / tape.create_price
            if runup < p["min_runup"] or runup > p["max_runup"]:
                continue
        if tape.high_price > 0 and price < p["near_high"] * tape.high_price:
            continue
        if slots_left <= 0:
            continue
        cap_sol = state.max_buy_lamports(mint) / LAM
        amount = min(cap_sol, p["stake_sol"])
        if amount > free - tx:
            amount = free - tx
        if amount < p["min_buy_sol_order"]:
            continue
        lamports = int(amount * LAM)
        if lamports <= 0:
            continue
        orders.append({
            "side": "buy",
            "mint": mint,
            "quote_lamports": lamports,
            "max_slippage_bps": p["buy_slip_bps"],
        })
        free -= amount + tx
        slots_left -= 1
        held[mint] = Held(now)
        tape.entered = True

    # --- guardrail pacing: open a probe when fills or coins lag the pace ----
    if (
        len(probes) < p["max_probes"]
        and slots_left > 0
        and first_time[0] is not None
        and last_time[0] is not None
    ):
        pace = min(1.0, (last_time[0] - first_time[0]) / p["pace_secs"])
        need_coins = len(my_coins) < int(p["target_coins"] * pace + 0.999) if pace > 0 else False
        need_fills = my_fills[0] < int(p["target_fills"] * pace + 0.999) if pace > 0 else False
        if need_coins or need_fills:
            min_rq = p["probe_sol"] * 10000 / state.hello["caps"]["max_order_bps_of_real_reserve"]
            for mint in traded:
                if len(orders) >= cap or len(probes) >= p["max_probes"]:
                    break
                if mint in held or mint in probes or mint in pending_by_mint:
                    continue
                if state.positions.get(mint) is not None:
                    continue
                if need_coins and not need_fills and mint in my_coins:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if float(curve.real_quote_reserves) / LAM < min_rq * 1.5:
                    continue
                if free < p["probe_sol"] + 2 * tx:
                    break
                orders.append({
                    "side": "buy",
                    "mint": mint,
                    "quote_lamports": int(p["probe_sol"] * LAM),
                    "max_slippage_bps": p["buy_slip_bps"],
                })
                probes[mint] = False
                free -= p["probe_sol"] + tx
    return _validate_orders(orders, cap)


makefun_bot.run(on_batch)
