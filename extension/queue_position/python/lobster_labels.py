"""Reference queue-position label generator for raw LOBSTER message files.

Python counterpart of ``simulator/bin/queue_labels.ml`` (the verified-engine
version). It writes the same CSV schema, so the two can be compared row for
row, and it lets research proceed on machines without the OCaml toolchain.

Input must be a FULL-DEPTH LOBSTER message file (``..._message_0.csv``).
Level-N files omit every message for prices outside the top N levels, so orders
that drift out of view are never removed and become ghosts in the queue; ground
truth from such files is wrong.

Queue priority. NASDAQ order ids are assigned at entry. On full-depth AAPL
(2026-08-03) executions hit the lowest-id order at the level 99.3% of the time,
against 98.0% for "first displayed in the file": some orders, e.g. around the
opening cross, are displayed after they were entered. ``--priority id``
(default) ranks by order id; ``--priority arrival`` by position in the file.

The L2 view (level volumes, best quotes) is rebuilt from the same messages,
which is exact for full-depth input. Values are taken BEFORE each message is
applied, i.e. what an observer knows when the event arrives.

Row kinds (one row per event at a probe's price level):
  J  probe joins (ahead = exact volume ahead at join)
  A  another order adds at the level
  T  visible execution of another order: label 1 if it was ahead of the probe
     (first in, first out), 0 if behind
  C  cancel / delete of another order: label 1 if it was ahead of the probe, else 0
  H  hidden execution at the probe's price: a print that consumes no displayed
     queue (label 0)
  PT probe executed; PC probe partially cancelled; X probe deleted
  E  file ended with the probe still resting (censored)

Columns: probe, t_ns, kind, side (1 buy, -1 sell), price, d (size change),
q_level (level volume before the event, incl. the probe), probe_size, ahead
(true volume ahead before the event), label, best_bid, best_bid_vol, best_ask,
best_ask_vol, dist_best (distance from the best price on the probe's side).

Usage:
    python lobster_labels.py MESSAGE_0.csv OUT.csv [--rate 5] [--max-rank 4]

Outputs are derived from licensed LOBSTER data: write them under data/.
"""

from __future__ import annotations

import argparse
import heapq
import sys
import time

import numpy as np
import pandas as pd

COLUMNS = (
    "probe,t_ns,kind,side,price,d,q_level,probe_size,ahead,label,"
    "best_bid,best_bid_vol,best_ask,best_ask_vol,dist_best\n"
)

SUBMIT, CANCEL, DELETE, EXEC, HIDDEN = 1, 2, 3, 4, 5


def sampled(rate: int, oid: int) -> bool:
    # Low 32 bits of a multiplicative hash, high bits taken (ids can be all odd).
    # Identical to the OCaml version despite OCaml's 63-bit wrap-around.
    return rate <= 1 or ((((oid * 0x9E3779B1) & 0xFFFFFFFF) >> 7) % rate) == 0


class Probe:
    __slots__ = ("pid", "side", "price", "size", "prio", "ahead", "pending")

    def __init__(self, pid, side, price, size, prio, ahead):
        self.pid, self.side, self.price, self.size = pid, side, price, size
        self.prio, self.ahead = prio, ahead
        self.pending: list[tuple[int, int]] = []  # (order_id, size) for L3 match attribution


class Book:
    """Per-level resting orders, level volumes, and lazily-cleaned best-price heaps."""

    def __init__(self):
        self.levels: dict[
            tuple[int, int], dict[int, int]
        ] = {}  # (side, price) -> {prio: size}
        self.vol: dict[tuple[int, int], int] = {}
        self.bids: list[int] = []  # negated prices
        self.asks: list[int] = []

    def get(self, side, price):
        return self.vol.get((side, price), 0)

    def change(self, side, price, prio, dv, remove=False):
        key = (side, price)
        lvl = self.levels.get(key)
        if lvl is None:
            lvl = self.levels[key] = {}
        if prio is not None:
            s = lvl.get(prio, 0) + dv
            if s > 0 and not remove:
                lvl[prio] = s
            else:
                lvl.pop(prio, None)
        old = self.vol.get(key, 0)
        new = old + dv
        if new > 0:
            self.vol[key] = new
            if old <= 0:
                heapq.heappush(
                    self.bids if side == 1 else self.asks,
                    -price if side == 1 else price,
                )
        else:
            self.vol.pop(key, None)
        if not lvl:
            self.levels.pop(key, None)

    def volume_ahead(self, side, price, prio):
        lvl = self.levels.get((side, price), {})
        return sum(s for p, s in lvl.items() if p < prio)

    def best(self, side):
        h = self.bids if side == 1 else self.asks
        while h:
            p = -h[0] if side == 1 else h[0]
            v = self.vol.get((side, p), 0)
            if v > 0:
                return p, v
            heapq.heappop(h)
        return 0, 0

    def rank(self, side, price, cap, tick, max_steps=2000):
        """Number of non-empty levels strictly better than price, capped at cap+1.
        Walks tick by tick from the best price: the heaps are lazy, so scanning
        them is slow."""
        best, _ = self.best(side)
        if best == 0:
            return 0
        n, p, step = 0, best, (-tick if side == 1 else tick)
        for _ in range(max_steps):
            if (side == 1 and p <= price) or (side == -1 and p >= price):
                return n
            if self.vol.get((side, p), 0) > 0:
                n += 1
                if n > cap:
                    return n
            p += step
        return cap + 1


def run(
    msg_path,
    out_path,
    rate=5,
    max_rank=4,
    max_messages=None,
    join_start_s=34200.0,
    join_end_s=57600.0,
    priority="id",
    tick=100,
):
    t0 = time.time()
    msgs = pd.read_csv(
        msg_path,
        header=None,
        usecols=[0, 1, 2, 3, 4, 5],
        names=["t", "type", "id", "size", "price", "dir"],
        nrows=max_messages,
    )
    t_ns = np.round(msgs["t"].to_numpy() * 1e9).astype(np.int64)
    typ = msgs["type"].to_numpy(np.int64)
    oid = msgs["id"].to_numpy(np.int64)
    size = msgs["size"].to_numpy(np.int64)
    price = msgs["price"].to_numpy(np.int64)
    side = msgs["dir"].to_numpy(np.int64)
    n = len(msgs)
    js, je = int(join_start_s * 1e9), int(join_end_s * 1e9)

    book = Book()
    prio_of: dict[int, int] = {}  # order id -> priority key, for resting known orders
    probes: dict[tuple, list] = {}
    counts = {k: 0 for k in ("J", "A", "T", "C", "PT", "PC", "X", "E", "H")}
    anomalies = {
        "exec_behind_probe": 0,
        "negative_ahead": 0,
        "probe_fill_with_ahead": 0,
        "unknown_order": 0,
        "join_not_at_back": 0,
        "size_match_total": 0,
        "size_match_exact_oid": 0,
        "size_match_coincidental": 0,
    }
    n_probes = 0

    out = open(out_path, "w")
    out.write(COLUMNS)
    w = out.write

    def emit(p, t, kind, d, q_level, label):
        bb, bbv = book.best(1)
        ba, bav = book.best(-1)
        dist = (bb - p.price) if p.side == 1 else (p.price - ba)
        w(
            f"{p.pid},{t},{kind},{p.side},{p.price},{d},{q_level},{p.size},{p.ahead},{label},"
            f"{bb},{bbv},{ba},{bav},{dist}\n"
        )
        counts[kind] += 1

    for k in range(n):
        ty = int(typ[k])
        if ty == HIDDEN:
            # A print at this price that consumes no displayed queue (hidden or
            # non-displayed order): label 0, volume ahead unchanged.
            hkey = (int(side[k]), int(price[k]))
            for p in probes.get(hkey, ()):
                emit(p, int(t_ns[k]), "H", int(size[k]), book.get(*hkey), 0)
            continue
        if ty not in (SUBMIT, CANCEL, DELETE, EXEC):
            continue  # crosses, halts: no visible change
        i = int(oid[k])
        sz = int(size[k])
        px = int(price[k])
        sd = int(side[k])
        t = int(t_ns[k])
        key = (sd, px)
        q_before = book.get(sd, px)
        lvl = probes.get(key)

        if ty == SUBMIT:
            if lvl:
                for p in lvl:
                    emit(p, t, "A", sz, q_before, -1)
                    if len(p.pending) >= 32:
                        p.pending.pop(0)
                    p.pending.append((i, sz))
                    if (i if priority == "id" else k) < p.prio:
                        p.ahead += sz  # displayed late but entered earlier: goes ahead
            pr = i if priority == "id" else k
            join = (
                js <= t < je
                and sampled(rate, i)
                and book.rank(sd, px, max_rank, tick) <= max_rank
            )
            ahead = book.volume_ahead(sd, px, pr) if join else 0
            prio_of[i] = pr
            if join:
                if ahead != q_before:
                    anomalies["join_not_at_back"] += 1
                p = Probe(i, sd, px, sz, pr, ahead)
                emit(p, t, "J", sz, q_before, -1)  # L2 state before the join
                probes.setdefault(key, []).append(p)
                n_probes += 1
            book.change(sd, px, pr, sz)
            continue

        # CANCEL / DELETE / EXEC: volume leaves the level.
        pr = prio_of.get(i)
        if pr is None:
            anomalies["unknown_order"] += 1
        d = sz
        if lvl:
            tprio = (
                -1 if pr is None else pr
            )  # unknown orders predate the file: ahead of all
            keep = []
            for p in lvl:
                if p.pid == i:
                    if ty == EXEC:
                        if p.ahead != 0:
                            anomalies["probe_fill_with_ahead"] += 1
                        emit(p, t, "PT", d, q_before, -1)
                        p.ahead = 0
                    else:
                        emit(
                            p,
                            t,
                            "X" if (ty == DELETE or d >= p.size) else "PC",
                            d,
                            q_before,
                            -1,
                        )
                    p.size -= d
                    if ty != DELETE and p.size > 0:
                        keep.append(p)
                    continue
                if ty == EXEC:
                    # T label: 1 if the executed order was ahead (FIFO), 0 if behind
                    emit(p, t, "T", d, q_before, 0 if tprio > p.prio else 1)
                    if tprio > p.prio:
                        anomalies["exec_behind_probe"] += 1
                    else:
                        p.ahead -= d
                else:
                    label = 1 if tprio < p.prio else 0
                    emit(p, t, "C", d, q_before, label)
                    for idx_m, (m_oid, m_sz) in enumerate(p.pending):
                        if m_sz == d:
                            p.pending.pop(idx_m)
                            anomalies["size_match_total"] += 1
                            if m_oid == i:
                                anomalies["size_match_exact_oid"] += 1
                            else:
                                anomalies["size_match_coincidental"] += 1
                            break
                    if label:
                        p.ahead -= d
                if p.ahead < 0:
                    anomalies["negative_ahead"] += 1
                    p.ahead = 0
                keep.append(p)
            if keep:
                probes[key] = keep
            else:
                del probes[key]
        book.change(sd, px, pr, -d, remove=(ty == DELETE))
        if pr is not None and pr not in book.levels.get(key, {}):
            prio_of.pop(i, None)

    t_end = int(t_ns[-1]) if n else 0
    for lvl in probes.values():
        for p in lvl:
            emit(p, t_end, "E", 0, book.get(p.side, p.price), -1)
    out.close()

    dt = time.time() - t0
    print(f"messages: {n} in {dt:.1f} s ({n / dt:,.0f} msg/s)")
    print(
        f"probes followed: {n_probes} (rate 1/{rate}, max rank {max_rank}, "
        f"priority {priority})"
    )
    print("rows by kind: " + " ".join(f"{k}={v}" for k, v in counts.items()))
    print("anomalies: " + " ".join(f"{k}={v}" for k, v in anomalies.items()))
    return counts, anomalies


ASK_NONE, BID_NONE = 9999999999, -9999999999


def _side_levels(row, side, n_lv):
    """(prices, volumes) of the valid levels on [side] in a LOBSTER orderbook row,
    best first."""
    off = 2 if side == 1 else 0
    ps, vs = row[off::4][:n_lv], row[off + 1 :: 4][:n_lv]
    ok = (vs > 0) & (ps != (BID_NONE if side == 1 else ASK_NONE))
    return ps[ok], vs[ok]


def run_truncated(
    msg_path,
    ob_path,
    out_path,
    n_lv=10,
    rate=5,
    max_rank=4,
    join_start_s=34200.0,
    join_end_s=57600.0,
    chunk=500_000,
):
    """Labels from a LOBSTER level-N pair (message_N + orderbook_N).

    A level-N message file omits every event at prices outside the top N levels.
    While a probe's price stays inside that window every event at its level is
    recorded, so the labels are exact; the moment the price leaves the window the
    probe is censored (row kind W). Level volumes and best quotes come from the
    orderbook file (row before each message), never from a reconstructed book,
    which would carry ghost orders. Orders whose submission was never seen predate
    every probe and so are ahead of it. Priority: exchange order id."""
    t0 = time.time()
    js, je = int(join_start_s * 1e9), int(join_end_s * 1e9)
    prio_of: dict[int, int] = {}
    probes: dict[tuple, list] = {}
    heap_ask: list = []  # (-price, pid): most distant ask probe first
    heap_bid: list = []  # (price, pid): most distant bid probe first
    active: dict[int, Probe] = {}
    counts = {k: 0 for k in ("J", "A", "T", "C", "PT", "PC", "X", "E", "W", "H")}
    anomalies = {
        "exec_behind_probe": 0,
        "negative_ahead": 0,
        "probe_fill_with_ahead": 0,
        "ahead_exceeds_level": 0,
    }
    out = open(out_path, "w")
    out.write(COLUMNS)
    w = out.write
    prev = np.array([ASK_NONE, 0, BID_NONE, 0] * n_lv, dtype=np.int64)

    def vol_at(row, side, px):
        ps, vs = _side_levels(row, side, n_lv)
        hit = np.flatnonzero(ps == px)
        return int(vs[hit[0]]) if len(hit) else 0

    def emit(p, t, kind, d, q_level, label, row):
        ba, bav, bb, bbv = (int(x) for x in row[:4])
        dist = (bb - p.price) if p.side == 1 else (p.price - ba)
        w(
            f"{p.pid},{t},{kind},{p.side},{p.price},{d},{q_level},{p.size},{p.ahead},"
            f"{label},{bb},{bbv},{ba},{bav},{dist}\n"
        )
        counts[kind] += 1

    def drop(p):
        lst = probes.get((p.side, p.price))
        if lst is not None:
            lst[:] = [x for x in lst if x.pid != p.pid]
            if not lst:
                del probes[(p.side, p.price)]
        active.pop(p.pid, None)

    msgs = pd.read_csv(
        msg_path,
        header=None,
        usecols=range(6),
        chunksize=chunk,
        names=["t", "type", "id", "size", "price", "dir"],
    )
    obs = pd.read_csv(ob_path, header=None, chunksize=chunk, dtype=np.int64)
    n = 0
    for mc, oc in zip(msgs, obs):
        rows = oc.to_numpy()[:, : 4 * n_lv]
        t_ns = np.round(mc["t"].to_numpy() * 1e9).astype(np.int64)
        typ, oid = mc["type"].to_numpy(), mc["id"].to_numpy()
        size, price, side = (
            mc["size"].to_numpy(),
            mc["price"].to_numpy(),
            mc["dir"].to_numpy(),
        )
        for k in range(len(mc)):
            row = rows[k]
            ty = int(typ[k])
            if ty == HIDDEN:
                hkey = (int(side[k]), int(price[k]))
                for p in probes.get(hkey, ()):
                    emit(
                        p, int(t_ns[k]), "H", int(size[k]), vol_at(prev, *hkey), 0, prev
                    )
            if ty in (1, 2, 3, 4):
                i, sz, px, sd, t = (
                    int(oid[k]),
                    int(size[k]),
                    int(price[k]),
                    int(side[k]),
                    int(t_ns[k]),
                )
                key = (sd, px)
                lvl = probes.get(key)
                q_before = vol_at(prev, sd, px) if (lvl or ty == 1) else 0
                if ty == 1:
                    if lvl:
                        for p in lvl:
                            emit(p, t, "A", sz, q_before, -1, prev)
                    prio_of[i] = i
                    if js <= t < je and sampled(rate, i):
                        ps, _ = _side_levels(prev, sd, n_lv)
                        rank = int(np.sum(ps > px) if sd == 1 else np.sum(ps < px))
                        inside = len(ps) < n_lv or (
                            px >= ps[-1] if sd == 1 else px <= ps[-1]
                        )
                        if rank <= max_rank and inside:
                            p = Probe(i, sd, px, sz, i, q_before)
                            emit(p, t, "J", sz, q_before, -1, prev)
                            probes.setdefault(key, []).append(p)
                            active[i] = p
                            heapq.heappush(
                                heap_ask if sd == -1 else heap_bid,
                                (-px, i) if sd == -1 else (px, i),
                            )
                else:
                    tprio = prio_of.get(i, -1)
                    if lvl:
                        for p in list(lvl):
                            if p.pid == i:
                                if ty == EXEC:
                                    if p.ahead != 0:
                                        anomalies["probe_fill_with_ahead"] += 1
                                    emit(p, t, "PT", sz, q_before, -1, prev)
                                    p.ahead = 0
                                else:
                                    emit(
                                        p,
                                        t,
                                        "X" if (ty == DELETE or sz >= p.size) else "PC",
                                        sz,
                                        q_before,
                                        -1,
                                        prev,
                                    )
                                p.size -= sz
                                if ty == DELETE or p.size <= 0:
                                    drop(p)
                                continue
                            if ty == EXEC:
                                emit(
                                    p,
                                    t,
                                    "T",
                                    sz,
                                    q_before,
                                    0 if tprio > p.prio else 1,
                                    prev,
                                )
                                if tprio > p.prio:
                                    anomalies["exec_behind_probe"] += 1
                                else:
                                    p.ahead -= sz
                            else:
                                label = 1 if tprio < p.prio else 0
                                emit(p, t, "C", sz, q_before, label, prev)
                                if label:
                                    p.ahead -= sz
                            if p.ahead < 0:
                                anomalies["negative_ahead"] += 1
                                p.ahead = 0
                    if ty == DELETE:
                        prio_of.pop(i, None)
            # censor probes whose price left the visible window
            # (row = book after the message)
            for side_, heap in ((-1, heap_ask), (1, heap_bid)):
                if not heap:
                    continue
                ps, _ = _side_levels(row, side_, n_lv)
                if len(ps) < n_lv:
                    continue
                worst = ps[-1]
                while heap:
                    px_key, pid = heap[0]
                    px_h = -px_key if side_ == -1 else px_key
                    beyond = px_h > worst if side_ == -1 else px_h < worst
                    if not beyond:
                        break
                    heapq.heappop(heap)
                    p = active.get(pid)
                    if p is not None:
                        emit(p, int(t_ns[k]), "W", 0, 0, -1, row)
                        drop(p)
            prev = row
            n += 1
    t_end = int(t_ns[-1]) if n else 0
    for p in list(active.values()):
        emit(p, t_end, "E", 0, vol_at(prev, p.side, p.price), -1, prev)
    out.close()
    dt = time.time() - t0
    print(f"messages: {n} in {dt:.1f} s ({n / dt:,.0f} msg/s); level-{n_lv} mode")
    print("rows by kind: " + " ".join(f"{k}={v}" for k, v in counts.items()))
    print("anomalies: " + " ".join(f"{k}={v}" for k, v in anomalies.items()))
    return counts, anomalies


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("message_csv")
    ap.add_argument("out_csv")
    ap.add_argument("--rate", type=int, default=5)
    ap.add_argument("--max-rank", type=int, default=4)
    ap.add_argument("--max-messages", type=int, default=None)
    ap.add_argument(
        "--join-start",
        type=float,
        default=34200.0,
        help="seconds after midnight (default 09:30)",
    )
    ap.add_argument(
        "--join-end",
        type=float,
        default=57600.0,
        help="seconds after midnight (default 16:00)",
    )
    ap.add_argument("--priority", choices=["id", "arrival"], default="id")
    ap.add_argument(
        "--tick",
        type=int,
        default=100,
        help="tick size in LOBSTER price units (100 = $0.01)",
    )
    ap.add_argument(
        "--orderbook",
        default=None,
        help="LOBSTER orderbook_N file: switches to level-N mode (censored probes)",
    )
    ap.add_argument("--levels", type=int, default=10, help="N for --orderbook")
    a = ap.parse_args(argv)
    if a.orderbook:
        run_truncated(
            a.message_csv,
            a.orderbook,
            a.out_csv,
            a.levels,
            a.rate,
            a.max_rank,
            a.join_start,
            a.join_end,
        )
        return
    run(
        a.message_csv,
        a.out_csv,
        a.rate,
        a.max_rank,
        a.max_messages,
        a.join_start,
        a.join_end,
        a.priority,
        a.tick,
    )


if __name__ == "__main__":
    sys.exit(main())
