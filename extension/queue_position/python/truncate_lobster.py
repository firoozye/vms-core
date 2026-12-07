"""Make a LOBSTER-style level-N file pair from a full-depth message file.

Used to validate the truncated-depth labelling mode: label the full-depth day
(exact truth) and its synthetic level-N version, then compare.

A message is kept when its price is within the top N price levels of its side
either just before or just after the message (an approximation of LOBSTER's own
rule). The orderbook row written after each kept message holds the top N levels
of both sides, with LOBSTER's placeholders (9999999999 / -9999999999, size 0)
for missing levels.

Usage:
    python truncate_lobster.py MESSAGE_0.csv OUT_PREFIX [--levels 10]
writes OUT_PREFIX_message_N.csv and OUT_PREFIX_orderbook_N.csv (keep under data/).
"""

from __future__ import annotations

import argparse
import bisect

import numpy as np
import pandas as pd

ASK_NONE, BID_NONE = 9999999999, -9999999999


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("message_csv")
    ap.add_argument("out_prefix")
    ap.add_argument("--levels", type=int, default=10)
    a = ap.parse_args(argv)
    n_lv = a.levels

    m = pd.read_csv(
        a.message_csv, header=None, usecols=range(6), dtype={0: str}
    ).to_numpy()
    vol = {1: {}, -1: {}}  # side -> price -> volume
    prices = {1: [], -1: []}  # ascending lists of non-empty prices
    rem = {}  # order id -> (side, price, size)

    def top(side):
        p = prices[side]
        return p[-n_lv:][::-1] if side == 1 else p[:n_lv]

    def visible(side, px):
        t = top(side)
        if len(t) < n_lv:
            return True
        return px >= t[-1] if side == 1 else px <= t[-1]

    def change(side, px, dv):
        v = vol[side]
        old = v.get(px, 0)
        new = old + dv
        if new > 0:
            v[px] = new
            if old <= 0:
                bisect.insort(prices[side], px)
        else:
            v.pop(px, None)
            if old > 0:
                i = bisect.bisect_left(prices[side], px)
                del prices[side][i]

    out_m = f"{a.out_prefix}_message_{n_lv}.csv"
    out_o = f"{a.out_prefix}_orderbook_{n_lv}.csv"
    fo = open(out_o, "w")
    buf = np.zeros((100_000, 4 * n_lv), dtype=np.int64)
    nb = 0
    kept = []
    for k, rec in enumerate(m):
        t, ty, oid, sz, px, sd = rec
        ty, oid, sz, px, sd = int(ty), int(oid), int(sz), int(px), int(sd)
        if ty in (1, 2, 3, 4) and sd in (1, -1):
            before = visible(sd, px)
            if ty == 1:
                change(sd, px, sz)
                rem[oid] = sz
            else:
                d = sz
                change(sd, px, -d)
                r = rem.get(oid)
                if r is not None:
                    r -= d
                    if r <= 0 or ty == 3:
                        rem.pop(oid, None)
                    else:
                        rem[oid] = r
            keep = before or visible(sd, px)
        else:
            keep = True  # halts, crosses, hidden executions
        if not keep:
            continue
        kept.append(k)
        asks, bids = top(-1), top(1)
        row = buf[nb]
        for i in range(n_lv):
            if i < len(asks):
                row[4 * i], row[4 * i + 1] = asks[i], vol[-1][asks[i]]
            else:
                row[4 * i], row[4 * i + 1] = ASK_NONE, 0
            if i < len(bids):
                row[4 * i + 2], row[4 * i + 3] = bids[i], vol[1][bids[i]]
            else:
                row[4 * i + 2], row[4 * i + 3] = BID_NONE, 0
        nb += 1
        if nb == len(buf):
            np.savetxt(fo, buf, fmt="%d", delimiter=",")
            nb = 0
    if nb:
        np.savetxt(fo, buf[:nb], fmt="%d", delimiter=",")
    fo.close()
    pd.DataFrame(m[kept]).to_csv(out_m, header=False, index=False)
    print(f"kept {len(kept):,} of {len(m):,} messages -> {out_m}, {out_o}")


if __name__ == "__main__":
    main()
