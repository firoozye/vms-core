"""Split a label file in two by each probe's join time (no probe in both halves).

Usage: python split_by_time.py LABELS.csv SPLIT_SECONDS OUT_BEFORE.csv OUT_AFTER.csv
SPLIT_SECONDS is seconds after midnight in the file's clock (UTC for Databento).
"""

import sys

import pandas as pd


def main(src, split_s, before, after):
    df = pd.read_csv(src)
    join_t = df[df.kind == "J"].set_index("probe").t_ns
    early = set(join_t[join_t < float(split_s) * 1e9].index)
    m = df.probe.isin(early)
    df[m].to_csv(before, index=False)
    df[~m].to_csv(after, index=False)
    print(f"{m.sum():,} rows before, {(~m).sum():,} after")


if __name__ == "__main__":
    main(*sys.argv[1:5])
