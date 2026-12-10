"""How universal is a learned L2 queue model across stocks?

For each ticker with level-10 labels (label_archive.sh), split days in time
(first --train-days for training, the next --test-days for testing) and compare
on the test days:

  rules       pessimistic, proportional (theta/phi family with phi = 1)
  per-stock   table / logistic / MLP trained on that ticker only
  transfer    the AAPL models (results/aapl_2026-08/params.json) applied unchanged
  pooled      one model trained on all tickers' training days together

Also reports per-ticker market statistics that may explain differences: mean
spread (ticks), mean level volume, share of cancels that were ahead, and share
of visible trades that hit an order behind the probe (a FIFO-violation rate,
i.e. phi < 1).

Usage (heavy: run under qsub, see scripts/qsub_queue_universality.sh):
  python universality.py --labels-root data/queue_labels/l10 --out results/l10 \
      [--tickers F LLY ...] [--train-days 10] [--test-days 5]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
import zlib

import estimators as E
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def day_files(root, ticker):
    return sorted(glob.glob(os.path.join(root, ticker, f"{ticker}_*.csv.gz")))


def train(P, make, passes, cap, rng):
    X_all, y_all = [], []
    model = E.Rule("proportional")
    for _ in range(passes):
        r = E.rollout(P, model)
        X, y = r["X"], r["y"]
        if len(y) > cap // passes:
            i = rng.choice(len(y), cap // passes, replace=False)
            X, y = X[i], y[i]
        X_all.append(X)
        y_all.append(y)
        model = make().fit(np.vstack(X_all).astype(np.float64), np.concatenate(y_all))
    return model, (np.vstack(X_all), np.concatenate(y_all))


def stats(files):
    cols = ["t_ns", "kind", "q_level", "label", "best_bid", "best_ask", "ahead", "probe"]
    df = pd.concat(pd.read_csv(f, usecols=cols) for f in files)
    c = df[df.kind == "C"]
    tr = df[df.kind == "T"]
    valid_q = df[
        (df.best_bid > 0) & (df.best_ask < 1_000_000_000) & (df.best_ask > df.best_bid)
    ]
    mid = (valid_q.best_ask + valid_q.best_bid) / 2e4
    m_sorted = valid_q.sort_values("t_ns")
    mid_ret = ((m_sorted.best_ask + m_sorted.best_bid) / 2e4).pct_change().dropna()
    return {
        "phi_trades_from_ahead": float(tr.label.mean()) if len(tr) else None,
        "mean_spread_ticks": float(((valid_q.best_ask - valid_q.best_bid) / E.TICK).mean())
        if len(valid_q)
        else None,
        "mean_level_volume": float(df.q_level.mean()),
        "share_cancels_ahead": float(c.label.mean()) if len(c) else None,
        "cancel_to_trade_ratio": float(len(c) / max(1, len(tr))),
        "realised_vol_step": float(mid_ret.std()) if len(mid_ret) > 1 else None,
        "probes": int(df.probe.nunique()),
        "mean_mid_dollars": float(mid.mean()) if len(mid) else None,
    }


MAKERS = {
    "table": E.Table,
    "logistic": lambda: E.Linear("logistic"),
    "mlp16": E.TinyMLP,
}


def splits(a, tickers):
    out = {}
    for tk in tickers:
        fs = day_files(a.labels_root, tk)
        if len(fs) < a.train_days + a.test_days:
            print(f"{tk}: only {len(fs)} days, skipped", flush=True)
            continue
        out[tk] = (fs[: a.train_days], fs[a.train_days : a.train_days + a.test_days])
    return out


def evaluate(te, models, prefix, rec):
    for name, model in models.items():
        m = E.metrics(E.rollout(te, model))
        rec[f"{prefix}_{name}"] = m["position_mae_frac_of_queue"]
        rec[f"{prefix}_{name}_brier"] = m.get("brier")


def stage_ticker(a, tk, tr_f, te_f, n_tickers):
    """Own-stock models, AAPL transfer and rules for one ticker; also writes a
    training sample for the pooled model."""
    rng = np.random.default_rng(zlib.crc32(tk.encode()))
    t0 = time.time()
    tr = E.load(tr_f)
    own, sample = {}, {}
    for name, make in MAKERS.items():
        model, (X, y) = train(tr, make, a.passes, a.cap, rng)
        own[name] = model
        k = min(len(y), a.cap // max(1, n_tickers))
        i = rng.choice(len(y), k, replace=False)
        sample[f"{name}_X"], sample[f"{name}_y"] = X[i], y[i]
    del tr
    np.savez_compressed(os.path.join(a.out, "samples", f"{tk}.npz"), **sample)
    with open(os.path.join(a.out, "own_params", f"{tk}.json"), "w") as f:
        json.dump(
            {"features": E.FEATURES, "models": {n: m.params() for n, m in own.items()}},
            f,
        )
    te = E.load(te_f)
    rec = {"ticker": tk, **stats(te_f), "visible_trades": int((te.kind == 2).sum())}
    evaluate(
        te,
        {"pessimistic": E.Rule("pessimistic"), "proportional": E.Rule("proportional")},
        "rule",
        rec,
    )
    evaluate(te, own, "own", rec)
    evaluate(te, E.load_saved(a.aapl_params), "aapl", rec)
    with open(os.path.join(a.out, "per_ticker", f"{tk}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec), flush=True)
    print(f"{tk}: done ({time.time() - t0:.0f}s)", flush=True)


def stage_pooled_fit(a):
    fs = sorted(glob.glob(os.path.join(a.out, "samples", "*.npz")))
    data = [np.load(f) for f in fs]
    pooled = {}
    for name, make in MAKERS.items():
        X = np.vstack([d[f"{name}_X"] for d in data]).astype(np.float64)
        y = np.concatenate([d[f"{name}_y"] for d in data])
        pooled[name] = make().fit(X, y)
        print(f"pooled {name}: {len(y):,} cancels from {len(fs)} tickers", flush=True)
    with open(os.path.join(a.out, "pooled_params.json"), "w") as f:
        json.dump(
            {
                "features": E.FEATURES,
                "models": {n: m.params() for n, m in pooled.items()},
            },
            f,
        )


def stage_pooled_eval(a, tk, te_f):
    rec = {}
    evaluate(
        E.load(te_f),
        E.load_saved(os.path.join(a.out, "pooled_params.json")),
        "pooled",
        rec,
    )
    with open(os.path.join(a.out, "per_ticker", f"{tk}_pooled.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(tk, json.dumps(rec), flush=True)


def stage_merge(a):
    rows = []
    for f in sorted(glob.glob(os.path.join(a.out, "per_ticker", "*.json"))):
        if f.endswith("_pooled.json"):
            continue
        rec = json.load(open(f))
        pf = f.replace(".json", "_pooled.json")
        if os.path.exists(pf):
            rec.update(json.load(open(pf)))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "universality.csv"), index=False)
    print(f"merged {len(df)} tickers -> {a.out}/universality.csv")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--train-days", type=int, default=10)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument(
        "--cap", type=int, default=300_000, help="training cancels per model"
    )
    ap.add_argument(
        "--aapl-params", default=os.path.join(HERE, "../weights/aapl_2026-08/params.json")
    )
    ap.add_argument(
        "--stage",
        choices=["all", "ticker", "pooled-fit", "pooled-eval", "merge"],
        default="all",
        help="ticker / pooled-eval take one --tickers entry (for cluster arrays)",
    )
    a = ap.parse_args(argv)
    for d in ("", "samples", "own_params", "per_ticker"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    all_tickers = sorted(os.listdir(a.labels_root))
    tickers = a.tickers or all_tickers
    sp = splits(a, tickers)

    if a.stage in ("ticker", "all"):
        for tk, (tr_f, te_f) in sp.items():
            stage_ticker(a, tk, tr_f, te_f, len(all_tickers))
    if a.stage in ("pooled-fit", "all"):
        stage_pooled_fit(a)
    if a.stage in ("pooled-eval", "all"):
        for tk, (_, te_f) in sp.items():
            stage_pooled_eval(a, tk, te_f)
    if a.stage in ("merge", "all"):
        stage_merge(a)


if __name__ == "__main__":
    main()
